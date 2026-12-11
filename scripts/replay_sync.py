"""Synchronized multimodal replay input records and matching (T24).

Matches sensor and vision branch records into version-1 evidence events
for T25 fusion rules while rejecting cross-run, cross-pass, cross-dataset,
ambiguous, and out-of-tolerance joins.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
DEFAULT_TOLERANCE_MS = 250.0
VALID_ORIGINS = frozenset({"recorded", "synthetic"})
VALID_MODALITIES = frozenset({"sensor", "vision"})
VALID_QUALITIES = frozenset({"valid", "unknown", "invalid"})
VALID_CLOCK_MODES = frozenset({"shared_clock", "offset_corrected"})


def _parse_utc_timestamp(value: Any, field_name: str = "captured_at") -> datetime:
    """Parse an ISO-8601 timestamp string with explicit UTC offset."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty ISO-8601 timestamp string.")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for '{field_name}': {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(
            f"Timestamp '{value}' for '{field_name}' must include an explicit UTC offset."
        )
    return dt.astimezone(timezone.utc)


def _require_nonempty_str(record: Dict[str, Any], key: str) -> str:
    val = record.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field '{key}' must be a non-empty string.")
    return val.strip()


def validate_replay_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a single sensor or vision replay input record."""
    if not isinstance(record, dict):
        raise ValueError("Replay record must be a JSON object.")

    modality = _require_nonempty_str(record, "modality")
    if modality not in VALID_MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}; expected {sorted(VALID_MODALITIES)}.")

    origin = _require_nonempty_str(record, "origin")
    if origin not in VALID_ORIGINS:
        raise ValueError(f"Unsupported origin {origin!r}; expected {sorted(VALID_ORIGINS)}.")

    dataset_id = _require_nonempty_str(record, "dataset_id")
    run_id = _require_nonempty_str(record, "run_id")
    pass_id = _require_nonempty_str(record, "pass_id")
    source_id = _require_nonempty_str(record, "source_id")
    model_version = _require_nonempty_str(record, "model_version")

    raw_joint = record.get("joint_id")
    joint_id: Optional[str] = None
    if raw_joint is not None:
        if not isinstance(raw_joint, str) or not raw_joint.strip():
            raise ValueError("Optional 'joint_id' must be null or a non-empty string.")
        joint_id = raw_joint.strip()

    quality = _require_nonempty_str(record, "quality")
    if quality not in VALID_QUALITIES:
        raise ValueError(f"Unsupported quality {quality!r}; expected {sorted(VALID_QUALITIES)}.")

    evidence_ref = _require_nonempty_str(record, "evidence_ref") if record.get("evidence_ref") is not None else None
    captured_dt = _parse_utc_timestamp(record.get("captured_at"), "captured_at")

    clock_prov = record.get("clock_provenance")
    if not isinstance(clock_prov, dict):
        raise ValueError("'clock_provenance' must be a JSON object.")
    clock_mode = _require_nonempty_str(clock_prov, "clock_mode")
    if clock_mode not in VALID_CLOCK_MODES:
        raise ValueError(
            f"Unsupported clock_mode {clock_mode!r}; expected {sorted(VALID_CLOCK_MODES)}."
        )
    clock_domain = _require_nonempty_str(clock_prov, "clock_domain")

    offset_raw = clock_prov.get("offset_ms", 0.0)
    try:
        offset_ms = float(offset_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'offset_ms': {offset_raw!r}") from exc
    if not math.isfinite(offset_ms):
        raise ValueError(f"'offset_ms' must be finite, got {offset_raw!r}.")

    evidence = record.get("evidence")
    if quality == "valid" and not isinstance(evidence, dict):
        raise ValueError("'evidence' must be a JSON object when quality is 'valid'.")
    if evidence is not None and not isinstance(evidence, dict):
        raise ValueError("'evidence' must be null or a JSON object.")

    try:
        aligned_dt = captured_dt + timedelta(milliseconds=offset_ms)
    except OverflowError as exc:
        raise ValueError("Clock offset places the aligned capture time out of range.") from exc

    return {
        "modality": modality,
        "origin": origin,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "pass_id": pass_id,
        "joint_id": joint_id,
        "source_id": source_id,
        "model_version": model_version,
        "captured_at": captured_dt.isoformat().replace("+00:00", "Z"),
        "aligned_at": aligned_dt,
        "evidence_ref": evidence_ref,
        "clock_provenance": {
            "clock_mode": clock_mode,
            "clock_domain": clock_domain,
            "offset_ms": offset_ms,
        },
        "quality": quality,
        "evidence": evidence,
    }


def _to_branch_payload(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a validated replay record into a T23 branch evidence payload."""
    return {
        "source_id": rec["source_id"],
        "model_version": rec["model_version"],
        "captured_at": rec["captured_at"],
        "aligned_at": rec["aligned_at"].isoformat(),
        "clock_provenance": rec["clock_provenance"],
        "evidence_ref": rec["evidence_ref"],
        "quality": rec["quality"],
        "evidence": rec["evidence"],
    }


def _build_event(
    origin: str,
    run_id: str,
    joint_id: Optional[str],
    pass_id: str,
    sensor_rec: Optional[Dict[str, Any]],
    vision_rec: Optional[Dict[str, Any]],
    sync_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a T23/T25-compatible multimodal observation event with sync metadata."""
    return {
        "schema_version": SCHEMA_VERSION,
        "origin": origin,
        "run_id": run_id,
        "joint_id": joint_id,
        "pass_id": pass_id,
        "sensor": _to_branch_payload(sensor_rec) if sensor_rec else None,
        "vision": _to_branch_payload(vision_rec) if vision_rec else None,
        "sync": sync_meta,
    }


def match_replay_records(
    raw_records: Sequence[Dict[str, Any]],
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
) -> Dict[str, Any]:
    """Validate and synchronize sensor and vision replay records into events.

    Rejects cross-run, cross-pass, cross-dataset, cross-origin, cross-joint,
    mismatched-clock-domain, ambiguous, and out-of-tolerance joins.
    """
    if not math.isfinite(tolerance_ms) or tolerance_ms < 0.0:
        raise ValueError(f"tolerance_ms must be a finite number >= 0, got {tolerance_ms}.")

    validated: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for idx, raw in enumerate(raw_records):
        try:
            validated.append(validate_replay_record(raw))
        except ValueError as exc:
            rejected.append(
                {
                    "record_index": idx,
                    "reason": "malformed_record",
                    "detail": str(exc),
                }
            )

    # Audit accidental close-timestamp collisions across unrelated datasets/runs/origins.
    sensors = [r for r in validated if r["modality"] == "sensor"]
    visions = [r for r in validated if r["modality"] == "vision"]
    for s in sensors:
        for v in visions:
            delta_ms = abs((s["aligned_at"] - v["aligned_at"]).total_seconds() * 1000.0)
            if delta_ms > tolerance_ms and any(
                s[field] != v[field] for field in ("origin", "dataset_id", "run_id", "pass_id")
            ):
                continue
            mismatch_reason: Optional[str] = None
            if s["origin"] != v["origin"]:
                mismatch_reason = "cross_origin"
            elif s["dataset_id"] != v["dataset_id"]:
                mismatch_reason = "unrelated_dataset"
            elif s["run_id"] != v["run_id"]:
                mismatch_reason = "cross_run"
            elif s["pass_id"] != v["pass_id"]:
                mismatch_reason = "cross_pass"
            elif (
                s["clock_provenance"]["clock_domain"]
                != v["clock_provenance"]["clock_domain"]
            ):
                mismatch_reason = "mismatched_clock_domain"
            elif s["joint_id"] and v["joint_id"] and s["joint_id"] != v["joint_id"]:
                mismatch_reason = "cross_joint"

            if mismatch_reason is not None:
                rejected.append(
                    {
                        "reason": mismatch_reason,
                        "delta_ms": round(delta_ms, 3),
                        "sensor_source_id": s["source_id"],
                        "vision_source_id": v["source_id"],
                        "sensor_dataset_id": s["dataset_id"],
                        "vision_dataset_id": v["dataset_id"],
                        "sensor_run_id": s["run_id"],
                        "vision_run_id": v["run_id"],
                        "sensor_pass_id": s["pass_id"],
                        "vision_pass_id": v["pass_id"],
                    }
                )

    # Group strictly by (origin, dataset_id, run_id, pass_id)
    groups: Dict[Tuple[str, str, str, str], Dict[str, List[Dict[str, Any]]]] = {}
    for rec in validated:
        key = (rec["origin"], rec["dataset_id"], rec["run_id"], rec["pass_id"])
        bucket = groups.setdefault(key, {"sensor": [], "vision": []})
        bucket[rec["modality"]].append(rec)

    events: List[Dict[str, Any]] = []
    paired_count = 0
    unmatched_count = 0

    for (origin, dataset_id, run_id, pass_id), bucket in sorted(groups.items()):
        s_list = bucket["sensor"]
        v_list = bucket["vision"]

        if len(s_list) > 1 or len(v_list) > 1:
            rejected.append(
                {
                    "reason": "ambiguous_match",
                    "origin": origin,
                    "dataset_id": dataset_id,
                    "run_id": run_id,
                    "pass_id": pass_id,
                    "sensor_count": len(s_list),
                    "vision_count": len(v_list),
                }
            )
            continue

        if len(s_list) == 1 and len(v_list) == 1:
            s_rec, v_rec = s_list[0], v_list[0]
            delta_ms = abs((s_rec["aligned_at"] - v_rec["aligned_at"]).total_seconds() * 1000.0)

            if (
                s_rec["clock_provenance"]["clock_domain"]
                != v_rec["clock_provenance"]["clock_domain"]
            ):
                continue
            if (
                s_rec["joint_id"]
                and v_rec["joint_id"]
                and s_rec["joint_id"] != v_rec["joint_id"]
            ):
                continue

            if delta_ms > tolerance_ms:
                rejected.append(
                    {
                        "reason": "out_of_tolerance",
                        "origin": origin,
                        "dataset_id": dataset_id,
                        "run_id": run_id,
                        "pass_id": pass_id,
                        "delta_ms": round(delta_ms, 3),
                        "tolerance_ms": tolerance_ms,
                    }
                )
                continue

            resolved_joint = s_rec["joint_id"] or v_rec["joint_id"]
            events.append(
                _build_event(
                    origin=origin,
                    run_id=run_id,
                    joint_id=resolved_joint,
                    pass_id=pass_id,
                    sensor_rec=s_rec,
                    vision_rec=v_rec,
                    sync_meta={
                        "dataset_id": dataset_id,
                        "status": "paired",
                        "delta_ms": round(delta_ms, 3),
                        "tolerance_ms": tolerance_ms,
                        "clock_domain": s_rec["clock_provenance"]["clock_domain"],
                    },
                )
            )
            paired_count += 1
        elif len(s_list) == 1:
            s_rec = s_list[0]
            events.append(
                _build_event(
                    origin=origin,
                    run_id=run_id,
                    joint_id=s_rec["joint_id"],
                    pass_id=pass_id,
                    sensor_rec=s_rec,
                    vision_rec=None,
                    sync_meta={
                        "dataset_id": dataset_id,
                        "status": "unmatched_sensor_only",
                        "tolerance_ms": tolerance_ms,
                        "clock_domain": s_rec["clock_provenance"]["clock_domain"],
                    },
                )
            )
            unmatched_count += 1
        elif len(v_list) == 1:
            v_rec = v_list[0]
            events.append(
                _build_event(
                    origin=origin,
                    run_id=run_id,
                    joint_id=v_rec["joint_id"],
                    pass_id=pass_id,
                    sensor_rec=None,
                    vision_rec=v_rec,
                    sync_meta={
                        "dataset_id": dataset_id,
                        "status": "unmatched_vision_only",
                        "tolerance_ms": tolerance_ms,
                        "clock_domain": v_rec["clock_provenance"]["clock_domain"],
                    },
                )
            )
            unmatched_count += 1

    return {
        "schema_version": SCHEMA_VERSION,
        "tolerance_ms": tolerance_ms,
        "summary": {
            "input_records": len(raw_records),
            "paired_events": paired_count,
            "unmatched_events": unmatched_count,
            "rejected_count": len(rejected),
        },
        "events": events,
        "rejected": rejected,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for synchronized replay matching."""
    parser = argparse.ArgumentParser(
        description="Match sensor and vision replay records into synchronized T23/T25 events."
    )
    parser.add_argument("input_json", type=Path, help="Path to JSON array of replay records.")
    parser.add_argument(
        "--tolerance-ms",
        type=float,
        default=DEFAULT_TOLERANCE_MS,
        help=f"Maximum allowed aligned timestamp difference in ms (default: {DEFAULT_TOLERANCE_MS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the matched output JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw_text = args.input_json.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        if not isinstance(payload, list):
            raise ValueError("Input JSON must be an array of replay records.")
        result = match_replay_records(payload, tolerance_ms=args.tolerance_ms)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    output_text = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")
    else:
        print(output_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
