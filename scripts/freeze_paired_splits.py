"""Validate and freeze T38 paired sensor/video recording splits (T27/T38)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

SCHEMA_VERSION = 1
PROTOCOL_NAME = "T27"
VALID_ORIGINS = frozenset({"synthetic", "recorded"})
VALID_QUALITIES = frozenset({"valid", "degraded", "invalid"})
VALID_ROLES = frozenset({"train", "dev", "holdout"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_nonempty_str(obj: Dict[str, Any], key: str, context: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{context}: '{key}' must be a non-empty string.")
    return val.strip()


def _require_sha256(obj: Dict[str, Any], key: str, context: str) -> str:
    val = _require_nonempty_str(obj, key, context).lower()
    if not SHA256_RE.match(val):
        raise ValueError(f"{context}: '{key}' must be a 64-character hex SHA-256 digest.")
    return val


def _require_finite_number(
    obj: Dict[str, Any], key: str, context: str, allow_zero: bool = True
) -> float:
    raw = obj.get(key)
    if isinstance(raw, bool):
        raise ValueError(f"{context}: '{key}' must be a number, not bool.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid numeric '{key}': {raw!r}.") from exc
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"{context}: '{key}' out of valid range: {raw!r}.")
    return val


def _canonical_split_sha256(frozen_runs: Sequence[Dict[str, Any]]) -> str:
    canonical = json.dumps(
        [
            {
                "run_id": r["run_id"],
                "split_role": r["split_role"],
                "specimen_id": r["specimen_id"],
                "session_id": r["session_id"],
                "sensor_sha256": r["sensor_sha256"],
                "video_sha256": r["video_sha256"],
            }
            for r in sorted(frozen_runs, key=lambda x: x["run_id"])
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_paired_splits(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a T38 paired recording manifest and return a frozen split artifact."""
    if not isinstance(manifest, dict):
        raise ValueError("T38 manifest must be a JSON object.")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {manifest.get('schema_version')!r}; expected {SCHEMA_VERSION}."
        )
    origin = _require_nonempty_str(manifest, "origin", "manifest")
    if origin not in VALID_ORIGINS:
        raise ValueError(f"Unsupported origin {origin!r}; expected {sorted(VALID_ORIGINS)}.")
    rig_id = _require_nonempty_str(manifest, "rig_id", "manifest")

    raw_runs = manifest.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("Manifest 'runs' must be a non-empty list.")

    seen_run_ids: Set[str] = set()
    seen_sensor_refs: Set[str] = set()
    seen_video_refs: Set[str] = set()
    seen_sensor_hashes: Set[str] = set()
    seen_video_hashes: Set[str] = set()

    normalized_runs: List[Dict[str, Any]] = []
    for idx, raw in enumerate(raw_runs):
        ctx = f"runs[{idx}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{ctx} must be a JSON object.")

        run_id = _require_nonempty_str(raw, "run_id", ctx)
        if run_id in seen_run_ids:
            raise ValueError(f"{ctx}: duplicate run_id '{run_id}'.")
        seen_run_ids.add(run_id)

        sensor_ref = _require_nonempty_str(raw, "sensor_ref", ctx)
        if sensor_ref in seen_sensor_refs:
            raise ValueError(f"{ctx}: reused sensor_ref '{sensor_ref}'.")
        seen_sensor_refs.add(sensor_ref)

        video_ref = _require_nonempty_str(raw, "video_ref", ctx)
        if video_ref in seen_video_refs:
            raise ValueError(f"{ctx}: reused video_ref '{video_ref}'.")
        seen_video_refs.add(video_ref)

        sensor_sha256 = _require_sha256(raw, "sensor_sha256", ctx)
        if sensor_sha256 in seen_sensor_hashes:
            raise ValueError(f"{ctx}: reused recording content (duplicate sensor_sha256).")
        seen_sensor_hashes.add(sensor_sha256)

        video_sha256 = _require_sha256(raw, "video_sha256", ctx)
        if video_sha256 in seen_video_hashes:
            raise ValueError(f"{ctx}: reused recording content (duplicate video_sha256).")
        seen_video_hashes.add(video_sha256)

        label_ref = _require_nonempty_str(raw, "label_ref", ctx)
        independent_label = _require_nonempty_str(raw, "independent_label", ctx)
        specimen_id = _require_nonempty_str(raw, "specimen_id", ctx)
        session_id = _require_nonempty_str(raw, "session_id", ctx)
        units = _require_nonempty_str(raw, "units", ctx)

        quality = _require_nonempty_str(raw, "quality", ctx)
        if quality not in VALID_QUALITIES:
            raise ValueError(f"{ctx}: invalid quality {quality!r}; expected {sorted(VALID_QUALITIES)}.")

        split_role = _require_nonempty_str(raw, "split_role", ctx)
        if split_role not in VALID_ROLES:
            raise ValueError(f"{ctx}: invalid split_role {split_role!r}; expected {sorted(VALID_ROLES)}.")

        speed_rpm = _require_finite_number(raw, "speed_rpm", ctx, allow_zero=True)
        load_kg = _require_finite_number(raw, "load_kg", ctx, allow_zero=True)
        sampling_hz = _require_finite_number(raw, "sampling_hz", ctx, allow_zero=False)

        normalized_runs.append(
            {
                "run_id": run_id,
                "sensor_ref": sensor_ref,
                "video_ref": video_ref,
                "label_ref": label_ref,
                "independent_label": independent_label,
                "specimen_id": specimen_id,
                "session_id": session_id,
                "quality": quality,
                "split_role": split_role,
                "sensor_sha256": sensor_sha256,
                "video_sha256": video_sha256,
                "units": units,
                "speed_rpm": speed_rpm,
                "load_kg": load_kg,
                "sampling_hz": sampling_hz,
            }
        )

    # Prevent related specimen or session groups from crossing into the holdout
    holdout_runs = [r for r in normalized_runs if r["split_role"] == "holdout"]
    non_holdout_runs = [r for r in normalized_runs if r["split_role"] != "holdout"]
    if not holdout_runs:
        raise ValueError("Manifest must include at least one 'holdout' run.")
    if not non_holdout_runs:
        raise ValueError("Manifest must include at least one 'train' or 'dev' run.")

    holdout_specimens = {r["specimen_id"] for r in holdout_runs}
    non_holdout_specimens = {r["specimen_id"] for r in non_holdout_runs}
    shared_specimens = sorted(holdout_specimens.intersection(non_holdout_specimens))
    if shared_specimens:
        raise ValueError(
            f"Specimen group(s) cross between train/dev and holdout: {shared_specimens}."
        )

    holdout_sessions = {r["session_id"] for r in holdout_runs}
    non_holdout_sessions = {r["session_id"] for r in non_holdout_runs}
    shared_sessions = sorted(holdout_sessions.intersection(non_holdout_sessions))
    if shared_sessions:
        raise ValueError(
            f"Session group(s) cross between train/dev and holdout: {shared_sessions}."
        )

    splits = {
        role: sorted(r["run_id"] for r in normalized_runs if r["split_role"] == role)
        for role in ("train", "dev", "holdout")
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "origin": origin,
        "is_measured_bench_data": origin == "recorded",
        "rig_id": rig_id,
        "split_sha256": _canonical_split_sha256(normalized_runs),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
        "holdout_groups": {
            "specimen_ids": sorted(holdout_specimens),
            "session_ids": sorted(holdout_sessions),
        },
        "runs": sorted(normalized_runs, key=lambda r: r["run_id"]),
    }


def verify_frozen_split(manifest: Dict[str, Any], frozen_report: Dict[str, Any]) -> bool:
    """Verify that a manifest produces the exact frozen split_sha256."""
    recomputed = freeze_paired_splits(manifest)
    if recomputed["split_sha256"] != frozen_report.get("split_sha256"):
        raise ValueError(
            f"Frozen split mismatch: expected {frozen_report.get('split_sha256')}, "
            f"got {recomputed['split_sha256']}."
        )
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a T38 paired recording manifest and freeze its splits."
    )
    parser.add_argument("manifest", type=Path, help="Path to T38 paired split manifest JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write frozen JSON.")
    parser.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Optional existing frozen JSON to verify against.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        frozen = freeze_paired_splits(manifest)
        if args.verify is not None:
            expected = json.loads(args.verify.read_text(encoding="utf-8"))
            verify_frozen_split(manifest, expected)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(
        f"Froze {frozen['origin']} T38 paired split "
        f"(train={frozen['split_counts']['train']}, dev={frozen['split_counts']['dev']}, "
        f"holdout={frozen['split_counts']['holdout']}, sha256={frozen['split_sha256'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
