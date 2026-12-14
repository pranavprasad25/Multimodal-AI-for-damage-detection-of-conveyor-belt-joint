"""Ingest one sensor/camera capture log and audit pass synchronization."""

import argparse
import json
import math
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from scripts.inspection_evidence import parse_capture_time
from scripts.replay_sync import DEFAULT_TOLERANCE_MS, match_replay_records


def text_field(row, name):
    if not isinstance(row, dict) or not isinstance(row.get(name), str) or not row[name].strip():
        raise ValueError(f"Expected a nonempty {name}.")
    return row[name]


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def clock_mapping(log):
    clock = log.get("clock")
    domain = text_field(clock, "clock_domain")
    references = clock.get("references", [])
    if not isinstance(references, list):
        raise ValueError("clock.references must be an array.")
    measured = {}
    for ref in references:
        ref_id = text_field(ref, "reference_id")
        if ref_id in measured:
            raise ValueError(f"Duplicate clock reference {ref_id}.")
        delta = parse_capture_time(ref.get("camera_at")) - parse_capture_time(ref.get("sensor_at"))
        measured[ref_id] = delta.total_seconds() * 1000
    if "offset_ms" in clock:
        offset = clock["offset_ms"]
        text_field(clock, "offset_source")
    elif measured:
        offset = next(iter(measured.values()))
    else:
        raise ValueError("Supply a shared timing reference or a documented offset_ms.")
    if not finite_number(offset):
        raise ValueError("offset_ms must be a finite number.")
    residuals = {key: round(value - offset, 6) for key, value in measured.items()}
    return domain, offset, residuals


def audit(log, tolerance_ms=DEFAULT_TOLERANCE_MS):
    if not isinstance(log, dict) or log.get("origin") not in ("synthetic", "recorded"):
        raise ValueError("A capture log requires a recorded or synthetic origin.")
    domain, offset, residuals = clock_mapping(log)
    identity = {key: text_field(log, key) for key in ("origin", "dataset_id", "run_id")}
    sensor_id = text_field(log, "sensor_source_id")
    camera_id = text_field(log, "camera_source_id")
    units = log.get("units")
    if (not isinstance(units, dict) or not units
            or any(not isinstance(unit, str) or not unit.strip() for unit in units.values())):
        raise ValueError("Supply a unit for every sensor channel.")
    samples, frames = log.get("samples"), log.get("frames")
    if not isinstance(samples, list) or not isinstance(frames, list) or not (samples or frames):
        raise ValueError("Supply samples and frames arrays with at least one observation.")

    windows = defaultdict(list)
    gaps = []
    invalid = []
    previous_seq = previous_time = None
    for row in samples:
        pass_id = text_field(row, "pass_id")
        seq = row.get("sequence")
        captured = parse_capture_time(row.get("captured_at"))
        if type(seq) is not int or seq < 0 or (previous_seq is not None and seq <= previous_seq):
            raise ValueError("Sensor sequence must increase in acquisition order.")
        if previous_time is not None and captured < previous_time:
            raise ValueError(f"Sensor clock went backwards at sequence {seq}.")
        if previous_seq is not None and seq > previous_seq + 1:
            gaps.append({"first": previous_seq + 1, "last": seq - 1, "count": seq - previous_seq - 1})
        values = row.get("values")
        if row.get("quality") not in ("valid", "invalid"):
            raise ValueError(f"Sequence {seq} requires valid or invalid quality.")
        if (row["quality"] == "invalid" or not isinstance(values, dict) or values.keys() != units.keys()
                or not all(finite_number(value) for value in values.values())):
            invalid.append(seq)
        windows[pass_id].append((captured, row))
        previous_seq, previous_time = seq, captured

    if not finite_number(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("tolerance_ms must be a finite nonnegative number.")
    invalid_set = set(invalid)
    frame_by_pass = {}
    for frame in frames:
        pass_id = text_field(frame, "pass_id")
        if pass_id in frame_by_pass:
            raise ValueError(f"Select one reference frame for pass {pass_id}.")
        text_field(frame, "frame_ref")
        frame_by_pass[pass_id] = (parse_capture_time(frame.get("captured_at")), frame)

    reports = []
    for pass_id in sorted(windows.keys() | frame_by_pass.keys()):
        rows = windows[pass_id]
        frame_time, frame = frame_by_pass.get(pass_id, (None, None))
        branches = []
        anchor = None
        if rows:
            # Use the nearest observed sample; a sequence gap is never interpolated.
            target = frame_time - timedelta(milliseconds=offset) if frame else rows[0][0]
            _, anchor = min(rows, key=lambda pair: abs(pair[0] - target))
            joints = {text_field(row, "joint_id") for _, row in rows if row.get("joint_id") is not None}
            if len(joints) > 1:
                raise ValueError(f"Sensor window {pass_id} contains conflicting joint IDs.")
            branches.append(dict(identity, pass_id=pass_id, joint_id=next(iter(joints), None),
                                 modality="sensor", source_id=sensor_id, captured_at=anchor["captured_at"],
                                 clock_provenance={"clock_domain": domain, "clock_mode": "offset_corrected",
                                                   "offset_ms": offset},
                                 quality="invalid" if anchor["sequence"] in invalid_set else "unknown"))
        if frame:
            branches.append(dict(identity, pass_id=pass_id, joint_id=frame.get("joint_id"), modality="vision",
                                 source_id=camera_id, captured_at=frame["captured_at"], evidence_ref=frame["frame_ref"],
                                 clock_provenance={"clock_domain": domain, "clock_mode": "shared_clock", "offset_ms": 0},
                                 quality="unknown"))
        for branch in branches:
            branch.update(model_version="capture-only-v1", evidence=None)
        match = match_replay_records(branches, tolerance_ms=tolerance_ms)
        event = next(iter(match["events"]), None)
        reports.append({"pass_id": pass_id, "status": event["sync"]["status"] if event else "rejected",
                        "anchor_sequence": anchor["sequence"] if anchor else None,
                        "window_sequences": [row["sequence"] for _, row in rows],
                        "delta_ms": event["sync"].get("delta_ms") if event else None,
                        "rejections": match["rejected"], "records": branches})
    return {"capture": log, "sensor_offset_ms": offset, "reference_residual_ms": residuals,
            "tolerance_ms": tolerance_ms, "passes": reports, "invalid_sequences": invalid,
            "dropped_samples": sum(gap["count"] for gap in gaps), "sequence_gaps": gaps,
            "unmatched_passes": [p["pass_id"] for p in reports if p["status"] != "paired"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS)
    args = parser.parse_args()
    try:
        log = json.loads(args.capture.read_text(encoding="utf-8-sig"))
        print(json.dumps(audit(log, args.tolerance_ms), indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"Capture error: {exc}\n")


if __name__ == "__main__":
    main()
