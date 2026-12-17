"""Join saved predictions to audited camera frames and sensor windows, then replay."""

import argparse
import json
import sqlite3
from pathlib import Path

from scripts.bench_sensor_log import audit
from scripts.inspection_replay import replay
from scripts.inspection_store import save_events
from scripts.replay_sync import DEFAULT_TOLERANCE_MS, validate_replay_record


def attach_prediction(branch, prediction, frame):
    """Only attach evidence for the same capture. Retain the original timing."""
    capture = validate_replay_record(branch)
    fields = ("origin", "dataset_id", "run_id", "pass_id", "modality", "source_id",
              "captured_at", "clock_provenance", "joint_id")
    qualities = [branch["quality"]]
    if frame is not None:
        camera = validate_replay_record({**branch, **{k: frame[k] for k in fields if k in frame}})
        for field in fields:
            if camera[field] != capture[field]:
                raise ValueError(f"Camera {field} differs from the capture log.")
        image = frame.get("evidence_ref") or frame["frame_ref"]
        branch = dict(branch, evidence_ref=image)
        if frame.get("quality", "valid") not in ("valid", "invalid", "unknown"):
            raise ValueError("Invalid camera quality flag.")
        qualities.append(frame.get("quality", "valid"))
    if prediction is None:
        return dict(branch, quality="invalid" if "invalid" in qualities else "unknown")
    saved = validate_replay_record(prediction)
    for field in fields:
        if saved[field] != capture[field]:
            raise ValueError(f"Prediction {field} differs from capture.")
    if frame is not None and saved["evidence_ref"] != image:
        raise ValueError("Prediction evidence_ref differs from the selected image.")
    # The logger's unknown means no inference yet. Explicit camera quality is a gate.
    quality = saved["quality"]
    if "invalid" in qualities or quality == "invalid":
        quality = "invalid"
    elif frame is not None and frame.get("quality") == "unknown":
        quality = "unknown"
    return dict(branch, quality=quality, evidence=saved["evidence"],
                model_version=saved["model_version"], evidence_ref=saved["evidence_ref"])


def replay_capture(log, predictions, tolerance_ms=DEFAULT_TOLERANCE_MS):
    report = audit(log, tolerance_ms)
    if not isinstance(predictions, list):
        raise ValueError("Supply a JSON array of saved predictions.")
    frames = {frame["pass_id"]: frame for frame in log["frames"]}
    indexed = {}
    rejected = []
    for index, record in enumerate(predictions):
        try:
            saved = validate_replay_record(record)
        except ValueError as exc:
            raise ValueError(f"Prediction {index}: {exc}") from exc
        key = (saved["pass_id"], saved["modality"])
        if key in indexed:
            raise ValueError(f"Duplicate {key[1]} prediction for {key[0]}.")
        indexed[key] = record

    records = []
    for window in report["passes"]:
        pass_id = window["pass_id"]
        if window["rejections"]:
            rejected.extend(dict(item, pass_id=pass_id) for item in window["rejections"])
            for branch in window["records"]:
                indexed.pop((pass_id, branch["modality"]), None)
            continue
        joined = []
        for branch in window["records"]:
            modality = branch["modality"]
            prediction = indexed.pop((pass_id, modality), None)
            try:
                frame = frames.get(pass_id) if modality == "vision" else None
                joined.append(attach_prediction(branch, prediction, frame))
            except ValueError as exc:
                rejected.append({"pass_id": pass_id, "modality": modality,
                                 "reason": "capture_mismatch", "detail": str(exc)})
        if len(joined) == len(window["records"]):
            records.extend(joined)
    for pass_id, modality in indexed:
        rejected.append({"pass_id": pass_id, "modality": modality, "reason": "no_matching_capture"})

    result = replay(records, tolerance_ms=tolerance_ms)
    result["rejected"].extend(rejected)
    result["summary"]["rejected_count"] = len(result["rejected"])
    result["records"] = records
    result["timing"] = {key: value for key, value in report.items() if key != "capture"}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS)
    args = parser.parse_args(argv)
    try:
        log = json.loads(args.capture.read_text(encoding="utf-8-sig"))
        predictions = json.loads(args.predictions.read_text(encoding="utf-8-sig"))
        result = replay_capture(log, predictions, args.tolerance_ms)
        result["storage"] = save_events(args.database, result["events"])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError, sqlite3.Error) as exc:
        parser.exit(1, f"Capture replay failed: {exc}\n")


if __name__ == "__main__":
    main()
