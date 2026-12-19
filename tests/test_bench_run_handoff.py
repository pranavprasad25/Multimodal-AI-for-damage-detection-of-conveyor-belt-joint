"""Verify a synthetic T34 recording sheet can feed the three bench workflows."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.bench_camera_capture import main as capture_frame
from scripts.calibrate_bench_baseline import main as calibrate


ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_record_through_camera_logger_and_baseline(tmp_path):
    fixtures = ROOT / "tests" / "fixtures"
    capture = json.loads((fixtures / "bench_sensor_log.json").read_text())
    frame = capture["frames"][0]
    shutil.copytree(fixtures / "bench_healthy_baseline", tmp_path / "baseline")
    manifest = tmp_path / "baseline" / "manifest.csv"
    with manifest.open(newline="") as source:
        rows = list(csv.DictReader(source))
    sample = rows[0]

    record = json.loads((ROOT / "docs" / "bench_run_template.json").read_text())
    record.update(
        origin="synthetic",
        dataset_id=capture["dataset_id"],
        run_id="synthetic-t34-handoff-001",
        rig_id=sample["rig_id"],
        calibration_role=sample["split_role"],
        sensor_ref=sample["file_path"],
        capture_ref="capture.json",
    )
    record["camera"]["source_id"] = capture["camera_source_id"]
    record_path = tmp_path / "run.json"
    record_path.write_text(json.dumps(record))
    record = json.loads(record_path.read_text())
    assert record["status"] == "draft" and record["approval"]["approver"] is None

    keys = ("origin", "dataset_id", "run_id")
    identity = {key: record[key] for key in keys}
    camera_path = tmp_path / "camera.json"
    assert capture_frame([
        "--image", str(ROOT / frame["frame_ref"]), "--crop-out", str(tmp_path / "crop.png"),
        "--record-out", str(camera_path), "--origin", record["origin"],
        "--dataset-id", record["dataset_id"], "--run-id", record["run_id"],
        "--source-id", record["camera"]["source_id"], "--pass-id", frame["pass_id"],
        "--joint-id", frame["joint_id"], "--captured-at", frame["captured_at"], "--encoder-pass", "1",
    ]) == 0
    camera = json.loads(camera_path.read_text())
    assert {key: camera[key] for key in keys} == identity
    assert camera["joint_id"] == frame["joint_id"]

    capture.update(identity)
    capture_path = tmp_path / record["capture_ref"]
    capture_path.write_text(json.dumps(capture))
    result = subprocess.run(
        [sys.executable, "-m", "scripts.bench_sensor_log", str(capture_path)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert {key: report["capture"][key] for key in keys} == identity
    assert report["sensor_offset_ms"] == 20
    assert report["passes"][0]["pass_id"] == camera["pass_id"]

    sample.update(run_id=record["run_id"], origin=record["origin"], split_role=record["calibration_role"])
    with manifest.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(sample))
        writer.writeheader()
        writer.writerows(rows)
    baseline_path = tmp_path / "calibration.json"
    assert calibrate(["--manifest", str(manifest), "--output", str(baseline_path)]) == 0
    baseline = json.loads(baseline_path.read_text())
    assert baseline["is_measured_bench_data"] is False
    assert baseline["split_counts"] == {"fit_runs": 2, "tune_runs": 2, "holdout_runs": 2}
