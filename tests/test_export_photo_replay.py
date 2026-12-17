"""Tests for scripts/export_photo_replay.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.export_photo_replay import export_photo_replay_record, main, normalize_xyxy_box
from scripts.inspection_replay import replay
from scripts.train_crack_detector import sha256_file


def _write_smoke_checkpoint(root: Path) -> Path:
    ckpt = root / "checkpoints" / "smoke.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "backend": "smoke",
        "classes": {"0": "crack"},
        "imgsz": 128,
        "seed": 42,
        "mean_norm_wh": [0.2, 0.2],
        "train_box_count": 1,
    }
    ckpt.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    meta = {"checkpoint_sha256": sha256_file(ckpt), "classes": ["crack"]}
    ckpt.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt


def test_normalize_xyxy_box_converts_pixel_bounds():
    assert normalize_xyxy_box([50, 40, 70, 80], img_w=200, img_h=100) == [0.25, 0.4, 0.35, 0.8]


@pytest.mark.parametrize("origin", ["synthetic", "recorded"])
def test_export_and_replay_preserves_vision_record_without_sensor(tmp_path: Path, origin: str):
    ckpt = _write_smoke_checkpoint(tmp_path)
    img_path = tmp_path / "belt.jpg"
    img = np.full((100, 200, 3), 200, dtype=np.uint8)
    img[30:70, 80:120] = (10, 10, 10)
    img[50, 100] = (0, 0, 0)
    cv2.imwrite(str(img_path), img)
    overlay_path = tmp_path / "outputs" / "overlay.png"

    record = export_photo_replay_record(
        image_path=img_path,
        checkpoint_path=ckpt,
        origin=origin,
        dataset_id="fixture-beltcrack",
        run_id="run-01",
        pass_id="pass-001",
        joint_id="joint-a",
        source_id="bench-cam-01",
        captured_at="2026-12-15T12:00:00+00:00",
        overlay_path=overlay_path,
    )

    assert record["modality"] == "vision"
    assert record["origin"] == origin
    assert record["run_id"] == "run-01"
    assert record["pass_id"] == "pass-001"
    assert record["source_id"] == "bench-cam-01"
    assert record["model_version"].startswith("smoke@")
    assert record["clock_provenance"]["clock_mode"] == "shared_clock"
    assert record["quality"] == "valid"
    assert record["evidence_ref"] == f"{tmp_path.name}/belt.jpg"
    assert overlay_path.is_file()
    assert len(record["evidence"]["detections"]) == 1
    box = record["evidence"]["detections"][0]["box"]
    assert all(0.0 <= coord <= 1.0 for coord in box)
    assert box[0] < box[2] and box[1] < box[3]

    # Replay accepts the vision-only record and preserves it when sensor input is absent
    replayed = replay([record])
    assert replayed["summary"]["evaluated_events"] == 1
    assert replayed["summary"]["rejected_count"] == 0
    event = replayed["events"][0]
    assert event["origin"] == origin
    assert event["sensor"]["availability"] == "missing"
    assert event["vision"]["availability"] == "available"
    assert event["vision"]["reading"]["evidence_ref"] == record["evidence_ref"]
    assert event["vision"]["reading"]["evidence"]["detections"][0]["label"] == "crack"


def test_cli_export_and_rejects_naive_timestamp(tmp_path: Path):
    ckpt = _write_smoke_checkpoint(tmp_path)
    img_path = tmp_path / "belt.jpg"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 180, dtype=np.uint8))
    out_json = tmp_path / "outputs" / "replay_input.json"

    rc = main(
        [
            "--image",
            str(img_path),
            "--checkpoint",
            str(ckpt),
            "--origin",
            "synthetic",
            "--dataset-id",
            "fixture-beltcrack",
            "--run-id",
            "run-02",
            "--pass-id",
            "pass-002",
            "--source-id",
            "bench-cam-01",
            "--captured-at",
            "2026-12-15T12:00:00Z",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(loaded, list) and len(loaded) == 1

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--image",
                str(img_path),
                "--checkpoint",
                str(ckpt),
                "--origin",
                "synthetic",
                "--dataset-id",
                "fixture-beltcrack",
                "--run-id",
                "run-02",
                "--pass-id",
                "pass-002",
                "--source-id",
                "bench-cam-01",
                "--captured-at",
                "2026-12-15T12:00:00",  # missing UTC offset
                "--output",
                str(out_json),
            ]
        )
    assert exc_info.value.code == 1
