"""Tests for scripts/bench_camera_capture.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.bench_camera_capture import build_capture_record, main


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_frame_with_marker(path: Path, marker_contrast: int = 200) -> Path:
    img = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Add textured joint region inside default crop (90, 70, 460, 220) for blur variance
    rng = np.random.default_rng(42)
    img[70:290, 90:550] = rng.integers(60, 200, size=(220, 460, 3), dtype=np.uint8)
    # Place reference marker outside defect crop at (10, 10, 70, 50)
    if marker_contrast > 0:
        img[15:45, 15:45] = np.clip(120 - marker_contrast // 2, 0, 255)
        img[15:45, 45:75] = np.clip(120 + marker_contrast // 2, 0, 255)
    cv2.imwrite(str(path), img)
    return path


def test_capture_record_with_readable_marker_and_crop(tmp_path: Path):
    src = _write_frame_with_marker(tmp_path / "frame_01.png", marker_contrast=180)
    crop_out = tmp_path / "outputs" / "crop_01.png"

    record = build_capture_record(
        image_path=src,
        crop_output_path=crop_out,
        origin="synthetic",
        dataset_id="bench-dry-run",
        run_id="run-01",
        pass_id="pass-001",
        source_id="bench-cam-01",
        captured_at="2026-12-15T12:00:00Z",
        joint_id="joint-a",
    )

    assert crop_out.is_file()
    assert record["joint_id"] == "joint-a"
    assert record["marker_status"] == "readable"
    assert record["identity_reason"] == "operator_joint_with_marker"
    assert record["quality"] == "valid"
    assert record["source_id"] == "bench-cam-01"
    assert record["pass_id"] == "pass-001"
    assert record["frame_ref"] == str(src)
    assert record["evidence_ref"] == str(crop_out)


def test_capture_record_handles_unreadable_and_missing_marker(tmp_path: Path):
    # Unreadable / low-contrast marker
    unreadable_src = _write_frame_with_marker(tmp_path / "unreadable.png", marker_contrast=5)
    rec_unreadable = build_capture_record(
        image_path=unreadable_src,
        crop_output_path=tmp_path / "out_unreadable.png",
        origin="synthetic",
        dataset_id="bench-dry-run",
        run_id="run-01",
        pass_id="pass-002",
        source_id="bench-cam-01",
        captured_at="2026-12-15T12:00:05Z",
        joint_id="joint-a",
    )
    assert rec_unreadable["joint_id"] is None
    assert rec_unreadable["marker_status"] == "unreadable"
    assert rec_unreadable["quality"] == "unknown"

    # Missing marker (no joint_id provided and out-of-bounds marker ROI)
    rec_missing = build_capture_record(
        image_path=unreadable_src,
        crop_output_path=tmp_path / "out_missing.png",
        origin="synthetic",
        dataset_id="bench-dry-run",
        run_id="run-01",
        pass_id="pass-003",
        source_id="bench-cam-01",
        captured_at="2026-12-15T12:00:10Z",
        joint_id=None,
        marker_roi=(600, 320, 100, 100),
    )
    assert rec_missing["joint_id"] is None
    assert rec_missing["marker_status"] == "missing"
    assert rec_missing["quality"] == "unknown"


def test_cli_on_saved_sample_frame(tmp_path: Path):
    sample_img = REPO_ROOT / "samples" / "belt_sample_1.png"
    crop_out = tmp_path / "sample_crop.png"
    record_out = tmp_path / "sample_record.json"

    rc = main(
        [
            "--image",
            str(sample_img),
            "--crop-out",
            str(crop_out),
            "--record-out",
            str(record_out),
            "--origin",
            "synthetic",
            "--dataset-id",
            "repo-samples",
            "--run-id",
            "sample-run-1",
            "--pass-id",
            "pass-001",
            "--source-id",
            "bench-cam-01",
            "--captured-at",
            "2026-12-15T12:00:00Z",
            "--joint-id",
            "joint-sample-1",
            "--encoder-pass",
            "1",
        ]
    )

    assert rc == 0
    assert crop_out.is_file()
    loaded = json.loads(record_out.read_text(encoding="utf-8"))
    assert loaded["joint_id"] == "joint-sample-1"
    assert loaded["pass_id"] == "pass-001"
    assert loaded["source_id"] == "bench-cam-01"
    assert loaded["identity_reason"] == "operator_joint_with_encoder"


@pytest.mark.parametrize("scene", ["pixel", "glare", "texture", "edge", "wrong_pass"])
def test_unverified_identity_is_unknown(tmp_path, scene):
    src = _write_frame_with_marker(tmp_path / "source.png")
    image = cv2.imread(str(src))
    roi = image[10:60, 10:80]
    if scene == "pixel":
        roi[:] = 0
        image[22, 21] = 255
    elif scene == "glare":
        roi[:] = 120
        roi[10:40, 35:65] = 255
    elif scene == "texture":
        roi[:] = np.random.default_rng(3).integers(0, 256, roi.shape, dtype=np.uint8)
    elif scene == "edge":
        roi[:, :35] = 0
        roi[:, 35:] = 255
    cv2.imwrite(str(src), image)
    record = build_capture_record(
        src, tmp_path / "crop.png", origin="synthetic", dataset_id="marker-check",
        run_id="one", pass_id="pass-001", joint_id="J1", source_id="camera",
        captured_at="2026-01-01T12:00:00Z", encoder_pass=2 if scene == "wrong_pass" else None,
    )
    assert record["joint_id"] is None
    assert record["quality"] == "unknown"
    assert record["identity_reason"] == ("encoder_pass_mismatch" if scene == "wrong_pass" else "unverified_marker")
