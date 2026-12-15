"""Tests for scripts/run_beltcrack_pipeline.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.run_beltcrack_pipeline import main, run_pipeline


def _create_three_sequence_subset(root: Path) -> Path:
    subset_dir = root / "vision" / "beltcrack" / "BeltCrack14ks"
    categories = [{"id": 1, "name": "crack"}]
    img_id = 1
    ann_id = 1

    for split_name, seq_name in (("train", "seq_01"), ("val", "seq_02"), ("test", "seq_03")):
        seq_dir = subset_dir / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        ann_dir = subset_dir / "annotations" / split_name
        ann_dir.mkdir(parents=True, exist_ok=True)

        img = np.full((128, 128, 3), 200, dtype=np.uint8)
        img[40:80, 50:70] = (10, 10, 10)
        img[60, 60] = (0, 0, 0)
        cv2.imwrite(str(seq_dir / "frame_0001.jpg"), img)

        coco = {
            "images": [
                {"id": img_id, "file_name": f"{seq_name}/frame_0001.jpg", "width": 128, "height": 128}
            ],
            "annotations": [
                {"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": [50, 40, 20, 40]}
            ],
            "categories": categories,
        }
        (ann_dir / "coco.json").write_text(json.dumps(coco), encoding="utf-8")
        img_id += 1
        ann_id += 1

    return subset_dir


def test_run_pipeline_blocks_cleanly_when_subset_missing(tmp_path: Path):
    with pytest.raises(SystemExit) as exc_info:
        main(["--data-dir", str(tmp_path), "--subset", "BeltCrack14ks"])
    assert exc_info.value.code == 1


def test_run_pipeline_end_to_end_with_smoke_backend(tmp_path: Path):
    subset_dir = _create_three_sequence_subset(tmp_path)
    yolo_dir = tmp_path / "yolo_out"
    ckpt = tmp_path / "checkpoints" / "smoke.json"
    record_path = tmp_path / "outputs" / "pipeline_record.json"

    record = run_pipeline(
        subset_dir=subset_dir,
        yolo_dir=yolo_dir,
        checkpoint_path=ckpt,
        backend="smoke",
        inspect_dir=tmp_path / "outputs" / "inspect",
        report_path=tmp_path / "outputs" / "eval_report.json",
        record_path=record_path,
        overlay_path=tmp_path / "outputs" / "photo_overlay.png",
        imgsz=128,
        seed=42,
    )

    assert record_path.is_file()
    assert record["split"]["counts_per_split"] == {"train": 1, "val": 1, "test": 1}
    assert len(record["training"]["checkpoint_sha256"]) == 64
    assert record["evaluation"]["test_sequences"] == ["seq_03"]
    assert len(record["evaluation"]["test_split_sha256"]) == 64
    assert record["evaluation"]["metrics"]["precision"] == 1.0
    assert record["evaluation"]["metrics"]["recall"] == 1.0
    assert record["evaluation"]["metrics"]["map50"] == 1.0
    assert record["photo_prediction"]["detection_count"] == 1
    assert record["photo_prediction"]["overlay_produced"] is True
    assert Path(record["photo_prediction"]["overlay_path"]).is_file()


def test_requires_test_sequence_before_training(tmp_path: Path):
    subset_dir = _create_three_sequence_subset(tmp_path)
    (subset_dir / "annotations" / "test" / "coco.json").unlink()
    checkpoint = tmp_path / "smoke.json"

    with pytest.raises(ValueError, match="requires nonempty train, val, and test splits"):
        run_pipeline(
            subset_dir, tmp_path / "yolo", checkpoint, backend="smoke",
            inspect_dir=tmp_path / "inspect",
        )

    assert not checkpoint.exists()
