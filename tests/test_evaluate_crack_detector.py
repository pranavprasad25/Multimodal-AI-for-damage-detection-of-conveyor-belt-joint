"""Tests for scripts/evaluate_crack_detector.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.convert_beltcrack_coco_to_yolo import convert_coco_to_yolo
from scripts.evaluate_crack_detector import (
    box_iou_xyxy,
    compute_detection_metrics,
    evaluate_split,
    evaluate_on_test_split,
    main,
)
from scripts.prepare_vision_splits import prepare_vision_splits
from scripts.train_crack_detector import sha256_file, train_detector


def _build_eval_fixture(root: Path) -> tuple[Path, Path, Path]:
    subset_dir = root / "vision" / "beltcrack" / "BeltCrack14ks"
    yolo_dir = root / "yolo_out"
    categories = [{"id": 1, "name": "crack"}]
    img_id = 1
    ann_id = 1

    split_specs = {
        "train": ("seq_train", [("frame_0001.jpg", True, [50, 40, 20, 40])]),
        "val": ("seq_val", [("frame_0001.jpg", True, [50, 40, 20, 40])]),
        "test": (
            "seq_test",
            [
                # True detection: dark crack at [50, 40, 20, 40]
                ("frame_0001.jpg", True, [50, 40, 20, 40]),
                # Missed/blurry or empty-background false-positive case: uniform vs dark seam
                ("frame_0002.jpg", False, None),
            ],
        ),
    }

    for split_name, (seq_name, frames) in split_specs.items():
        seq_dir = subset_dir / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        ann_dir = subset_dir / "annotations" / split_name
        ann_dir.mkdir(parents=True, exist_ok=True)

        images = []
        annotations = []
        for fname, has_dark_crack, bbox in frames:
            img = np.full((128, 128, 3), 200, dtype=np.uint8)
            if has_dark_crack:
                img[40:80, 50:70] = (10, 10, 10)
                img[60, 60] = (0, 0, 0)
            else:
                # Dark seam artifact with no ground-truth crack -> triggers false positive
                img[10:20, 10:20] = (15, 15, 15)
            cv2.imwrite(str(seq_dir / fname), img)
            images.append({"id": img_id, "file_name": f"{seq_name}/{fname}", "width": 128, "height": 128})
            if bbox is not None:
                annotations.append({"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": bbox})
                ann_id += 1
            img_id += 1

        coco_file = ann_dir / "coco.json"
        coco_file.write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": categories}),
            encoding="utf-8",
        )
        convert_coco_to_yolo(subset_dir, coco_file, yolo_dir)

    prepare_vision_splits(subset_dir, yolo_dir)
    ckpt = root / "checkpoints" / "smoke.json"
    train_detector(yolo_dir=yolo_dir, checkpoint_path=ckpt, backend="smoke", imgsz=128, seed=42)
    return subset_dir, yolo_dir, ckpt


def test_box_iou_xyxy_exact_and_disjoint():
    assert box_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert box_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert box_iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50.0 / 150.0)


def test_compute_detection_metrics_tp_fp_fn():
    gt = {
        "seq/a.jpg": [[10.0, 10.0, 30.0, 30.0]],
        "seq/b.jpg": [[10.0, 10.0, 30.0, 30.0]],
    }
    preds = {
        "seq/a.jpg": [{"confidence": 0.9, "bbox_xyxy": [10.0, 10.0, 30.0, 30.0]}],  # TP
        "seq/b.jpg": [{"confidence": 0.6, "bbox_xyxy": [60.0, 60.0, 80.0, 80.0]}],  # FP (and b GT missed = FN)
    }

    m = compute_detection_metrics(gt, preds, iou_threshold=0.50)

    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["map50"] == pytest.approx(0.5)
    assert len(m["review_samples"]["true_detections"]) == 1
    assert len(m["review_samples"]["missed_cracks"]) == 1
    assert len(m["review_samples"]["false_positives"]) == 1


def test_evaluate_rejects_test_sequence_leakage(tmp_path: Path):
    _, yolo_dir, ckpt = _build_eval_fixture(tmp_path)
    (yolo_dir / "test.txt").write_text("seq_train/frame_0001.jpg\n", encoding="utf-8")

    with pytest.raises(ValueError, match="shares sequences"):
        evaluate_on_test_split(ckpt, yolo_dir)

    # A different manifest cannot hide the checkpoint's training sequence.
    manifest_path = yolo_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sequences_per_split"]["train"] = ["other_training_sequence"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="shares sequences"):
        evaluate_on_test_split(ckpt, yolo_dir)


def test_cli_evaluate_writes_report_and_review_images(tmp_path: Path):
    _, yolo_dir, ckpt = _build_eval_fixture(tmp_path)
    report_path = tmp_path / "outputs" / "eval_report.json"
    review_dir = tmp_path / "outputs" / "review"

    rc = main(
        [
            "--checkpoint",
            str(ckpt),
            "--yolo-dir",
            str(yolo_dir),
            "--conf",
            "0.25",
            "--iou",
            "0.50",
            "--report",
            str(report_path),
            "--save-review-images",
            "--review-dir",
            str(review_dir),
        ]
    )

    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["class_name"] == "crack"
    assert report["checkpoint_sha256"] == sha256_file(ckpt)
    assert report["backend"] == "smoke"
    assert report["test_split_sha256"] == sha256_file(yolo_dir / "test.txt")
    assert report["test_sequences"] == ["seq_test"]
    assert report["test_image_count"] == 2
    assert report["metrics"]["tp"] == 1
    assert report["metrics"]["fp"] == 1
    assert (review_dir / "seq_test" / "frame_0001.jpg").is_file()


def test_validation_is_separate_from_test(tmp_path):
    _, yolo_dir, ckpt = _build_eval_fixture(tmp_path)
    (yolo_dir / "test.txt").unlink()
    report = tmp_path / "val.json"
    assert main(["--split", "val", "--checkpoint", str(ckpt), "--yolo-dir",
                 str(yolo_dir), "--report", str(report)]) == 0
    data = json.loads(report.read_text())
    assert data["split"] == "val" and data["val_sequences"] == ["seq_val"]
    assert data["val_image_count"] == 1 and "test_sequences" not in data
    assert data["val_split_sha256"] == sha256_file(yolo_dir / "val.txt")
    (yolo_dir / "val.txt").write_text("seq_test/frame_0001.jpg\n")
    with pytest.raises(ValueError, match="shares sequences"):
        evaluate_split(ckpt, yolo_dir, "val")


def test_changed_list_rejected_even_with_same_sequence_and_count(tmp_path):
    _, yolo_dir, ckpt = _build_eval_fixture(tmp_path)
    (yolo_dir / "val.txt").write_text("seq_val/frame_0022.jpg\n")
    with pytest.raises(ValueError, match="Changed val frame list"):
        evaluate_split(ckpt, yolo_dir, "val")
    (yolo_dir / "test.txt").write_text("seq_test/../seq_train/secret.jpg\n")
    with pytest.raises(ValueError, match="Invalid frame path"):
        evaluate_on_test_split(ckpt, yolo_dir)


@pytest.mark.parametrize("label", ["0 0.3", "1 .2 .2 .1 .1", "0 .2 .2 .1 nan", "0 .2 .2 0 .1"])
def test_invalid_annotation_fails_instead_of_changing_metrics(tmp_path, label):
    _, yolo_dir, ckpt = _build_eval_fixture(tmp_path)
    (yolo_dir / "labels/seq_val/frame_0001.txt").write_text(label)
    with pytest.raises(ValueError, match="frame_0001.txt"):
        evaluate_split(ckpt, yolo_dir, "val")
