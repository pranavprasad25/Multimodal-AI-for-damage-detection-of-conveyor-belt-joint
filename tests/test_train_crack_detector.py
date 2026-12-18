"""Tests for scripts/train_crack_detector.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.convert_beltcrack_coco_to_yolo import convert_coco_to_yolo
from scripts.prepare_vision_splits import prepare_vision_splits
from scripts.train_crack_detector import (
    load_and_predict,
    main,
    sha256_file,
    train_detector,
    verify_training_inputs,
)


def _create_verified_yolo_fixture(root: Path) -> tuple[Path, Path, Path]:
    subset_dir = root / "vision" / "beltcrack" / "BeltCrack14ks"
    seq_to_files = {
        "seq_train": ["frame_0001.jpg", "frame_0002.jpg"],
        "seq_val": ["frame_0001.jpg"],
        "seq_test": ["frame_0001.jpg"],
    }
    yolo_dir = root / "yolo_out"
    img_id = 1
    ann_id = 1
    categories = [{"id": 1, "name": "crack"}]
    split_map = {"train": "seq_train", "val": "seq_val", "test": "seq_test"}

    for split_name, seq_name in split_map.items():
        seq_dir = subset_dir / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        ann_dir = subset_dir / "annotations" / split_name
        ann_dir.mkdir(parents=True, exist_ok=True)

        images = []
        annotations = []
        for fname in seq_to_files[seq_name]:
            img = np.full((128, 128, 3), 200, dtype=np.uint8)
            img[40:80, 50:70] = (10, 10, 10)  # high-contrast dark crack region
            cv2.imwrite(str(seq_dir / fname), img)
            images.append({"id": img_id, "file_name": f"{seq_name}/{fname}", "width": 128, "height": 128})
            annotations.append({"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": [50, 40, 20, 40]})
            img_id += 1
            ann_id += 1

        coco_file = ann_dir / "coco.json"
        coco_file.write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": categories}),
            encoding="utf-8",
        )
        convert_coco_to_yolo(subset_dir, coco_file, yolo_dir)

    prepare_vision_splits(subset_dir, yolo_dir)
    held_out_image = subset_dir / "seq_test" / "frame_0001.jpg"
    return subset_dir, yolo_dir, held_out_image


def test_verify_training_inputs_checks_disjoint_sequences_and_labels(tmp_path: Path):
    _, yolo_dir, _ = _create_verified_yolo_fixture(tmp_path)
    verified = verify_training_inputs(yolo_dir)
    assert verified["train_sequences"] == ["seq_train"]
    assert verified["val_sequences"] == ["seq_val"]

    # Inject overlapping sequence into val.txt
    val_txt = yolo_dir / "val.txt"
    val_txt.write_text("seq_train/frame_0001.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="share sequences"):
        verify_training_inputs(yolo_dir)


def test_training_rejects_a_stale_ultralytics_split(tmp_path: Path):
    _, yolo_dir, _ = _create_verified_yolo_fixture(tmp_path)
    (yolo_dir / "train.txt").write_text("seq_train/frame_0002.jpg\n", encoding="utf-8")

    with pytest.raises(ValueError, match="generated Ultralytics train list differs"):
        verify_training_inputs(yolo_dir)


def test_training_checks_list_digest_even_when_staging_matches(tmp_path):
    _, yolo_dir, _ = _create_verified_yolo_fixture(tmp_path)
    for listing in (yolo_dir / "train.txt", yolo_dir / "ultralytics/train.txt"):
        entries = listing.read_text().splitlines()
        listing.write_text("\n".join(reversed(entries)) + "\n")
    with pytest.raises(ValueError, match="Changed train frame list"):
        verify_training_inputs(yolo_dir)


def test_smoke_train_and_independent_predict_returns_crack(tmp_path: Path):
    _, yolo_dir, held_out = _create_verified_yolo_fixture(tmp_path)
    ckpt = tmp_path / "checkpoints" / "beltcrack-smoke-v1.json"

    meta = train_detector(
        yolo_dir=yolo_dir,
        checkpoint_path=ckpt,
        backend="smoke",
        imgsz=640,
        seed=42,
    )

    assert ckpt.is_file()
    assert ckpt.with_suffix(".meta.json").is_file()
    assert meta["checkpoint_sha256"] == sha256_file(ckpt)
    assert meta["classes"] == ["crack"]
    assert meta["imgsz"] == 640
    assert meta["seed"] == 42
    assert meta["split_sequences"] == {"train": ["seq_train"], "val": ["seq_val"]}

    detections = load_and_predict(ckpt, held_out)
    assert len(detections) == 1
    assert detections[0]["class_name"] == "crack"
    assert detections[0]["class_id"] == 0
    assert detections[0]["confidence"] >= 0.25
    assert load_and_predict(ckpt, held_out, conf=0.95) == []


def test_cli_train_and_predict_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _, yolo_dir, held_out = _create_verified_yolo_fixture(tmp_path)
    ckpt = tmp_path / "checkpoints" / "smoke.json"

    rc_train = main(
        [
            "train",
            "--yolo-dir",
            str(yolo_dir),
            "--backend",
            "smoke",
            "--checkpoint",
            str(ckpt),
        ]
    )
    assert rc_train == 0

    rc_pred = main(["predict", "--checkpoint", str(ckpt), "--image", str(held_out)])
    assert rc_pred == 0
    out = capsys.readouterr().out
    assert '"class_name": "crack"' in out
