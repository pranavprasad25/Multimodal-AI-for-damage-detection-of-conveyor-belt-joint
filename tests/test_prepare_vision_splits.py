"""Tests for scripts/prepare_vision_splits.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.convert_beltcrack_coco_to_yolo import convert_coco_to_yolo
from scripts.prepare_vision_splits import main, prepare_vision_splits


def _build_split_fixture(
    root: Path,
    sequences: dict[str, list[str]],
    author_splits: dict[str, list[str]] | None = None,
) -> tuple[Path, Path]:
    subset_dir = root / "vision" / "beltcrack" / "BeltCrack14ks"
    images_meta = []
    annotations_meta = []
    img_id = 1
    ann_id = 1

    seq_to_images: dict[str, list[dict]] = {}
    for seq_name, frame_names in sequences.items():
        seq_dir = subset_dir / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        for frame_name in frame_names:
            img = np.zeros((100, 200, 3), dtype=np.uint8)
            cv2.imwrite(str(seq_dir / frame_name), img)
            rel = f"{seq_name}/{frame_name}"
            entry = {"id": img_id, "file_name": rel, "width": 200, "height": 100}
            images_meta.append(entry)
            seq_to_images.setdefault(seq_name, []).append(entry)
            annotations_meta.append(
                {"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": [20, 10, 40, 20]}
            )
            img_id += 1
            ann_id += 1

    categories = [{"id": 1, "name": "crack"}]
    yolo_dir = root / "yolo_out"

    if author_splits is not None:
        for split_name, seq_list in author_splits.items():
            ann_dir = subset_dir / "annotations" / split_name
            ann_dir.mkdir(parents=True, exist_ok=True)
            split_imgs = [img for s in seq_list for img in seq_to_images[s]]
            split_img_ids = {img["id"] for img in split_imgs}
            split_anns = [ann for ann in annotations_meta if ann["image_id"] in split_img_ids]
            coco_file = ann_dir / "coco.json"
            coco_file.write_text(
                json.dumps({"images": split_imgs, "annotations": split_anns, "categories": categories}),
                encoding="utf-8",
            )
            convert_coco_to_yolo(subset_dir, coco_file, yolo_dir)
    else:
        ann_dir = subset_dir / "annotations" / "test"
        ann_dir.mkdir(parents=True, exist_ok=True)
        coco_file = ann_dir / "coco.json"
        coco_file.write_text(
            json.dumps({"images": images_meta, "annotations": annotations_meta, "categories": categories}),
            encoding="utf-8",
        )
        convert_coco_to_yolo(subset_dir, coco_file, yolo_dir)

    return subset_dir, yolo_dir


def test_reused_frame_names_across_sequences_do_not_collide(tmp_path: Path):
    subset_dir, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={
            "seq_01": ["frame_0001.jpg", "frame_0002.jpg"],
            "seq_02": ["frame_0001.jpg"],
            "seq_03": ["frame_0001.jpg"],
        },
        author_splits={"train": ["seq_01"], "val": ["seq_02"], "test": ["seq_03"]},
    )

    manifest = prepare_vision_splits(subset_dir, yolo_dir)

    assert manifest["split_source"] == "author_coco_splits"
    assert manifest["counts_per_split"] == {"train": 2, "val": 1, "test": 1}
    assert manifest["sequences_per_split"] == {
        "train": ["seq_01"],
        "val": ["seq_02"],
        "test": ["seq_03"],
    }
    assert (yolo_dir / "train.txt").read_text(encoding="utf-8").splitlines() == [
        "seq_01/frame_0001.jpg",
        "seq_01/frame_0002.jpg",
    ]
    assert (yolo_dir / "test.txt").read_text(encoding="utf-8").splitlines() == [
        "seq_03/frame_0001.jpg",
    ]
    assert Path(manifest["dataset_yaml"]).is_file()
    training_paths = (yolo_dir / "ultralytics" / "train.txt").read_text(encoding="utf-8").splitlines()
    assert [Path(path).name for path in training_paths] == ["frame_0001.jpg", "frame_0002.jpg"]
    for path in training_paths:
        image = Path(path)
        label = yolo_dir / "ultralytics" / "labels" / "train" / image.parent.name / image.with_suffix(".txt").name
        assert image.is_absolute() and image.is_file()
        assert label.read_text(encoding="utf-8").startswith("0 ")


def test_sequence_crossing_splits_raises(tmp_path: Path):
    subset_dir, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={"seq_01": ["frame_0001.jpg", "frame_0002.jpg"], "seq_02": ["frame_0001.jpg"]},
    )
    # Force seq_01 to cross splits: frame_0001 in train, frame_0002 in test
    ann_train = subset_dir / "annotations" / "train"
    ann_train.mkdir(parents=True, exist_ok=True)
    (ann_train / "coco.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "seq_01/frame_0001.jpg", "width": 200, "height": 100}],
                "annotations": [],
                "categories": [{"id": 1, "name": "crack"}],
            }
        ),
        encoding="utf-8",
    )
    ann_test = subset_dir / "annotations" / "test" / "coco.json"
    ann_test.write_text(
        json.dumps(
            {
                "images": [{"id": 2, "file_name": "seq_01/frame_0002.jpg", "width": 200, "height": 100}],
                "annotations": [],
                "categories": [{"id": 1, "name": "crack"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="crosses splits"):
        prepare_vision_splits(subset_dir, yolo_dir)


def test_duplicate_frames_within_split_raise(tmp_path: Path):
    subset_dir, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={"seq_01": ["frame_0001.jpg"]},
        author_splits={"train": ["seq_01"], "val": [], "test": []},
    )
    train_coco = subset_dir / "annotations" / "train" / "coco.json"
    data = json.loads(train_coco.read_text(encoding="utf-8"))
    data["images"].append({"id": 99, "file_name": "seq_01/frame_0001.jpg", "width": 200, "height": 100})
    train_coco.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate frame"):
        prepare_vision_splits(subset_dir, yolo_dir)


def test_missing_label_file_raises(tmp_path: Path):
    subset_dir, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={"seq_01": ["frame_0001.jpg"]},
    )
    (yolo_dir / "labels" / "seq_01" / "frame_0001.txt").unlink()

    with pytest.raises(FileNotFoundError, match="Missing YOLO label file"):
        prepare_vision_splits(subset_dir, yolo_dir)


def test_inconsistent_class_id_raises(tmp_path: Path):
    subset_dir, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={"seq_01": ["frame_0001.jpg"]},
    )
    label_path = yolo_dir / "labels" / "seq_01" / "frame_0001.txt"
    label_path.write_text("2 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Inconsistent class ID"):
        prepare_vision_splits(subset_dir, yolo_dir)


def test_single_sequence_cli_runs_cleanly(tmp_path: Path):
    _, yolo_dir = _build_split_fixture(
        tmp_path,
        sequences={"seq_01": ["frame_0001.jpg", "frame_0002.jpg"]},
    )

    exit_code = main(
        [
            "--data-dir",
            str(tmp_path),
            "--subset",
            "BeltCrack14ks",
            "--yolo-dir",
            str(yolo_dir),
        ]
    )
    assert exit_code == 0
    manifest = json.loads((yolo_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts_per_split"] == {"train": 0, "val": 0, "test": 2}
