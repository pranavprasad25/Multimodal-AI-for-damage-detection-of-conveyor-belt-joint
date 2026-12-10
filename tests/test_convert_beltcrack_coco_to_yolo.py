"""Tests for scripts/convert_beltcrack_coco_to_yolo.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.convert_beltcrack_coco_to_yolo import (
    coco_box_to_yolo,
    convert_coco_to_yolo,
    main,
)


def _create_multi_sequence_fixture(root: Path) -> tuple[Path, Path]:
    subset_dir = root / "vision" / "beltcrack" / "BeltCrack14ks"
    seq1 = subset_dir / "seq_01"
    seq2 = subset_dir / "seq_02"
    ann_dir = subset_dir / "annotations" / "test"
    seq1.mkdir(parents=True)
    seq2.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    img1 = np.zeros((100, 200, 3), dtype=np.uint8)
    img1[20:60, 40:120] = (40, 80, 120)
    cv2.imwrite(str(seq1 / "frame_0001.jpg"), img1)

    img2 = np.zeros((100, 200, 3), dtype=np.uint8)
    img2[10:30, 20:60] = (70, 110, 150)
    cv2.imwrite(str(seq2 / "frame_0001.jpg"), img2)

    coco = {
        "images": [
            {"id": 1, "file_name": "seq_01/frame_0001.jpg", "width": 200, "height": 100},
            {"id": 2, "file_name": "seq_02/frame_0001.jpg", "width": 200, "height": 100},
        ],
        "annotations": [
            # Valid crack box in seq_01: [40, 20, 80, 40] on 200x100 -> cx=0.4, cy=0.4, w=0.4, h=0.4
            {"id": 101, "image_id": 1, "category_id": 1, "bbox": [40, 20, 80, 40]},
            # Valid crack box in seq_02 (same filename, different sequence)
            {"id": 102, "image_id": 2, "category_id": 1, "bbox": [20, 10, 40, 20]},
            # Unknown category -> skipped
            {"id": 103, "image_id": 1, "category_id": 99, "bbox": [10, 10, 20, 20]},
            # Out-of-bounds box -> skipped
            {"id": 104, "image_id": 1, "category_id": 1, "bbox": [180, 20, 40, 20]},
            # Non-positive width -> skipped
            {"id": 105, "image_id": 2, "category_id": 1, "bbox": [10, 10, 0, 20]},
        ],
        "categories": [
            {"id": 1, "name": "crack"},
            {"id": 99, "name": "seam"},
        ],
    }
    ann_file = ann_dir / "coco.json"
    ann_file.write_text(json.dumps(coco), encoding="utf-8")
    return subset_dir, ann_file


def test_coco_box_to_yolo_known_coordinates():
    cx, cy, nw, nh = coco_box_to_yolo([40, 20, 80, 40], img_width=200, img_height=100)
    assert (cx, cy, nw, nh) == pytest.approx((0.4, 0.4, 0.4, 0.4))


@pytest.mark.parametrize(
    "bbox,width,height",
    [
        ([-1, 10, 20, 20], 200, 100),
        ([10, 10, 0, 20], 200, 100),
        ([10, 10, 20, -5], 200, 100),
        ([190, 10, 20, 20], 200, 100),
        ([10, 90, 20, 20], 200, 100),
        ([10, 10, 20, 20], 0, 100),
    ],
)
def test_coco_box_to_yolo_rejects_invalid_boxes_and_dimensions(bbox, width, height):
    with pytest.raises(ValueError):
        coco_box_to_yolo(bbox, img_width=width, img_height=height)


def test_convert_preserves_sequence_paths_and_renders_overlays(tmp_path: Path):
    subset_dir, ann_file = _create_multi_sequence_fixture(tmp_path)
    out_dir = tmp_path / "yolo_out"
    preview_dir = tmp_path / "previews"

    summary = convert_coco_to_yolo(
        subset_dir=subset_dir,
        annotations_file=ann_file,
        output_dir=out_dir,
        preview_dir=preview_dir,
        sample_count=2,
    )

    assert summary["converted_box_count"] == 2
    assert summary["skipped_box_count"] == 3
    assert summary["skipped_reasons"] == {
        "missing_image_id": 0,
        "unknown_category": 1,
        "invalid_dimensions": 0,
        "invalid_box": 2,
    }
    assert (out_dir / "classes.txt").read_text(encoding="utf-8").strip() == "crack"

    seq1_label = (out_dir / "labels" / "seq_01" / "frame_0001.txt").read_text(encoding="utf-8").strip()
    seq2_label = (out_dir / "labels" / "seq_02" / "frame_0001.txt").read_text(encoding="utf-8").strip()
    assert seq1_label == "0 0.400000 0.400000 0.400000 0.400000"
    assert seq2_label == "0 0.200000 0.200000 0.200000 0.200000"

    assert len(summary["rendered_previews"]) == 2
    assert (preview_dir / "seq_01" / "frame_0001.jpg").is_file()
    assert (preview_dir / "seq_02" / "frame_0001.jpg").is_file()


def test_convert_reads_dimensions_from_image_when_omitted(tmp_path: Path):
    subset_dir, ann_file = _create_multi_sequence_fixture(tmp_path)
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    for img in coco["images"]:
        img.pop("width", None)
        img.pop("height", None)
    ann_file.write_text(json.dumps(coco), encoding="utf-8")

    summary = convert_coco_to_yolo(
        subset_dir=subset_dir,
        annotations_file=ann_file,
        output_dir=tmp_path / "yolo_out",
    )

    assert summary["converted_box_count"] == 2
    assert summary["skipped_reasons"]["invalid_dimensions"] == 0


def test_main_runs_end_to_end_and_errors_when_missing(tmp_path: Path):
    _create_multi_sequence_fixture(tmp_path)
    out_dir = tmp_path / "yolo_out"
    preview_dir = tmp_path / "previews"

    exit_code = main(
        [
            "--data-dir",
            str(tmp_path),
            "--subset",
            "BeltCrack14ks",
            "--output-dir",
            str(out_dir),
            "--preview-dir",
            str(preview_dir),
            "--sample-count",
            "2",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "labels" / "seq_01" / "frame_0001.txt").is_file()

    with pytest.raises(SystemExit) as exc_info:
        main(["--data-dir", str(tmp_path / "missing")])
    assert exc_info.value.code == 1
