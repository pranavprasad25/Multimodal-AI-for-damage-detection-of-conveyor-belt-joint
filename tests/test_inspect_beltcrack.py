"""Tests for scripts/inspect_beltcrack.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.inspect_beltcrack import (
    find_coco_annotations,
    inspect_coco_dataset,
    main,
    resolve_subset_dir,
)


def _create_staged_subset(root: Path, subset: str = "BeltCrack14ks") -> Path:
    subset_dir = root / "vision" / "beltcrack" / subset
    img_dir = subset_dir / "seq_01"
    ann_dir = subset_dir / "annotations" / "test"
    img_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[20:80, 30:130] = (50, 90, 140)
    cv2.imwrite(str(img_dir / "frame_0001.jpg"), img)

    coco = {
        "images": [
            {"id": 1, "file_name": "seq_01/frame_0001.jpg", "width": 160, "height": 120}
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [30, 20, 50, 40]}
        ],
        "categories": [{"id": 1, "name": "crack"}],
    }
    (ann_dir / "coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return subset_dir


def test_inspect_coco_dataset_renders_preview(tmp_path: Path):
    subset_dir = _create_staged_subset(tmp_path)
    ann_file = find_coco_annotations(subset_dir)
    out_dir = tmp_path / "outputs"

    summary = inspect_coco_dataset(subset_dir, ann_file, out_dir, sample_count=2)

    assert summary["categories"] == ["crack"]
    assert summary["image_count"] == 1
    assert summary["annotation_count"] == 1
    assert summary["invalid_box_count"] == 0
    assert summary["missing_images"] == []
    assert len(summary["rendered_files"]) == 1
    assert Path(summary["rendered_files"][0]).is_file()


def test_inspect_coco_dataset_flags_out_of_bounds_box(tmp_path: Path):
    subset_dir = _create_staged_subset(tmp_path)
    ann_file = find_coco_annotations(subset_dir)
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    coco["annotations"].append(
        {"id": 11, "image_id": 1, "category_id": 1, "bbox": [140, 100, 50, 40]}
    )
    ann_file.write_text(json.dumps(coco), encoding="utf-8")

    summary = inspect_coco_dataset(subset_dir, ann_file, tmp_path / "outputs", sample_count=1)

    assert summary["invalid_box_count"] == 1


def test_resolve_subset_dir_uses_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    subset_dir = _create_staged_subset(tmp_path, subset="BeltCrack14ks")
    monkeypatch.setenv("CONVEYOR_DATA_DIR", str(tmp_path))

    resolved = resolve_subset_dir()

    assert resolved == subset_dir


def test_main_exits_when_subset_missing(tmp_path: Path):
    _create_staged_subset(tmp_path, "BeltCrack9kd")
    with pytest.raises(SystemExit) as exc_info:
        main(["--data-dir", str(tmp_path), "--subset", "BeltCrack14ks"])

    assert exc_info.value.code == 1


def test_repeated_frame_names_and_malformed_box(tmp_path):
    subset = _create_staged_subset(tmp_path)
    second = subset / "seq_02" / "frame_0001.jpg"
    second.parent.mkdir()
    second.write_bytes((subset / "seq_01" / second.name).read_bytes())
    ann_file = find_coco_annotations(subset)
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    data["images"].append(dict(data["images"][0], id=2, file_name="seq_02/frame_0001.jpg"))
    data["annotations"].append(dict(data["annotations"][0], id=11, image_id=2))
    data["annotations"].append(dict(data["annotations"][0], id=12, bbox=[None, 0, 10, 10]))
    ann_file.write_text(json.dumps(data), encoding="utf-8")
    result = inspect_coco_dataset(subset, ann_file, tmp_path / "previews")
    assert result["invalid_box_count"] == 1
    assert len(set(result["rendered_files"])) == 2
    assert all(Path(path).is_file() for path in result["rendered_files"])
