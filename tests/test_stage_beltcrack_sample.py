import base64
import hashlib
import json

import cv2
import numpy as np
import pytest

from scripts.stage_beltcrack_sample import stage


@pytest.fixture
def sample(tmp_path):
    src = tmp_path / "source"
    row = {
        "imageWidth": 20, "imageHeight": 12,
        "shapes": [{"label": "crack", "shape_type": "polygon", "points": [[-1, 3], [5, 7], [8, 13]]}],
    }
    selection = {}
    for i, split in enumerate(("train", "val", "test")):
        _, jpeg = cv2.imencode(".jpg", np.full((12, 20, 3), 50 * i, np.uint8))
        row["imageData"] = base64.b64encode(jpeg).decode()
        folder = src / split / f"data{i}"
        folder.mkdir(parents=True)
        (folder / "7.json").write_text(json.dumps(row))
        selection[split] = {folder.name: [7]}
    return src, selection, tmp_path / "converted"


def test_clips_bounds_and_keeps_author_sequences(sample):
    src, selection, out = sample
    summary = stage(*sample)
    assert summary["source_manifest_sha256"] == hashlib.sha256((out / "source_hashes.json").read_bytes()).hexdigest()
    for split, groups in selection.items():
        seq = next(iter(groups))
        original = json.loads((src / split / seq / "7.json").read_text())
        coco = json.loads((out / "annotations" / split / "coco.json").read_text())
        assert coco["images"][0]["file_name"] == f"{seq}/7.jpg"
        assert (out / seq / "7.jpg").read_bytes() == base64.b64decode(original["imageData"])
        assert coco["annotations"][0]["bbox"] == [0, 3, 8, 9]
    with pytest.raises(ValueError, match="fresh"):
        stage(*sample)


@pytest.mark.parametrize("change", [
    {"imageHeight": 99}, {"imageData": "bad!"}, {"shapes": [{"label": "unexpected"}]},
    {"shapes": [{"label": "crack", "shape_type": "polygon", "points": [[1, 2]]}]},
])
def test_invalid_source(sample, change):
    path = sample[0] / "train/data0/7.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError):
        stage(*sample)


def test_prevents_cross_split_and_path_escape(sample):
    sample[1]["test"] = {"data0": [7]}
    with pytest.raises(ValueError, match="repeated"):
        stage(*sample)
    sample[1]["train"] = {"../data0": [7]}
    with pytest.raises(ValueError, match="Invalid"):
        stage(sample[0], sample[1], sample[2].with_name("other"))


def test_rejects_identical_images_in_different_sequences(sample):
    src = sample[0]
    (src / "test/data2/7.json").write_bytes((src / "train/data0/7.json").read_bytes())
    with pytest.raises(ValueError, match="Identical image"):
        stage(*sample)
