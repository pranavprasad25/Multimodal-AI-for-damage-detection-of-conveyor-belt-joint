"""Tests for scripts/predict_crack.py."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.predict_crack import main, predict_photo
from scripts.train_crack_detector import sha256_file


def _write_smoke_checkpoint(root: Path, classes: dict | None = None, write_meta: bool = True) -> Path:
    ckpt = root / "checkpoints" / "smoke.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "backend": "smoke",
        "classes": classes if classes is not None else {"0": "crack"},
        "imgsz": 128,
        "seed": 42,
        "mean_norm_wh": [0.2, 0.2],
        "train_box_count": 1,
    }
    ckpt.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    if write_meta:
        meta = {
            "checkpoint_sha256": sha256_file(ckpt),
            "classes": ["crack"],
        }
        ckpt.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt


def test_predict_photo_returns_crack_box_and_writes_overlay(tmp_path: Path):
    ckpt = _write_smoke_checkpoint(tmp_path)
    img_path = tmp_path / "belt_crack.jpg"
    img = np.full((128, 128, 3), 200, dtype=np.uint8)
    img[40:80, 50:70] = (10, 10, 10)
    img[60, 60] = (0, 0, 0)
    cv2.imwrite(str(img_path), img)
    overlay_path = tmp_path / "outputs" / "overlay.png"

    result = predict_photo(img_path, ckpt, conf=0.25, overlay_path=overlay_path)

    assert result["detection_count"] == 1
    det = result["detections"][0]
    assert det["class_name"] == "crack"
    assert det["confidence"] >= 0.25
    assert len(det["bbox_xyxy"]) == 4
    assert overlay_path.is_file()


def test_predict_photo_handles_no_detections_cleanly(tmp_path: Path):
    ckpt = _write_smoke_checkpoint(tmp_path)
    img_path = tmp_path / "clean_belt.jpg"
    img = np.full((128, 128, 3), 180, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)
    overlay_path = tmp_path / "outputs" / "clean_overlay.png"

    result = predict_photo(img_path, ckpt, conf=0.25, overlay_path=overlay_path)

    assert result["detection_count"] == 0
    assert result["detections"] == []
    assert overlay_path.is_file()


@pytest.mark.parametrize("conf", [-0.1, 1.1, float("nan")])
def test_predict_photo_rejects_invalid_confidence(tmp_path: Path, conf: float):
    with pytest.raises(ValueError, match="Confidence threshold"):
        predict_photo(tmp_path / "belt.jpg", tmp_path / "checkpoint.pt", conf=conf)


def test_overlay_cannot_overwrite_its_source(tmp_path: Path):
    image_path = tmp_path / "belt.jpg"
    cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
    before = image_path.read_bytes()
    with pytest.raises(ValueError, match="Overlay path points to an input file"):
        predict_photo(image_path, _write_smoke_checkpoint(tmp_path), overlay_path=image_path)
    assert image_path.read_bytes() == before


def test_predict_rejects_unreadable_or_missing_image(tmp_path: Path):
    ckpt = _write_smoke_checkpoint(tmp_path)
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_text("not an image", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main(["--image", str(bad_file), "--checkpoint", str(ckpt)])
    assert exc_info.value.code == 1

    with pytest.raises(SystemExit) as exc_info_missing:
        main(["--image", str(tmp_path / "missing.jpg"), "--checkpoint", str(ckpt)])
    assert exc_info_missing.value.code == 1


def test_predict_rejects_checkpoint_checksum_and_class_mismatch(tmp_path: Path):
    ckpt = _write_smoke_checkpoint(tmp_path, write_meta=True)
    img_path = tmp_path / "belt.jpg"
    cv2.imwrite(str(img_path), np.full((64, 64, 3), 120, dtype=np.uint8))

    # 1. Explicit expected SHA-256 mismatch
    with pytest.raises(ValueError, match="checksum mismatch"):
        predict_photo(img_path, ckpt, expected_sha256="0" * 64)

    # 2. Tamper checkpoint after .meta.json was written
    ckpt.write_text(ckpt.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        predict_photo(img_path, ckpt)

    # 3. Class mapping mismatch
    bad_cls_ckpt = _write_smoke_checkpoint(tmp_path / "bad_cls", classes={"0": "seam"}, write_meta=False)
    with pytest.raises(ValueError, match="class mapping mismatch"):
        predict_photo(img_path, bad_cls_ckpt)


def test_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    ckpt = _write_smoke_checkpoint(tmp_path)
    img_path = tmp_path / "belt.jpg"
    img = np.full((100, 100, 3), 210, dtype=np.uint8)
    img[30:50, 30:50] = (5, 5, 5)
    cv2.imwrite(str(img_path), img)

    rc = main(["--image", str(img_path), "--checkpoint", str(ckpt), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["detection_count"] == 1
    assert payload["detections"][0]["class_name"] == "crack"
