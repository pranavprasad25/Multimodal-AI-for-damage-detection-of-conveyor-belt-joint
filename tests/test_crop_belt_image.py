"""Tests for scripts/crop_belt_image.py."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.crop_belt_image import crop_belt_image, main


def _write_test_image(path: Path, width: int = 200, height: int = 120) -> Path:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[20:100, 30:170] = (60, 120, 180)
    cv2.imwrite(str(path), img)
    return path


def test_crop_belt_image_valid(tmp_path: Path):
    src = _write_test_image(tmp_path / "belt.png", width=200, height=120)
    out = tmp_path / "out" / "cropped.png"

    out_w, out_h = crop_belt_image(src, out, x=30, y=20, width=100, height=60)

    assert (out_w, out_h) == (100, 60)
    assert out.exists()
    loaded = cv2.imread(str(out))
    assert loaded is not None
    assert loaded.shape[:2] == (60, 100)


def test_crop_belt_image_with_resize(tmp_path: Path):
    src = _write_test_image(tmp_path / "belt.png", width=200, height=120)
    out = tmp_path / "cropped_resized.png"

    out_w, out_h = crop_belt_image(
        src, out, x=10, y=10, width=120, height=80, resize=(64, 64)
    )

    assert (out_w, out_h) == (64, 64)
    loaded = cv2.imread(str(out))
    assert loaded is not None
    assert loaded.shape[:2] == (64, 64)


def test_missing_input_raises_clear_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Input image not found"):
        crop_belt_image(
            tmp_path / "does_not_exist.png",
            tmp_path / "out.png",
            x=0,
            y=0,
            width=10,
            height=10,
        )


def test_unreadable_input_raises_clear_error(tmp_path: Path):
    bad_file = tmp_path / "not_an_image.png"
    bad_file.write_text("not image bytes", encoding="utf-8")

    with pytest.raises(ValueError, match="Unreadable or invalid image file"):
        crop_belt_image(bad_file, tmp_path / "out.png", x=0, y=0, width=10, height=10)


@pytest.mark.parametrize(
    ("x", "y", "width", "height", "expected_msg"),
    [
        (-1, 0, 50, 50, "Invalid crop parameters"),
        (0, -5, 50, 50, "Invalid crop parameters"),
        (0, 0, 0, 50, "Invalid crop parameters"),
        (0, 0, 50, -10, "Invalid crop parameters"),
        (150, 0, 60, 50, "Out-of-bounds crop region"),
        (0, 80, 50, 50, "Out-of-bounds crop region"),
    ],
)
def test_invalid_or_out_of_bounds_crop_raises(
    tmp_path: Path, x: int, y: int, width: int, height: int, expected_msg: str
):
    src = _write_test_image(tmp_path / "belt.png", width=200, height=120)

    with pytest.raises(ValueError, match=expected_msg):
        crop_belt_image(src, tmp_path / "out.png", x=x, y=y, width=width, height=height)


def test_cli_returns_nonzero_on_error(tmp_path: Path, capsys):
    exit_code = main(
        [
            "--input",
            str(tmp_path / "missing.png"),
            "--output",
            str(tmp_path / "out.png"),
            "--x",
            "0",
            "--y",
            "0",
            "--width",
            "10",
            "--height",
            "10",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error: Input image not found" in captured.err
