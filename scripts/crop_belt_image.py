"""Crop (and optionally resize) a conveyor-belt photo to a configurable region."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2


def crop_belt_image(
    input_path: Path,
    output_path: Path,
    x: int,
    y: int,
    width: int,
    height: int,
    resize: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Read an image, crop it to the given rectangle, optionally resize, and save.

    Args:
        input_path: Path to the source belt image.
        output_path: Path where the cropped image will be saved.
        x: Left pixel coordinate of the crop region (>= 0).
        y: Top pixel coordinate of the crop region (>= 0).
        width: Width of the crop region in pixels (> 0).
        height: Height of the crop region in pixels (> 0).
        resize: Optional (target_width, target_height) tuple (> 0 each).

    Returns:
        (saved_width, saved_height) of the output image.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist or is not a file.
        ValueError: If the image cannot be decoded, crop bounds are invalid or
            out of bounds, resize dimensions are non-positive, or writing fails.
    """
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError(
            f"Unreadable or invalid image file: {input_path}. "
            "Ensure it is a valid, supported image."
        )

    img_height, img_width = image.shape[:2]

    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid crop parameters (x={x}, y={y}, width={width}, height={height}): "
            "x and y must be >= 0, and width and height must be > 0."
        )

    if x + width > img_width or y + height > img_height:
        raise ValueError(
            f"Out-of-bounds crop region (x={x}, y={y}, width={width}, height={height}) "
            f"for image of size {img_width}x{img_height} (width x height)."
        )

    cropped = image[y : y + height, x : x + width]

    if resize is not None:
        target_w, target_h = resize
        if target_w <= 0 or target_h <= 0:
            raise ValueError(
                f"Invalid resize dimensions ({target_w}, {target_h}): "
                "width and height must be > 0."
            )
        cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cropped):
        raise ValueError(f"Failed to write cropped image to: {output_path}")

    out_h, out_w = cropped.shape[:2]
    return out_w, out_h


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for belt image cropping."""
    parser = argparse.ArgumentParser(
        description="Crop a conveyor-belt photo to a configurable region."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to the source belt image.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to save the cropped image.",
    )
    parser.add_argument(
        "--x",
        type=int,
        required=True,
        help="Left pixel coordinate of the crop region (>= 0).",
    )
    parser.add_argument(
        "--y",
        type=int,
        required=True,
        help="Top pixel coordinate of the crop region (>= 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        required=True,
        help="Width of the crop region in pixels (> 0).",
    )
    parser.add_argument(
        "--height",
        type=int,
        required=True,
        help="Height of the crop region in pixels (> 0).",
    )
    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Optional target (width height) to resize the cropped image.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    resize_dims = tuple(args.resize) if args.resize is not None else None

    try:
        out_w, out_h = crop_belt_image(
            input_path=args.input,
            output_path=args.output,
            x=args.x,
            y=args.y,
            width=args.width,
            height=args.height,
            resize=resize_dims,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved cropped image ({out_w}x{out_h}) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
