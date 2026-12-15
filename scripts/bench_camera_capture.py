"""Prepare bench camera capture records and joint identification from saved frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.crop_belt_image import crop_belt_image
from scripts.inspection_evidence import parse_capture_time
from scripts.replay_sync import VALID_ORIGINS


DEFAULT_CROP = (90, 70, 460, 220)
DEFAULT_MARKER_ROI = (10, 10, 70, 50)
DEFAULT_MIN_MARKER_CONTRAST = 35.0
DEFAULT_MIN_BLUR_VARIANCE = 25.0


def assess_marker_roi(
    frame: np.ndarray,
    marker_roi: tuple[int, int, int, int] = DEFAULT_MARKER_ROI,
    min_contrast: float = DEFAULT_MIN_MARKER_CONTRAST,
) -> tuple[str, float]:
    """Check whether a visual reference marker ROI has sufficient contrast to be readable."""
    mx, my, mw, mh = marker_roi
    img_h, img_w = frame.shape[:2]
    if mx < 0 or my < 0 or mw <= 0 or mh <= 0 or mx + mw > img_w or my + mh > img_h:
        return "missing", 0.0

    roi = frame[my : my + mh, mx : mx + mw]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    contrast = float(np.max(gray) - np.min(gray))
    if contrast < min_contrast:
        return "unreadable", round(contrast, 2)
    return "readable", round(contrast, 2)


def measure_blur_and_brightness(crop_path: Path) -> tuple[float, float]:
    """Compute Laplacian blur variance and mean brightness on the cropped joint ROI."""
    cropped = cv2.imread(str(crop_path))
    if cropped is None:
        raise ValueError(f"Unreadable cropped image: {crop_path}")
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    return round(blur_var, 2), round(mean_brightness, 2)


def build_capture_record(
    image_path: Path,
    crop_output_path: Path,
    *,
    origin: str,
    dataset_id: str,
    run_id: str,
    pass_id: str,
    source_id: str,
    captured_at: str,
    joint_id: str | None = None,
    encoder_pass: int | None = None,
    crop_box: tuple[int, int, int, int] = DEFAULT_CROP,
    marker_roi: tuple[int, int, int, int] = DEFAULT_MARKER_ROI,
    clock_mode: str = "shared_clock",
    clock_domain: str = "bench-utc",
    offset_ms: float = 0.0,
) -> dict:
    """Crop the joint ROI from a frame, identify joint/marker status, and emit a capture record."""
    if origin not in VALID_ORIGINS:
        raise ValueError(f"Unsupported origin {origin!r}; expected {sorted(VALID_ORIGINS)}.")
    parse_capture_time(captured_at)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input frame not found: {image_path}")

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Unreadable frame file: {image_path}")

    x, y, w, h = crop_box
    crop_w, crop_h = crop_belt_image(image_path, crop_output_path, x=x, y=y, width=w, height=h)
    blur_score, mean_brightness = measure_blur_and_brightness(crop_output_path)

    marker_status, marker_contrast = assess_marker_roi(frame, marker_roi=marker_roi)
    resolved_joint_id: str | None = None
    if joint_id is not None and joint_id.strip():
        if marker_status == "readable" or encoder_pass is not None:
            resolved_joint_id = joint_id.strip()
            if encoder_pass is not None and marker_status != "readable":
                marker_status = "encoder_only"
        else:
            resolved_joint_id = None
    elif marker_status == "readable":
        marker_status = "missing"

    if resolved_joint_id is None or blur_score < DEFAULT_MIN_BLUR_VARIANCE:
        quality = "unknown"
    else:
        quality = "valid"

    return {
        "modality": "vision",
        "origin": origin,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "pass_id": pass_id,
        "joint_id": resolved_joint_id,
        "source_id": source_id,
        "captured_at": captured_at,
        "clock_provenance": {
            "clock_mode": clock_mode,
            "clock_domain": clock_domain,
            "offset_ms": offset_ms,
        },
        "frame_ref": str(image_path),
        "evidence_ref": str(crop_output_path),
        "crop_box": {"x": x, "y": y, "width": crop_w, "height": crop_h},
        "marker_roi": {
            "x": marker_roi[0],
            "y": marker_roi[1],
            "width": marker_roi[2],
            "height": marker_roi[3],
        },
        "marker_status": marker_status,
        "marker_contrast": marker_contrast,
        "encoder_pass": encoder_pass,
        "blur_score": blur_score,
        "mean_brightness": mean_brightness,
        "quality": quality,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building a bench camera capture record from a saved frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--crop-out", type=Path, required=True)
    parser.add_argument("--record-out", type=Path, required=True)
    parser.add_argument("--origin", choices=sorted(VALID_ORIGINS), required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pass-id", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--captured-at", required=True)
    parser.add_argument("--joint-id", default=None)
    parser.add_argument("--encoder-pass", type=int, default=None)
    parser.add_argument("--crop", type=int, nargs=4, default=list(DEFAULT_CROP), metavar=("X", "Y", "W", "H"))
    parser.add_argument("--marker-roi", type=int, nargs=4, default=list(DEFAULT_MARKER_ROI), metavar=("X", "Y", "W", "H"))
    args = parser.parse_args(argv)

    try:
        record = build_capture_record(
            image_path=args.image,
            crop_output_path=args.crop_out,
            origin=args.origin,
            dataset_id=args.dataset_id,
            run_id=args.run_id,
            pass_id=args.pass_id,
            source_id=args.source_id,
            captured_at=args.captured_at,
            joint_id=args.joint_id,
            encoder_pass=args.encoder_pass,
            crop_box=tuple(args.crop),
            marker_roi=tuple(args.marker_roi),
        )
        args.record_out.parent.mkdir(parents=True, exist_ok=True)
        args.record_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(
        f"Capture record saved to {args.record_out} "
        f"(joint_id={record['joint_id']}, marker_status={record['marker_status']}, quality={record['quality']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
