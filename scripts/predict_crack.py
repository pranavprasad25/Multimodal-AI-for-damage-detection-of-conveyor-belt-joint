"""Photo-to-crack prediction CLI for conveyor-belt images."""

import argparse
import json
from pathlib import Path

import cv2

from scripts.train_crack_detector import (
    DEFAULT_CHECKPOINT,
    load_and_predict,
    sha256_file,
)


EXPECTED_CLASS_NAME = "crack"


def validate_checkpoint(
    checkpoint_path: Path,
    expected_sha256: str | None = None,
    expected_class: str = EXPECTED_CLASS_NAME,
) -> str:
    """Verify checkpoint existence, optional SHA-256 / .meta.json checksum, and class mapping."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if checkpoint_path.suffix not in {".pt", ".json"}:
        raise ValueError(f"Expected a .pt or .json checkpoint: {checkpoint_path}")

    actual_sha256 = sha256_file(checkpoint_path)

    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"Checkpoint checksum mismatch for {checkpoint_path}: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )

    meta_path = checkpoint_path.with_suffix(".meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Checkpoint metadata must be a JSON object: {meta_path}")
        recorded_sha = meta.get("checkpoint_sha256")
        if recorded_sha is not None and (
            not isinstance(recorded_sha, str) or recorded_sha.lower() != actual_sha256
        ):
            raise ValueError(
                f"Checkpoint checksum mismatch against {meta_path}: "
                f"expected {recorded_sha}, got {actual_sha256}."
            )
        meta_classes = meta.get("classes")
        if meta_classes is not None and meta_classes != [expected_class]:
            raise ValueError(
                f"Checkpoint class mapping mismatch in {meta_path}: "
                f"expected '{expected_class}', got {meta_classes}."
            )

    if checkpoint_path.suffix == ".json":
        try:
            artifact = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted JSON checkpoint {checkpoint_path}: {exc}") from exc
        classes = artifact.get("classes") if isinstance(artifact, dict) else None
        if classes != {"0": expected_class}:
            raise ValueError(
                f"Checkpoint class mapping mismatch in {checkpoint_path}: "
                f"expected class '0' -> '{expected_class}', got {classes!r}."
            )

    return actual_sha256


def render_overlay(image_path: Path, detections: list[dict], overlay_path: Path) -> Path:
    """Draw predicted crack boxes on a copy of the image and save to overlay_path."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Unreadable image file: {image_path}")

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(overlay_path), frame):
        raise OSError(f"Failed to write overlay image to {overlay_path}")
    return overlay_path


def predict_photo(
    image_path: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    conf: float = 0.25,
    overlay_path: Path | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Validate checkpoint & image, run crack detection, and optionally save an overlay."""
    if not 0.0 <= conf <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    if overlay_path is not None and overlay_path.exists():
        for source in (image_path, checkpoint_path, checkpoint_path.with_suffix(".meta.json")):
            if source.is_file() and overlay_path.samefile(source):
                raise ValueError(f"Overlay path points to an input file: {source}")

    actual_sha256 = validate_checkpoint(checkpoint_path, expected_sha256=expected_sha256)
    detections = load_and_predict(checkpoint_path, image_path, conf=conf)

    saved_overlay: str | None = None
    if overlay_path is not None:
        saved_overlay = str(render_overlay(image_path, detections, overlay_path))

    return {
        "image": str(image_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": actual_sha256,
        "conf_threshold": conf,
        "detection_count": len(detections),
        "detections": detections,
        "overlay_path": saved_overlay,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for photo-to-crack prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Path to input belt photo")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained detector checkpoint (.pt or .json)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--overlay", type=Path, default=None, help="Optional path to save annotated image")
    parser.add_argument("--expected-sha256", default=None, help="Optional expected checkpoint SHA-256")
    parser.add_argument("--json", action="store_true", help="Print full prediction payload as JSON")
    args = parser.parse_args(argv)

    try:
        result = predict_photo(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            conf=args.conf,
            overlay_path=args.overlay,
            expected_sha256=args.expected_sha256,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Image: {result['image']} | Detections: {result['detection_count']}")
        if not result["detections"]:
            print("No crack detections found.")
        for det in result["detections"]:
            print(
                f"  - class={det['class_name']} conf={det['confidence']:.4f} bbox={det['bbox_xyxy']}"
            )
        if result["overlay_path"]:
            print(f"Overlay saved to: {result['overlay_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
