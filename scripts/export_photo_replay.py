"""Export photo crack detections into the T24/T28 inspection replay record format."""

import argparse
import json
from pathlib import Path

import cv2

from scripts.predict_crack import predict_photo
from scripts.replay_sync import VALID_ORIGINS, VALID_QUALITIES, validate_replay_record
from scripts.train_crack_detector import DEFAULT_CHECKPOINT


def normalize_xyxy_box(bbox_xyxy: list[float], img_w: int, img_h: int) -> list[float]:
    """Convert pixel [x1, y1, x2, y2] box to normalized [0, 1] replay coordinates."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_w}x{img_h}.")
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    nx1 = max(0.0, min(1.0, x1 / float(img_w)))
    ny1 = max(0.0, min(1.0, y1 / float(img_h)))
    nx2 = max(0.0, min(1.0, x2 / float(img_w)))
    ny2 = max(0.0, min(1.0, y2 / float(img_h)))
    if nx1 >= nx2 or ny1 >= ny2:
        raise ValueError(f"Normalized box has non-positive area: {[nx1, ny1, nx2, ny2]}")
    return [round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)]


def export_photo_replay_record(
    image_path: Path,
    checkpoint_path: Path,
    *,
    origin: str,
    dataset_id: str,
    run_id: str,
    pass_id: str,
    source_id: str,
    captured_at: str,
    clock_mode: str = "shared_clock",
    clock_domain: str = "bench-utc",
    offset_ms: float = 0.0,
    joint_id: str | None = None,
    model_version: str | None = None,
    quality: str = "valid",
    evidence_ref: str | None = None,
    evidence_root: Path | None = None,
    overlay_path: Path | None = None,
    conf: float = 0.25,
    expected_sha256: str | None = None,
) -> dict:
    """Run photo crack prediction and format a validated T24/T28 vision replay record."""
    if origin not in VALID_ORIGINS:
        raise ValueError(f"Unsupported origin {origin!r}; expected {sorted(VALID_ORIGINS)}.")
    if quality not in VALID_QUALITIES:
        raise ValueError(f"Unsupported quality {quality!r}; expected {sorted(VALID_QUALITIES)}.")

    # The dashboard draws boxes itself. Keep the optional annotated copy separate.
    original = image_path.resolve()
    samples = (Path(__file__).resolve().parents[1] / "samples").resolve()
    if evidence_root is None:
        evidence_root = samples if original.is_relative_to(samples) else original.parent
    root = evidence_root.resolve()
    if not root.name or not original.is_relative_to(root):
        raise ValueError("Choose a named evidence directory containing the original image.")
    resolved_evidence_ref = evidence_ref or original.relative_to(root.parent).as_posix()
    if overlay_path and (root.parent / resolved_evidence_ref).resolve() == overlay_path.resolve():
        raise ValueError("The dashboard evidence reference must point to the original photo.")

    pred = predict_photo(
        image_path=image_path,
        checkpoint_path=checkpoint_path,
        conf=conf,
        overlay_path=overlay_path,
        expected_sha256=expected_sha256,
    )

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Unreadable image file: {image_path}")
    img_h, img_w = frame.shape[:2]

    normalized_detections = [
        {
            "label": det["class_name"],
            "confidence": round(float(det["confidence"]), 6),
            "box": normalize_xyxy_box(det["bbox_xyxy"], img_w, img_h),
        }
        for det in pred["detections"]
    ]

    resolved_model_version = model_version or (
        f"{checkpoint_path.stem}@{pred['checkpoint_sha256'][:12]}"
    )

    record = {
        "modality": "vision",
        "origin": origin,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "pass_id": pass_id,
        "joint_id": joint_id,
        "source_id": source_id,
        "model_version": resolved_model_version,
        "captured_at": captured_at,
        "clock_provenance": {
            "clock_mode": clock_mode,
            "clock_domain": clock_domain,
            "offset_ms": offset_ms,
        },
        "evidence_ref": resolved_evidence_ref,
        "quality": quality,
        "evidence": {"detections": normalized_detections},
    }
    validate_replay_record(record)
    return record


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for exporting photo detections to a replay JSON array."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--origin", choices=sorted(VALID_ORIGINS), required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pass-id", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--captured-at", required=True, help="ISO-8601 timestamp with UTC offset")
    parser.add_argument("--joint-id", default=None)
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--clock-mode", default="shared_clock")
    parser.add_argument("--clock-domain", default="bench-utc")
    parser.add_argument("--offset-ms", type=float, default=0.0)
    parser.add_argument("--quality", choices=sorted(VALID_QUALITIES), default="valid")
    parser.add_argument("--evidence-ref", default=None)
    parser.add_argument("--evidence-root", type=Path, help="Image directory shared with the local API")
    parser.add_argument("--overlay", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON array file for inspection_replay")
    args = parser.parse_args(argv)

    try:
        record = export_photo_replay_record(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            origin=args.origin,
            dataset_id=args.dataset_id,
            run_id=args.run_id,
            pass_id=args.pass_id,
            source_id=args.source_id,
            captured_at=args.captured_at,
            clock_mode=args.clock_mode,
            clock_domain=args.clock_domain,
            offset_ms=args.offset_ms,
            joint_id=args.joint_id,
            model_version=args.model_version,
            quality=args.quality,
            evidence_ref=args.evidence_ref,
            evidence_root=args.evidence_root,
            overlay_path=args.overlay,
            conf=args.conf,
            expected_sha256=args.expected_sha256,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps([record], indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Exported replay record ({record['origin']}) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
