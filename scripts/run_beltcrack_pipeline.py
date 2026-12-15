"""Run the end-to-end BeltCrack vision pipeline (inspect -> convert -> split -> train -> evaluate)."""

import argparse
import json
from pathlib import Path

from scripts.convert_beltcrack_coco_to_yolo import (
    DEFAULT_OUTPUT_DIR as DEFAULT_YOLO_DIR,
    convert_coco_to_yolo,
)
from scripts.evaluate_crack_detector import (
    DEFAULT_REPORT_PATH,
    evaluate_on_test_split,
)
from scripts.inspect_beltcrack import (
    DEFAULT_OUTPUT_DIR as DEFAULT_INSPECT_DIR,
    DEFAULT_SUBSET,
    REPO_ROOT,
    find_coco_annotations,
    inspect_coco_dataset,
    resolve_subset_dir,
)
from scripts.predict_crack import predict_photo
from scripts.prepare_vision_splits import prepare_vision_splits
from scripts.train_crack_detector import (
    DATASET_VERSION,
    DEFAULT_CHECKPOINT,
    DEFAULT_SMOKE_CHECKPOINT,
    DEFAULT_WEIGHTS,
    train_detector,
)


DEFAULT_PIPELINE_RECORD = REPO_ROOT / "outputs" / "beltcrack_pipeline_record.json"
DEFAULT_SMOKE_REPORT = DEFAULT_REPORT_PATH.with_name("beltcrack_smoke_eval_report.json")
DEFAULT_SMOKE_RECORD = DEFAULT_PIPELINE_RECORD.with_name("beltcrack_smoke_pipeline_record.json")
DEFAULT_PHOTO_OVERLAY = REPO_ROOT / "outputs" / "beltcrack_photo_overlay.png"
DEFAULT_SMOKE_PHOTO_OVERLAY = DEFAULT_PHOTO_OVERLAY.with_name("beltcrack_smoke_photo_overlay.png")


def run_pipeline(
    subset_dir: Path,
    yolo_dir: Path,
    checkpoint_path: Path,
    backend: str = "ultralytics",
    inspect_dir: Path = DEFAULT_INSPECT_DIR,
    report_path: Path | None = None,
    record_path: Path | None = None,
    imgsz: int = 640,
    seed: int = 42,
    epochs: int = 50,
    batch: int = 16,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    weights: str = DEFAULT_WEIGHTS,
    review_dir: Path | None = None,
    overlay_path: Path | None = None,
) -> dict:
    """Execute inspect -> convert -> split -> train -> evaluate on a staged BeltCrack subset."""
    if not subset_dir.is_dir():
        raise FileNotFoundError(
            f"Staged BeltCrack directory not found at {subset_dir}. "
            "Blocked on manual ScienceDB browser download (doi:10.57760/sciencedb.31181, "
            "8 RAR volumes, password 'cv205'). See docs/beltcrack_staging.md."
        )

    # 1. Inspect COCO annotations (uses author train/val/test if present, else single coco.json)
    split_coco_files = [
        subset_dir / "annotations" / split / "coco.json"
        for split in ("train", "val", "test")
        if (subset_dir / "annotations" / split / "coco.json").is_file()
    ]
    if not split_coco_files:
        split_coco_files = [find_coco_annotations(subset_dir)]

    inspect_summaries = [
        inspect_coco_dataset(subset_dir, coco_file, inspect_dir, sample_count=2)
        for coco_file in split_coco_files
    ]

    # 2. Convert COCO annotations to sequence-preserving YOLO labels
    convert_summaries = [
        convert_coco_to_yolo(subset_dir, coco_file, yolo_dir)
        for coco_file in split_coco_files
    ]

    # 3. Prepare and validate sequence-level splits
    split_manifest = prepare_vision_splits(subset_dir, yolo_dir)
    counts = split_manifest["counts_per_split"]
    if not all(counts[split] for split in ("train", "val", "test")):
        raise ValueError(
            f"End-to-end evaluation requires nonempty train, val, and test splits: {counts}. "
            "For a single staged sequence, run scripts.inspect_beltcrack first."
        )

    # 4. Train detector and record checkpoint SHA-256
    train_meta = train_detector(
        yolo_dir=yolo_dir,
        checkpoint_path=checkpoint_path,
        backend=backend,
        weights=weights,
        imgsz=imgsz,
        seed=seed,
        epochs=epochs,
        batch=batch,
    )

    # 5. Evaluate on locked unseen test sequences
    eval_report = evaluate_on_test_split(
        checkpoint_path=checkpoint_path,
        yolo_dir=yolo_dir,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        report_path=report_path,
        review_dir=review_dir,
    )

    # 6. Run #93 photo-to-crack prediction command on a held-out test image
    held_out_rel = (yolo_dir / "test.txt").read_text(encoding="utf-8").splitlines()[0].strip()
    held_out_image = subset_dir / held_out_rel
    target_overlay = overlay_path or (
        DEFAULT_SMOKE_PHOTO_OVERLAY if backend == "smoke" else DEFAULT_PHOTO_OVERLAY
    )
    photo_result = predict_photo(
        image_path=held_out_image,
        checkpoint_path=checkpoint_path,
        conf=conf_threshold,
        overlay_path=target_overlay,
        expected_sha256=train_meta["checkpoint_sha256"],
    )

    record = {
        "dataset_version": DATASET_VERSION,
        "subset_dir": str(subset_dir),
        "backend": backend,
        "inspection": {
            "files_inspected": [s["annotations_file"] for s in inspect_summaries],
            "total_images": sum(s["image_count"] for s in inspect_summaries),
            "total_annotations": sum(s["annotation_count"] for s in inspect_summaries),
        },
        "conversion": {
            "converted_boxes": sum(s["converted_box_count"] for s in convert_summaries),
            "skipped_boxes": sum(s["skipped_box_count"] for s in convert_summaries),
        },
        "split": {
            "split_source": split_manifest["split_source"],
            "sequences_per_split": split_manifest["sequences_per_split"],
            "counts_per_split": split_manifest["counts_per_split"],
        },
        "training": {
            "detector": train_meta["detector"],
            "imgsz": train_meta["imgsz"],
            "seed": train_meta["seed"],
            "checkpoint_path": train_meta["checkpoint_path"],
            "checkpoint_sha256": train_meta["checkpoint_sha256"],
        },
        "evaluation": {
            "conf_threshold": eval_report["conf_threshold"],
            "iou_threshold": eval_report["iou_threshold"],
            "test_sequences": eval_report["test_sequences"],
            "test_split_sha256": eval_report["test_split_sha256"],
            "metrics": eval_report["metrics"],
        },
        "photo_prediction": {
            "image": photo_result["image"],
            "detection_count": photo_result["detection_count"],
            "detections": photo_result["detections"],
            "overlay_path": photo_result["overlay_path"],
            "overlay_produced": bool(
                photo_result["overlay_path"] and Path(photo_result["overlay_path"]).is_file()
            ),
        },
    }
    if record_path is not None:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the end-to-end BeltCrack vision pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--subset", default=DEFAULT_SUBSET)
    parser.add_argument("--yolo-dir", type=Path, default=DEFAULT_YOLO_DIR)
    parser.add_argument("--backend", choices=("ultralytics", "smoke"), default="ultralytics")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--review-dir", type=Path, help="Save annotated evaluation examples in this directory")
    parser.add_argument("--overlay", type=Path, default=None, help="Save #93 photo-prediction overlay image here")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args(argv)

    subset_dir = resolve_subset_dir(args.data_dir, args.subset)
    ckpt = args.checkpoint or (
        DEFAULT_SMOKE_CHECKPOINT if args.backend == "smoke" else DEFAULT_CHECKPOINT
    )

    try:
        record = run_pipeline(
            subset_dir=subset_dir,
            yolo_dir=args.yolo_dir,
            checkpoint_path=ckpt,
            backend=args.backend,
            report_path=args.report or (DEFAULT_SMOKE_REPORT if args.backend == "smoke" else DEFAULT_REPORT_PATH),
            record_path=args.record or (DEFAULT_SMOKE_RECORD if args.backend == "smoke" else DEFAULT_PIPELINE_RECORD),
            review_dir=args.review_dir,
            overlay_path=args.overlay,
            weights=args.weights,
            imgsz=args.imgsz,
            seed=args.seed,
            epochs=args.epochs,
            batch=args.batch,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    m = record["evaluation"]["metrics"]
    print(f"Dataset: {record['dataset_version']}")
    print(f"Split counts: {record['split']['counts_per_split']}")
    print(f"Checkpoint SHA-256: {record['training']['checkpoint_sha256']}")
    print(
        f"Test metrics: precision={m['precision']:.4f} recall={m['recall']:.4f} "
        f"AP@{record['evaluation']['iou_threshold']:.2f}={m['map50']:.4f}"
    )
    p = record["photo_prediction"]
    print(
        f"Photo check (#93): image={p['image']} detections={p['detection_count']} "
        f"overlay_produced={p['overlay_produced']} ({p['overlay_path']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
