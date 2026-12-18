"""Evaluate a trained BeltCrack checkpoint on the validation or test split."""

import argparse
import json
from pathlib import Path

import cv2

from scripts.convert_beltcrack_coco_to_yolo import DEFAULT_OUTPUT_DIR as DEFAULT_YOLO_DIR
from scripts.inspect_beltcrack import REPO_ROOT
from scripts.prepare_vision_splits import read_yolo_boxes
from scripts.train_crack_detector import (
    DATASET_VERSION,
    DEFAULT_CHECKPOINT,
    load_crack_predictor,
    sha256_file,
    verify_frame_list_hash,
)


DEFAULT_REPORT_PATH = REPO_ROOT / "outputs" / "beltcrack_eval_report.json"
DEFAULT_REVIEW_DIR = REPO_ROOT / "outputs" / "beltcrack_eval_review"


def box_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _yolo_file_to_xyxy(label_path: Path, img_w: int, img_h: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for x, y, w, h in read_yolo_boxes(label_path, {0}):
        cx, cy, bw, bh = x * img_w, y * img_h, w * img_w, h * img_h
        boxes.append([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0])
    return boxes


def compute_detection_metrics(
    gt_by_image: dict[str, list[list[float]]],
    preds_by_image: dict[str, list[dict]],
    iou_threshold: float = 0.50,
    max_review_samples: int = 5,
) -> dict:
    """Compute precision, recall, F1, AP/mAP@IoU, and categorized error samples."""
    all_preds: list[tuple[str, float, list[float]]] = []
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())

    for rel_path, preds in preds_by_image.items():
        for pred in preds:
            all_preds.append((rel_path, float(pred["confidence"]), list(pred["bbox_xyxy"])))

    all_preds.sort(key=lambda item: item[1], reverse=True)
    matched_gt: dict[str, set[int]] = {rel: set() for rel in gt_by_image}

    tp_flags: list[int] = []
    fp_flags: list[int] = []
    true_detections: list[dict] = []
    false_positives: list[dict] = []

    for rel_path, conf, pred_box in all_preds:
        gt_boxes = gt_by_image.get(rel_path, [])
        best_iou = 0.0
        best_idx = -1
        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt[rel_path]:
                continue
            iou = box_iou_xyxy(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_gt[rel_path].add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
            if len(true_detections) < max_review_samples:
                true_detections.append(
                    {
                        "image": rel_path,
                        "confidence": round(conf, 4),
                        "iou": round(best_iou, 4),
                        "pred_bbox_xyxy": [round(v, 2) for v in pred_box],
                    }
                )
        else:
            tp_flags.append(0)
            fp_flags.append(1)
            if len(false_positives) < max_review_samples:
                false_positives.append(
                    {
                        "image": rel_path,
                        "confidence": round(conf, 4),
                        "best_iou": round(best_iou, 4),
                        "pred_bbox_xyxy": [round(v, 2) for v in pred_box],
                    }
                )

    missed_cracks: list[dict] = []
    for rel_path, gt_boxes in gt_by_image.items():
        for idx, gt_box in enumerate(gt_boxes):
            if idx not in matched_gt[rel_path] and len(missed_cracks) < max_review_samples:
                missed_cracks.append(
                    {
                        "image": rel_path,
                        "gt_bbox_xyxy": [round(v, 2) for v in gt_box],
                    }
                )

    tp_total = sum(tp_flags)
    fp_total = sum(fp_flags)
    fn_total = total_gt - tp_total

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / total_gt if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # All-point interpolated Average Precision for single class 'crack'
    ap = 0.0
    if total_gt > 0 and tp_flags:
        cum_tp = 0
        cum_fp = 0
        precisions: list[float] = []
        recalls: list[float] = []
        for tp_v, fp_v in zip(tp_flags, fp_flags):
            cum_tp += tp_v
            cum_fp += fp_v
            precisions.append(cum_tp / (cum_tp + cum_fp))
            recalls.append(cum_tp / total_gt)

        mrec = [0.0, *recalls, 1.0]
        mpre = [0.0, *precisions, 0.0]
        for idx in range(len(mpre) - 2, -1, -1):
            mpre[idx] = max(mpre[idx], mpre[idx + 1])
        for idx in range(1, len(mrec)):
            if mrec[idx] != mrec[idx - 1]:
                ap += (mrec[idx] - mrec[idx - 1]) * mpre[idx]

    return {
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "gt_box_count": total_gt,
        "pred_box_count": len(all_preds),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(ap, 4),
        "review_samples": {
            "true_detections": true_detections,
            "missed_cracks": missed_cracks,
            "false_positives": false_positives,
        },
    }


def evaluate_on_test_split(
    checkpoint_path: Path,
    yolo_dir: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    report_path: Path | None = None,
    review_dir: Path | None = None,
    max_review_samples: int = 5,
) -> dict:
    """Preserve the test-only entry point used by the end-to-end runner."""
    return evaluate_split(checkpoint_path, yolo_dir, "test", conf_threshold, iou_threshold,
                          report_path, review_dir, max_review_samples)


def evaluate_split(
    checkpoint_path: Path,
    yolo_dir: Path,
    split: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    report_path: Path | None = None,
    review_dir: Path | None = None,
    max_review_samples: int = 5,
) -> dict:
    """Read only the chosen frame list and keep development results distinct."""
    if split not in ("val", "test"):
        raise ValueError("Choose val or test.")
    if not 0 <= conf_threshold <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("Invalid confidence or IoU threshold.")
    manifest_path = yolo_dir / "split_manifest.json"
    listing = yolo_dir / f"{split}.txt"
    if not manifest_path.is_file() or not listing.is_file():
        raise FileNotFoundError(
            f"Missing split_manifest.json or {listing.name} in {yolo_dir}. "
            "Run scripts/prepare_vision_splits.py first."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subset_dir = Path(manifest["subset_dir"])
    frames = [line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not frames:
        raise ValueError(f"Locked {split} split {listing} is empty.")
    if any(Path(name).anchor or ".." in Path(name).parts or len(Path(name).parts) < 2 for name in frames):
        raise ValueError(f"Invalid frame path in {listing}")
    if len({Path(name) for name in frames}) != len(frames):
        raise ValueError(f"Duplicate frames in locked {split} split: {listing}")

    train_seqs = set(manifest.get("sequences_per_split", {}).get("train", []))
    val_seqs = set(manifest.get("sequences_per_split", {}).get("val", []))
    checkpoint_hash = sha256_file(checkpoint_path)
    meta_path = checkpoint_path.with_suffix(".meta.json")
    metadata = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("checkpoint_sha256") != checkpoint_hash:
            raise ValueError(f"Checkpoint SHA-256 does not match {meta_path}")
        train_seqs.update(metadata.get("split_sequences", {}).get("train", []))
        val_seqs.update(metadata.get("split_sequences", {}).get("val", []))
    sequences = {Path(rel).parts[0] for rel in frames}
    forbidden = val_seqs if split == "test" else set(manifest["sequences_per_split"]["test"])
    leaked = sorted(sequences.intersection(train_seqs.union(forbidden)))
    if leaked:
        raise ValueError(f"{split} split shares sequences with another split: {leaked}")
    if (sequences != set(manifest["sequences_per_split"][split])
            or len(frames) != manifest["counts_per_split"][split]):
        raise ValueError(f"{listing.name} disagrees with the split manifest.")
    verify_frame_list_hash(manifest, yolo_dir, split)

    gt_by_image: dict[str, list[list[float]]] = {}
    preds_by_image: dict[str, list[dict]] = {}
    labels_root = Path(manifest.get("yolo_dir", yolo_dir)) / "labels"
    predict = load_crack_predictor(checkpoint_path)

    for rel in frames:
        img_path = subset_dir / rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing {split} image: {img_path}")
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise ValueError(f"Unreadable {split} image: {img_path}")
        img_h, img_w = frame.shape[:2]

        lbl_path = (labels_root / rel).with_suffix(".txt")
        gt_by_image[rel] = _yolo_file_to_xyxy(lbl_path, img_w, img_h)
        preds_by_image[rel] = predict(frame, conf_threshold)

    metrics = compute_detection_metrics(
        gt_by_image=gt_by_image,
        preds_by_image=preds_by_image,
        iou_threshold=iou_threshold,
        max_review_samples=max_review_samples,
    )

    if review_dir is not None:
        review_dir.mkdir(parents=True, exist_ok=True)
        review_targets = {
            item["image"]
            for group in metrics["review_samples"].values()
            for item in group
        }
        for rel in sorted(review_targets):
            frame = cv2.imread(str(subset_dir / rel))
            if frame is None:
                continue
            for gx1, gy1, gx2, gy2 in gt_by_image[rel]:
                cv2.rectangle(frame, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (0, 165, 255), 2)
            for pred in preds_by_image[rel]:
                px1, py1, px2, py2 = [int(round(v)) for v in pred["bbox_xyxy"]]
                cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
            out_img = review_dir / rel
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), frame)

    report = {
        "dataset_version": DATASET_VERSION,
        "class_name": "crack",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "backend": metadata.get("backend", "smoke" if checkpoint_path.suffix == ".json" else "ultralytics"),
        "split": split,
        f"{split}_split_sha256": sha256_file(listing),
        "yolo_dir": str(yolo_dir),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        f"{split}_sequences": sorted(sequences),
        f"{split}_image_count": len(frames),
        "metrics": metrics,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for evaluating a crack detector on unseen test sequences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--yolo-dir", type=Path, default=DEFAULT_YOLO_DIR)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--save-review-images", action="store_true")
    parser.add_argument("--review-dir", type=Path)
    args = parser.parse_args(argv)
    if args.report is None:
        args.report = DEFAULT_REPORT_PATH if args.split == "test" else DEFAULT_REPORT_PATH.with_name("beltcrack_validation.json")
    if args.review_dir is None:
        args.review_dir = DEFAULT_REVIEW_DIR if args.split == "test" else DEFAULT_REVIEW_DIR.with_name("beltcrack_validation_review")

    try:
        report = evaluate_split(
            split=args.split,
            checkpoint_path=args.checkpoint,
            yolo_dir=args.yolo_dir,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            report_path=args.report,
            review_dir=args.review_dir if args.save_review_images else None,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    m = report["metrics"]
    print(f"Dataset: {report['dataset_version']} | Class: {report['class_name']}")
    print(f"Checkpoint SHA-256: {report['checkpoint_sha256']}")
    print(f"Thresholds: conf={report['conf_threshold']} iou={report['iou_threshold']}")
    print(
        f"{args.split} sequences: {report[args.split + '_sequences']} "
        f"({report[args.split + '_image_count']} images) | "
        f"Precision={m['precision']:.4f} Recall={m['recall']:.4f} mAP@{args.iou:.2f}={m['map50']:.4f}"
    )
    print(f"Report written to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
