"""Convert BeltCrack COCO bounding-box annotations into normalized YOLO labels."""

import argparse
import json
import math
from pathlib import Path

import cv2

from scripts.inspect_beltcrack import (
    DEFAULT_SUBSET,
    REPO_ROOT,
    find_coco_annotations,
    resolve_subset_dir,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "beltcrack_yolo"
DEFAULT_PREVIEW_DIR = REPO_ROOT / "outputs" / "beltcrack_yolo_preview"
TARGET_CATEGORY_NAME = "crack"
YOLO_CLASS_ID = 0


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _safe_relative_image_path(file_name: str) -> Path:
    """Validate that a COCO file_name stays relative without path traversal."""
    rel = Path(file_name)
    if rel.is_absolute() or ".." in rel.parts or not file_name.strip():
        raise ValueError(f"Unsafe or empty COCO image file_name: {file_name!r}")
    return rel


def coco_box_to_yolo(
    bbox: list[float], img_width: float, img_height: float
) -> tuple[float, float, float, float]:
    """Convert one COCO [x, y, w, h] pixel box to normalized YOLO (cx, cy, w, h)."""
    if not (_is_finite_number(img_width) and _is_finite_number(img_height)):
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Non-positive image dimensions: {img_width}x{img_height}")

    if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_finite_number(v) for v in bbox):
        raise ValueError(f"Malformed COCO bbox: {bbox!r}")

    x, y, w, h = [float(v) for v in bbox]
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise ValueError(f"Negative origin or non-positive size in bbox: {bbox!r}")
    if x + w > img_width or y + h > img_height:
        raise ValueError(
            f"Bbox {bbox!r} exceeds image bounds ({img_width}x{img_height})"
        )

    cx = (x + w / 2.0) / float(img_width)
    cy = (y + h / 2.0) / float(img_height)
    nw = w / float(img_width)
    nh = h / float(img_height)
    return cx, cy, nw, nh


def _resolve_image_dimensions(
    img_info: dict, subset_dir: Path, rel_path: Path
) -> tuple[float, float] | None:
    width = img_info.get("width")
    height = img_info.get("height")
    if _is_finite_number(width) and _is_finite_number(height) and width > 0 and height > 0:
        return float(width), float(height)

    img_path = subset_dir / rel_path
    if img_path.is_file():
        frame = cv2.imread(str(img_path))
        if frame is not None:
            h, w = frame.shape[:2]
            if w > 0 and h > 0:
                return float(w), float(h)
    return None


def convert_coco_to_yolo(
    subset_dir: Path,
    annotations_file: Path,
    output_dir: Path,
    preview_dir: Path | None = None,
    sample_count: int = 0,
    target_category: str = TARGET_CATEGORY_NAME,
) -> dict:
    """Convert COCO annotations to sequence-preserving YOLO .txt files and optional overlays."""
    with annotations_file.open("r", encoding="utf-8") as handle:
        coco_data = json.load(handle)

    for key in ("images", "annotations", "categories"):
        if key not in coco_data or not isinstance(coco_data[key], list):
            raise ValueError(f"Invalid COCO annotation file {annotations_file}: missing list '{key}'.")

    categories = {cat["id"]: str(cat["name"]).strip() for cat in coco_data["categories"]}
    valid_category_ids = {
        cat_id for cat_id, name in categories.items() if name.lower() == target_category.lower()
    }

    images_by_id = {img["id"]: img for img in coco_data["images"]}
    labels_root = output_dir / "labels"
    labels_root.mkdir(parents=True, exist_ok=True)
    (output_dir / "classes.txt").write_text(f"{target_category}\n", encoding="utf-8")

    skipped_reasons = {
        "missing_image_id": 0,
        "unknown_category": 0,
        "invalid_dimensions": 0,
        "invalid_box": 0,
    }
    yolo_lines_by_image: dict[int, list[str]] = {img["id"]: [] for img in coco_data["images"]}
    source_boxes_by_image: dict[int, list[list[float]]] = {}
    converted_box_count = 0

    for ann in coco_data["annotations"]:
        image_id = ann.get("image_id")
        if image_id not in images_by_id:
            skipped_reasons["missing_image_id"] += 1
            continue

        cat_id = ann.get("category_id")
        if cat_id not in valid_category_ids:
            skipped_reasons["unknown_category"] += 1
            continue

        img_info = images_by_id[image_id]
        rel_path = _safe_relative_image_path(str(img_info.get("file_name", "")))
        dims = _resolve_image_dimensions(img_info, subset_dir, rel_path)
        if dims is None:
            skipped_reasons["invalid_dimensions"] += 1
            continue

        try:
            cx, cy, nw, nh = coco_box_to_yolo(ann.get("bbox"), dims[0], dims[1])
        except ValueError:
            skipped_reasons["invalid_box"] += 1
            continue

        yolo_lines_by_image[image_id].append(
            f"{YOLO_CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        )
        source_boxes_by_image.setdefault(image_id, []).append(
            [float(v) for v in ann["bbox"]]
        )
        converted_box_count += 1

    label_files_written: list[Path] = []
    for img_info in coco_data["images"]:
        rel_path = _safe_relative_image_path(str(img_info.get("file_name", "")))
        label_path = (labels_root / rel_path).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        lines = yolo_lines_by_image[img_info["id"]]
        content = "\n".join(lines) + ("\n" if lines else "")
        label_path.write_text(content, encoding="utf-8")
        label_files_written.append(label_path)

    rendered_previews: list[Path] = []
    missing_preview_images: list[str] = []
    if preview_dir is not None and sample_count > 0:
        preview_dir.mkdir(parents=True, exist_ok=True)
        candidates = [
            img for img in coco_data["images"] if yolo_lines_by_image.get(img["id"])
        ][:sample_count]

        for img_info in candidates:
            rel_path = _safe_relative_image_path(str(img_info["file_name"]))
            img_path = subset_dir / rel_path
            if not img_path.is_file():
                missing_preview_images.append(str(rel_path))
                continue

            frame = cv2.imread(str(img_path))
            if frame is None:
                missing_preview_images.append(str(rel_path))
                continue

            img_h, img_w = frame.shape[:2]
            label_path = (labels_root / rel_path).with_suffix(".txt")
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx_s, cy_s, nw_s, nh_s = parts
                cx_px = float(cx_s) * img_w
                cy_px = float(cy_s) * img_h
                w_px = float(nw_s) * img_w
                h_px = float(nh_s) * img_h
                x1 = int(round(cx_px - w_px / 2.0))
                y1 = int(round(cy_px - h_px / 2.0))
                x2 = int(round(cx_px + w_px / 2.0))
                y2 = int(round(cy_px + h_px / 2.0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"yolo:{target_category}",
                    (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            for sx, sy, sw, sh in source_boxes_by_image.get(img_info["id"], []):
                cv2.rectangle(
                    frame,
                    (int(round(sx)), int(round(sy))),
                    (int(round(sx + sw)), int(round(sy + sh))),
                    (255, 165, 0),
                    1,
                )

            out_preview = preview_dir / rel_path
            out_preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_preview), frame)
            rendered_previews.append(out_preview)

    skipped_total = sum(skipped_reasons.values())
    return {
        "subset_dir": str(subset_dir),
        "annotations_file": str(annotations_file),
        "output_dir": str(output_dir),
        "target_category": target_category,
        "source_categories": list(categories.values()),
        "image_count": len(coco_data["images"]),
        "total_annotations": len(coco_data["annotations"]),
        "converted_box_count": converted_box_count,
        "skipped_box_count": skipped_total,
        "skipped_reasons": skipped_reasons,
        "label_files_written": len(label_files_written),
        "rendered_previews": [str(p) for p in rendered_previews],
        "missing_preview_images": missing_preview_images,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for converting BeltCrack COCO annotations to YOLO labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dataset directory (defaults to CONVEYOR_DATA_DIR or ../SIH26008-datasets)",
    )
    parser.add_argument(
        "--subset",
        default=DEFAULT_SUBSET,
        help=f"BeltCrack subset folder name (default: {DEFAULT_SUBSET})",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Optional explicit path to COCO JSON file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated YOLO labels and classes.txt",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=DEFAULT_PREVIEW_DIR,
        help="Output directory for rendered YOLO vs COCO overlay previews",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=5,
        help="Number of sample frames to overlay with converted YOLO boxes (0 to skip)",
    )
    args = parser.parse_args(argv)

    if args.sample_count < 0:
        parser.exit(1, "Error: --sample-count must be non-negative.\n")

    subset_dir = resolve_subset_dir(args.data_dir, args.subset)
    if not subset_dir.is_dir():
        parser.exit(
            1,
            f"Error: Staged BeltCrack directory not found at {subset_dir}.\n"
            "Download and extract the subset per docs/beltcrack_staging.md.\n",
        )

    try:
        ann_file = find_coco_annotations(subset_dir, args.annotations)
        summary = convert_coco_to_yolo(
            subset_dir=subset_dir,
            annotations_file=ann_file,
            output_dir=args.output_dir,
            preview_dir=args.preview_dir if args.sample_count > 0 else None,
            sample_count=args.sample_count,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Subset directory: {summary['subset_dir']}")
    print(f"Annotations file: {summary['annotations_file']}")
    print(f"Images: {summary['image_count']} | Label files written: {summary['label_files_written']}")
    print(
        f"Converted boxes: {summary['converted_box_count']} | "
        f"Skipped boxes: {summary['skipped_box_count']} {summary['skipped_reasons']}"
    )
    if summary["rendered_previews"]:
        print(f"Rendered {len(summary['rendered_previews'])} overlay preview(s) to {args.preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
