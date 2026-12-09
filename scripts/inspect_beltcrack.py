"""Inspect a staged BeltCrack subset and render sample COCO annotations."""

import argparse
import json
import math
import os
from pathlib import Path

import cv2


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT.parent / "SIH26008-datasets"
DEFAULT_SUBSET = "BeltCrack14ks"
BELTCRACK_REL_DIR = Path("vision/beltcrack")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "beltcrack_inspection"


def resolve_subset_dir(data_dir: Path | None = None, subset: str = DEFAULT_SUBSET) -> Path:
    """Resolve the staged BeltCrack subset directory from CLI or CONVEYOR_DATA_DIR."""
    if data_dir is not None:
        base_dir = data_dir.expanduser()
        if not base_dir.is_absolute():
            base_dir = REPO_ROOT / base_dir
    else:
        env_dir = os.environ.get("CONVEYOR_DATA_DIR")
        base_dir = Path(env_dir).expanduser() if env_dir else DEFAULT_DATA_DIR
        if not base_dir.is_absolute():
            base_dir = REPO_ROOT / base_dir

    return base_dir / BELTCRACK_REL_DIR / subset


def find_coco_annotations(subset_dir: Path, annotations_path: Path | None = None) -> Path:
    """Locate the COCO JSON annotation file inside a staged BeltCrack subset."""
    if annotations_path is not None:
        resolved = annotations_path.expanduser()
        return resolved if resolved.is_absolute() else REPO_ROOT / resolved

    preferred = [
        subset_dir / "annotations" / "test" / "coco.json",
        subset_dir / "annotations" / "train" / "coco.json",
        subset_dir / "annotations" / "val" / "coco.json",
    ]
    for path in preferred:
        if path.is_file():
            return path

    json_files = sorted(subset_dir.rglob("*.json"))
    if json_files:
        return json_files[0]

    raise FileNotFoundError(
        f"No COCO annotation JSON found under {subset_dir}. "
        "See docs/beltcrack_staging.md for expected layout."
    )


def inspect_coco_dataset(
    subset_dir: Path,
    annotations_file: Path,
    output_dir: Path,
    sample_count: int = 5,
) -> dict:
    """Validate COCO metadata, check box bounds, and render sample previews."""
    with annotations_file.open("r", encoding="utf-8") as handle:
        coco_data = json.load(handle)

    for key in ("images", "annotations", "categories"):
        if key not in coco_data or not isinstance(coco_data[key], list):
            raise ValueError(f"Invalid COCO annotation file {annotations_file}: missing list '{key}'.")

    categories = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
    images_by_id = {img["id"]: img for img in coco_data["images"]}

    annotations_by_image: dict[int, list[dict]] = {}
    invalid_boxes: list[dict] = []

    for ann in coco_data["annotations"]:
        image_id = ann.get("image_id")
        bbox = ann.get("bbox")
        cat_id = ann.get("category_id")
        if (image_id not in images_by_id or not isinstance(bbox, list) or len(bbox) != 4
                or not all(type(v) in (float, int) and math.isfinite(v) for v in bbox)):
            invalid_boxes.append({"annotation_id": ann.get("id"), "reason": "missing image_id or malformed bbox"})
            continue

        x, y, w, h = bbox
        img_info = images_by_id[image_id]
        img_w = img_info.get("width")
        img_h = img_info.get("height")

        if w <= 0 or h <= 0 or x < 0 or y < 0:
            invalid_boxes.append({"annotation_id": ann.get("id"), "reason": f"non-positive or negative bbox {bbox}"})
            continue
        elif img_w is not None and img_h is not None and (x + w > img_w or y + h > img_h):
            invalid_boxes.append(
                {"annotation_id": ann.get("id"), "reason": f"bbox {bbox} exceeds image size ({img_w}x{img_h})"}
            )
            continue

        if cat_id not in categories:
            invalid_boxes.append({"annotation_id": ann.get("id"), "reason": f"unknown category_id {cat_id}"})
            continue

        annotations_by_image.setdefault(image_id, []).append(ann)

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_files: list[Path] = []
    missing_images: list[str] = []

    sampled_images = [img for img in coco_data["images"] if img["id"] in annotations_by_image][:sample_count]
    if not sampled_images:
        sampled_images = coco_data["images"][:sample_count]

    for sample_number, img_info in enumerate(sampled_images, start=1):
        rel_name = img_info.get("file_name", "")
        img_path = (subset_dir / rel_name).resolve()
        if not img_path.is_relative_to(subset_dir.resolve()):
            raise ValueError(f"Image is outside the selected subset: {rel_name}")
        if not img_path.is_file():
            missing_images.append(rel_name)
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            missing_images.append(rel_name)
            continue

        for ann in annotations_by_image.get(img_info["id"], []):
            x, y, w, h = [int(round(v)) for v in ann["bbox"]]
            label = categories.get(ann["category_id"], str(ann["category_id"]))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        out_name = f"inspected_{sample_number}_{Path(rel_name).name}"
        out_path = output_dir / out_name
        if not cv2.imwrite(str(out_path), frame):
            raise OSError(f"Could not save preview: {out_path}")
        rendered_files.append(out_path)

    return {
        "subset_dir": str(subset_dir),
        "annotations_file": str(annotations_file),
        "categories": list(categories.values()),
        "image_count": len(coco_data["images"]),
        "annotation_count": len(coco_data["annotations"]),
        "invalid_box_count": len(invalid_boxes),
        "invalid_boxes": invalid_boxes[:10],
        "missing_images": missing_images,
        "rendered_files": [str(p) for p in rendered_files],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for inspecting a staged BeltCrack subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory (defaults to CONVEYOR_DATA_DIR or ../SIH26008-datasets)")
    parser.add_argument("--subset", default=DEFAULT_SUBSET, help=f"BeltCrack subset folder name (default: {DEFAULT_SUBSET})")
    parser.add_argument("--annotations", type=Path, default=None, help="Optional explicit path to COCO JSON file")
    parser.add_argument("--sample-count", type=int, default=5, help="Number of sample images to render with bounding boxes")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for rendered preview images")
    args = parser.parse_args(argv)

    if args.sample_count < 0:
        parser.exit(1, "Error: --sample-count must be non-negative.\n")

    subset_dir = resolve_subset_dir(args.data_dir, args.subset)
    if not subset_dir.is_dir():
        parser.exit(
            1,
            f"Error: Staged BeltCrack directory not found at {subset_dir}.\n"
            "Download and extract the subset per docs/beltcrack_staging.md and docs/dataset_sources.md.\n",
        )

    try:
        ann_file = find_coco_annotations(subset_dir, args.annotations)
        summary = inspect_coco_dataset(subset_dir, ann_file, args.output_dir, args.sample_count)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Subset directory: {summary['subset_dir']}")
    print(f"Annotations file: {summary['annotations_file']}")
    print(f"Categories: {', '.join(summary['categories'])}")
    print(f"Images: {summary['image_count']} | Annotations: {summary['annotation_count']}")
    print(f"Invalid/out-of-bounds boxes: {summary['invalid_box_count']}")
    if summary["missing_images"]:
        print(f"Missing/unreadable sampled images: {len(summary['missing_images'])}")
    print(f"Rendered {len(summary['rendered_files'])} preview(s) to {args.output_dir}")
    return int(bool(summary["missing_images"] or summary["invalid_box_count"] or not summary["image_count"]))


if __name__ == "__main__":
    raise SystemExit(main())
