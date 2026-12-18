"""Prepare sequence-level vision splits and dataset config for BeltCrack YOLO training."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from scripts.convert_beltcrack_coco_to_yolo import DEFAULT_OUTPUT_DIR as DEFAULT_YOLO_DIR
from scripts.inspect_beltcrack import DEFAULT_SUBSET, REPO_ROOT, resolve_subset_dir


SPLIT_NAMES = ("train", "val", "test")


def _sequence_id_for_rel_path(rel_path: str) -> str:
    path = Path(rel_path)
    parts = path.parts
    if path.anchor or ".." in parts or len(parts) < 2:
        raise ValueError(
            f"Expected sequence-relative path '<sequence>/<frame>', got {rel_path!r}"
        )
    return parts[0]


def _load_valid_class_ids(yolo_dir: Path) -> set[int]:
    classes_file = yolo_dir / "classes.txt"
    if not classes_file.is_file():
        raise FileNotFoundError(f"Missing classes.txt in {yolo_dir}")
    classes = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not classes:
        raise ValueError(f"Empty classes.txt in {yolo_dir}")
    return set(range(len(classes)))


def read_yolo_boxes(label_path: Path, valid_class_ids: set[int]) -> list[list[float]]:
    """Read normalized center, width and height, rejecting invalid annotations."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing YOLO label file: {label_path}")

    boxes = []
    for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed YOLO label at {label_path}:{line_no}: {raw_line!r}")
        try:
            class_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"Non-numeric YOLO label at {label_path}:{line_no}: {raw_line!r}") from exc

        if class_id not in valid_class_ids:
            raise ValueError(
                f"Inconsistent class ID {class_id} at {label_path}:{line_no} "
                f"(expected one of {sorted(valid_class_ids)})"
            )
        if any(not 0.0 <= v <= 1.0 for v in coords):
            raise ValueError(f"Out-of-bounds YOLO coords at {label_path}:{line_no}: {coords}")
        if coords[2] == 0 or coords[3] == 0:
            raise ValueError(f"Empty YOLO box at {label_path}:{line_no}")
        boxes.append(coords)
    return boxes


def _collect_author_splits(subset_dir: Path) -> dict[str, list[str]] | None:
    """Read author train/val/test COCO JSONs when present under annotations/<split>/coco.json."""
    found: dict[str, list[str]] = {}
    any_found = False
    for split in SPLIT_NAMES:
        coco_path = subset_dir / "annotations" / split / "coco.json"
        if coco_path.is_file():
            any_found = True
            data = json.loads(coco_path.read_text(encoding="utf-8"))
            found[split] = [str(img["file_name"]) for img in data.get("images", [])]
        else:
            found[split] = []

    return found if any_found else None


def _collect_single_coco_frames(subset_dir: Path) -> list[str]:
    json_files = sorted(subset_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No COCO annotation JSON found under {subset_dir}")
    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    return [str(img["file_name"]) for img in data.get("images", [])]


def _assign_sequences_deterministically(frames: list[str]) -> dict[str, list[str]]:
    """Assign each sequence deterministically to a single split when no author split files exist."""
    seq_to_frames: dict[str, list[str]] = {}
    for rel in frames:
        seq_id = _sequence_id_for_rel_path(rel)
        seq_to_frames.setdefault(seq_id, []).append(rel)

    sequences = sorted(seq_to_frames)
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for idx, seq_id in enumerate(sequences):
        if len(sequences) >= 3 and idx == len(sequences) - 1:
            target = "test"
        elif len(sequences) >= 2 and idx == max(1, len(sequences) - 2):
            target = "val"
        elif idx % 5 == 4:
            target = "test"
        elif idx % 5 == 3:
            target = "val"
        else:
            target = "train"
        splits[target].extend(seq_to_frames[seq_id])
    return splits


def write_ultralytics_dataset(
    subset_dir: Path,
    labels_root: Path,
    out_dir: Path,
    splits: dict[str, list[str]],
    classes: list[str],
) -> Path:
    """Stage image/label pairs in the layout inferred by the Ultralytics loader."""
    layout = (out_dir / "ultralytics").resolve()
    layout.mkdir(parents=True, exist_ok=True)
    for cache in (layout / "labels").rglob("*.cache"):
        cache.unlink()
    config = {"path": layout.as_posix(), "names": classes}
    for split in SPLIT_NAMES:
        image_paths = []
        for rel in splits[split]:
            relative_path = Path(rel)
            image = layout / "images" / split / relative_path
            label = (layout / "labels" / split / relative_path).with_suffix(".txt")
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            # The loader can repair JPEG files in place. Keep its copies separate from raw data.
            shutil.copyfile(subset_dir / relative_path, image)
            shutil.copyfile((labels_root / relative_path).with_suffix(".txt"), label)
            image_paths.append(image.as_posix())

        image_list = layout / f"{split}.txt"
        image_list.write_text("".join(f"{path}\n" for path in image_paths), encoding="utf-8")
        if image_paths or split != "test":
            config[split] = image_list.name

    dataset_yaml = out_dir / "dataset.yaml"
    dataset_yaml.write_text(
        "".join(f"{key}: {json.dumps(value, ensure_ascii=False)}\n" for key, value in config.items()),
        encoding="utf-8",
    )
    return dataset_yaml


def prepare_vision_splits(
    subset_dir: Path,
    yolo_dir: Path,
    output_dir: Path | None = None,
    split_map: dict[str, list[str]] | None = None,
) -> dict:
    """Validate sequence-level splits and write manifests + dataset.yaml."""
    out_dir = output_dir or yolo_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_root = yolo_dir / "labels"
    valid_class_ids = _load_valid_class_ids(yolo_dir)

    if split_map is not None:
        split_source = "custom_split_map"
        all_frames = _collect_single_coco_frames(subset_dir)
        seq_to_split: dict[str, str] = {}
        for split in SPLIT_NAMES:
            for seq_id in split_map.get(split, []):
                if seq_id in seq_to_split and seq_to_split[seq_id] != split:
                    raise ValueError(
                        f"Sequence {seq_id!r} crosses splits: {seq_to_split[seq_id]} and {split}"
                    )
                seq_to_split[seq_id] = split

        splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
        for rel in all_frames:
            seq_id = _sequence_id_for_rel_path(rel)
            if seq_id not in seq_to_split:
                raise ValueError(f"Sequence {seq_id!r} missing from split_map")
            splits[seq_to_split[seq_id]].append(rel)
    else:
        author_splits = _collect_author_splits(subset_dir)
        if author_splits is not None:
            split_source = "author_coco_splits"
            splits = author_splits
        else:
            split_source = "sequence_deterministic"
            splits = _assign_sequences_deterministically(_collect_single_coco_frames(subset_dir))

    seen_frames_global: dict[str, str] = {}
    seen_sequences_global: dict[str, str] = {}
    sequences_per_split: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}

    for split in SPLIT_NAMES:
        split_frames = splits.get(split, [])
        seen_in_split: set[str] = set()
        split_seqs: set[str] = set()

        for rel in split_frames:
            normalized_rel = Path(rel).as_posix()
            if normalized_rel in seen_in_split:
                raise ValueError(f"Duplicate frame {normalized_rel!r} within split {split!r}")
            if normalized_rel in seen_frames_global:
                raise ValueError(
                    f"Frame {normalized_rel!r} overlaps between {seen_frames_global[normalized_rel]!r} and {split!r}"
                )
            seen_in_split.add(normalized_rel)
            seen_frames_global[normalized_rel] = split

            seq_id = _sequence_id_for_rel_path(normalized_rel)
            if seq_id in seen_sequences_global and seen_sequences_global[seq_id] != split:
                raise ValueError(
                    f"Sequence {seq_id!r} crosses splits: {seen_sequences_global[seq_id]} and {split}"
                )
            seen_sequences_global[seq_id] = split
            split_seqs.add(seq_id)

            if not (subset_dir / normalized_rel).is_file():
                raise FileNotFoundError(f"Missing {split} image file: {subset_dir / normalized_rel}")
            label_path = (labels_root / normalized_rel).with_suffix(".txt")
            read_yolo_boxes(label_path, valid_class_ids)

        sequences_per_split[split] = sorted(split_seqs)

    for split in SPLIT_NAMES:
        lines = [Path(rel).as_posix() for rel in splits.get(split, [])]
        manifest_txt = out_dir / f"{split}.txt"
        manifest_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    classes = [
        line.strip()
        for line in (yolo_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset_yaml = write_ultralytics_dataset(subset_dir, labels_root, out_dir, splits, classes)

    counts_per_split = {split: len(splits.get(split, [])) for split in SPLIT_NAMES}
    manifest = {
        "subset_dir": subset_dir.resolve().as_posix(),
        "yolo_dir": yolo_dir.resolve().as_posix(),
        "output_dir": out_dir.resolve().as_posix(),
        "split_source": split_source,
        "sequences_per_split": sequences_per_split,
        "counts_per_split": counts_per_split,
        "frame_list_sha256": {
            split: hashlib.sha256((out_dir / f"{split}.txt").read_bytes()).hexdigest()
            for split in SPLIT_NAMES
        },
        "dataset_yaml": dataset_yaml.resolve().as_posix(),
        "ultralytics_layout": 1,
        "checks": {
            "duplicate_frames": 0,
            "missing_labels": 0,
            "inconsistent_class_ids": 0,
            "sequence_cross_split_overlap": 0,
            "train_test_overlap": 0,
        },
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for preparing sequence-level BeltCrack vision splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help="Root dataset directory")
    parser.add_argument("--subset", default=DEFAULT_SUBSET, help=f"BeltCrack subset name (default: {DEFAULT_SUBSET})")
    parser.add_argument("--yolo-dir", type=Path, default=DEFAULT_YOLO_DIR, help="Directory with converted YOLO labels")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for manifests and dataset.yaml")
    parser.add_argument("--split-map", type=Path, default=None, help="Optional JSON mapping train/val/test to sequence IDs")
    args = parser.parse_args(argv)

    subset_dir = resolve_subset_dir(args.data_dir, args.subset)
    if not subset_dir.is_dir():
        parser.exit(1, f"Error: Staged BeltCrack directory not found at {subset_dir}.\n")

    split_map = None
    if args.split_map is not None:
        split_map = json.loads(args.split_map.read_text(encoding="utf-8"))

    try:
        manifest = prepare_vision_splits(
            subset_dir=subset_dir,
            yolo_dir=args.yolo_dir,
            output_dir=args.output_dir,
            split_map=split_map,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Split source: {manifest['split_source']}")
    print(f"Counts per split: {manifest['counts_per_split']}")
    print(f"Sequences per split: {manifest['sequences_per_split']}")
    print(f"Dataset config: {manifest['dataset_yaml']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
