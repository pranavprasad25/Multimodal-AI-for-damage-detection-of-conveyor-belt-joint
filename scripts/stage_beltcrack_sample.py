"""Stage a declared sample of embedded BeltCrack LabelMe frames as split COCO files."""

import argparse
import base64
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


def crack_box(shape, width, height):
    if shape.get("label") != "crack" or shape.get("shape_type") != "polygon":
        raise ValueError("Expected a crack polygon.")
    points = shape.get("points")
    if not isinstance(points, list) or len(points) < 3 or any(
        not isinstance(p, list) or len(p) != 2
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in p)
        for p in points
    ):
        raise ValueError("Invalid polygon points.")
    xs, ys = zip(*points)
    x, y = max(0, min(xs)), max(0, min(ys))
    w, h = min(width, max(xs)) - x, min(height, max(ys)) - y
    if w <= 0 or h <= 0:
        raise ValueError("Empty polygon bounds.")
    return [x, y, w, h]


def stage(source, selection, output):
    """Keep author split membership and write the original embedded JPEG bytes."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory.")
    splits = ("train", "val", "test")
    if not isinstance(selection, dict) or set(selection) != set(splits):
        raise ValueError("Declare train, val and test selections.")
    seen, hashes, image_splits = set(), {}, {}
    counts = {}
    for split in splits:
        groups = selection[split]
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f"Missing sequence list for {split}.")
        images, boxes = [], []
        for sequence, frames in sorted(groups.items()):
            if not re.fullmatch(r"data[0-9]+", sequence) or sequence in seen:
                raise ValueError(f"Invalid or repeated sequence {sequence}.")
            seen.add(sequence)
            if (not isinstance(frames, list) or not frames
                    or any(type(f) is not int or f < 0 for f in frames)
                    or len(set(frames)) != len(frames)):
                raise ValueError(f"Invalid frame selection for {sequence}.")
            (output / sequence).mkdir(parents=True)
            for number in sorted(frames):
                name = f"{split}/{sequence}/{number}.json"
                raw = (source / name).read_bytes()
                hashes[name] = hashlib.sha256(raw).hexdigest()
                row = json.loads(raw)
                data = base64.b64decode(row["imageData"], validate=True)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
                if image is None or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
                    raise ValueError(f"Invalid embedded JPEG in {name}.")
                digest = hashlib.sha256(data).hexdigest()
                if image_splits.setdefault(digest, split) != split:
                    raise ValueError(f"Identical image across splits in {name}.")
                height, width = image.shape[:2]
                if (height, width) != (row["imageHeight"], row["imageWidth"]):
                    raise ValueError(f"Image dimensions disagree in {name}.")
                rel = f"{sequence}/{number}.jpg"
                image_id = len(images) + 1
                images.append(dict(id=image_id, file_name=rel, width=width, height=height))
                for shape in row["shapes"]:
                    bbox = crack_box(shape, width, height)
                    boxes.append(dict(id=len(boxes) + 1, image_id=image_id, category_id=1,
                                      bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0))
                (output / rel).write_bytes(data)
        coco = dict(categories=[{"id": 1, "name": "crack"}], images=images, annotations=boxes)
        target = output / "annotations" / split / "coco.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(coco) + "\n", encoding="utf-8")
        counts[split] = {"images": len(images), "boxes": len(boxes)}
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    (output / "source_hashes.json").write_bytes(canonical)
    return {"source_manifest_sha256": digest, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted BeltCrack14ks/json directory")
    parser.add_argument("selection", type=Path, help="Split to sequence to frame numbers")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        selection = json.loads(args.selection.read_text(encoding="utf-8-sig"))
        print(json.dumps(stage(args.source, selection, args.output), indent=2))
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(1, f"Sample staging failed: {exc}\n")


if __name__ == "__main__":
    main()
