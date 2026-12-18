"""Train a BeltCrack crack detector or run independent checkpoint inference."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np

from scripts.convert_beltcrack_coco_to_yolo import DEFAULT_OUTPUT_DIR as DEFAULT_YOLO_DIR
from scripts.inspect_beltcrack import REPO_ROOT
from scripts.prepare_vision_splits import write_ultralytics_dataset


DEFAULT_WEIGHTS = "yolov8n.pt"
DEFAULT_IMGSZ = 640
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 50
DEFAULT_BATCH = 16
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "beltcrack-yolo-v1.pt"
DEFAULT_SMOKE_CHECKPOINT = REPO_ROOT / "checkpoints" / "beltcrack-smoke-v1.json"
DATASET_VERSION = "BeltCrack14ks (ScienceDB V1 / doi:10.57760/sciencedb.31181)"


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _sequence_from_rel_path(rel_path: str) -> str:
    path = Path(rel_path)
    parts = path.parts
    if path.anchor or ".." in parts or len(parts) < 2:
        raise ValueError(f"Expected sequence-relative path '<seq>/<frame>', got {rel_path!r}")
    return parts[0]


def verify_frame_list_hash(manifest: dict, directory: Path, split: str) -> None:
    """Support old manifests without hashes, but enforce every hash on new ones."""
    if "frame_list_sha256" in manifest:
        hashes = manifest["frame_list_sha256"]
        if not isinstance(hashes, dict) or hashes.get(split) != sha256_file(directory / f"{split}.txt"):
            raise ValueError(f"Changed {split} frame list since split preparation.")


def verify_training_inputs(yolo_dir: Path) -> dict:
    """Verify split manifest, label discovery, and train/val sequence disjointness."""
    manifest_path = yolo_dir / "split_manifest.json"
    dataset_yaml = yolo_dir / "dataset.yaml"

    for required in (manifest_path, dataset_yaml):
        if not required.is_file():
            raise FileNotFoundError(
                f"Required split artifact missing: {required}. "
                "Run scripts/prepare_vision_splits.py first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    converted_dir = Path(manifest.get("yolo_dir", yolo_dir))
    classes_path = converted_dir / "classes.txt"
    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if classes != ["crack"]:
        raise ValueError(f"Expected classes ['crack'] in {classes_path}, got {classes}")

    subset_dir = Path(manifest["subset_dir"])
    labels_root = converted_dir / "labels"

    train_lines = [l.strip() for l in (yolo_dir / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_lines = [l.strip() for l in (yolo_dir / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_lines = [l.strip() for l in (yolo_dir / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]

    if not train_lines or not val_lines:
        raise ValueError(
            f"Both train.txt ({len(train_lines)} frames) and val.txt ({len(val_lines)} frames) "
            "must be non-empty before training."
        )

    train_seqs = {_sequence_from_rel_path(rel) for rel in train_lines}
    val_seqs = {_sequence_from_rel_path(rel) for rel in val_lines}
    overlap_seqs = sorted(train_seqs.intersection(val_seqs))
    if overlap_seqs:
        raise ValueError(f"Train and validation lists share sequences: {overlap_seqs}")
    test_seqs = {_sequence_from_rel_path(rel) for rel in test_lines}
    overlap_seqs = sorted(test_seqs.intersection(train_seqs | val_seqs))
    if overlap_seqs:
        raise ValueError(f"Test list shares sequences with training or validation: {overlap_seqs}")

    split_frames = {"train": train_lines, "val": val_lines, "test": test_lines}
    for split_name, lines in split_frames.items():
        for rel in lines:
            img_path = subset_dir / rel
            lbl_path = (labels_root / rel).with_suffix(".txt")
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing {split_name} image file: {img_path}")
            if not lbl_path.is_file():
                raise FileNotFoundError(f"Missing {split_name} YOLO label file: {lbl_path}")

    if manifest.get("ultralytics_layout"):
        layout = (yolo_dir / "ultralytics").resolve()
        for split_name, lines in split_frames.items():
            staged_list = layout / f"{split_name}.txt"
            expected = [(layout / "images" / split_name / rel).as_posix() for rel in lines]
            if not staged_list.is_file() or staged_list.read_text(encoding="utf-8").splitlines() != expected:
                raise ValueError(
                    f"The generated Ultralytics {split_name} list differs from the verified split. "
                    "Run scripts/prepare_vision_splits.py again."
                )

    for split_name in split_frames:
        verify_frame_list_hash(manifest, yolo_dir, split_name)

    return {
        "manifest": manifest,
        "subset_dir": subset_dir,
        "dataset_yaml": dataset_yaml,
        "labels_root": labels_root,
        "classes": classes,
        "train_frames": train_lines,
        "val_frames": val_lines,
        "test_frames": test_lines,
        "train_sequences": sorted(train_seqs),
        "val_sequences": sorted(val_seqs),
    }


def _train_smoke_artifact(
    verified: dict,
    checkpoint_path: Path,
    imgsz: int,
    seed: int,
) -> Path:
    """Fit a lightweight deterministic crack-box artifact for CI/fixture smoke verification."""
    labels_root = verified["labels_root"]
    box_widths: list[float] = []
    box_heights: list[float] = []

    for rel in verified["train_frames"]:
        lbl_path = (labels_root / rel).with_suffix(".txt")
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                box_widths.append(float(parts[3]))
                box_heights.append(float(parts[4]))

    mean_w = float(np.mean(box_widths)) if box_widths else 0.2
    mean_h = float(np.mean(box_heights)) if box_heights else 0.2

    artifact = {
        "backend": "smoke",
        "classes": {0: "crack"},
        "imgsz": imgsz,
        "seed": seed,
        "mean_norm_wh": [mean_w, mean_h],
        "train_box_count": len(box_widths),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return checkpoint_path


def _train_ultralytics(
    verified: dict,
    checkpoint_path: Path,
    weights: str,
    imgsz: int,
    seed: int,
    epochs: int,
    batch: int,
) -> Path:
    """Fine-tune a YOLO detector via ultralytics and export best.pt."""
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed in this environment. "
            "Install ultralytics in your GPU training environment or use --backend smoke for fixture verification."
        ) from exc

    dataset_yaml = verified["dataset_yaml"]
    if not verified["manifest"].get("ultralytics_layout"):
        dataset_yaml = write_ultralytics_dataset(
            verified["subset_dir"],
            verified["labels_root"],
            dataset_yaml.parent,
            {split: verified[f"{split}_frames"] for split in ("train", "val", "test")},
            verified["classes"],
        )

    model = ultralytics.YOLO(weights)
    run_dir = REPO_ROOT / "outputs" / "yolo_runs"
    model.train(
        data=str(dataset_yaml.resolve()),
        imgsz=imgsz,
        seed=seed,
        epochs=epochs,
        batch=batch,
        project=str(run_dir),
        name="beltcrack_v1",
        exist_ok=False,
    )
    best_pt = Path(model.trainer.best)
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at {best_pt}")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, checkpoint_path)
    return checkpoint_path


def train_detector(
    yolo_dir: Path,
    checkpoint_path: Path,
    backend: str = "ultralytics",
    weights: str = DEFAULT_WEIGHTS,
    imgsz: int = DEFAULT_IMGSZ,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    batch: int = DEFAULT_BATCH,
    command_str: str | None = None,
) -> dict:
    """Verify inputs, train the requested backend, and write checkpoint + metadata."""
    verified = verify_training_inputs(yolo_dir)

    if backend == "smoke":
        saved_ckpt = _train_smoke_artifact(verified, checkpoint_path, imgsz, seed)
        detector_name = "smoke-crack-detector"
        base_weights = "fixture-smoke"
    elif backend == "ultralytics":
        saved_ckpt = _train_ultralytics(
            verified, checkpoint_path, weights, imgsz, seed, epochs, batch
        )
        detector_name = f"ultralytics-{Path(weights).stem}"
        base_weights = weights
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'ultralytics' or 'smoke'.")

    ckpt_sha256 = sha256_file(saved_ckpt)
    meta = {
        "detector": detector_name,
        "backend": backend,
        "base_weights": base_weights,
        "dataset_version": DATASET_VERSION,
        "imgsz": imgsz,
        "seed": seed,
        "epochs": epochs if backend == "ultralytics" else 1,
        "batch": batch,
        "classes": verified["classes"],
        "training_command": command_str or " ".join(sys.argv),
        "checkpoint_path": str(saved_ckpt),
        "checkpoint_sha256": ckpt_sha256,
        "split_sequences": {
            "train": verified["train_sequences"],
            "val": verified["val_sequences"],
        },
        "counts": {
            "train": len(verified["train_frames"]),
            "val": len(verified["val_frames"]),
            "test": len(verified["test_frames"]),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": _pkg_version("numpy"),
            "opencv-python-headless": _pkg_version("opencv-python-headless"),
            "ultralytics": _pkg_version("ultralytics"),
            "torch": _pkg_version("torch"),
        },
    }
    meta_path = saved_ckpt.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _smoke_predictor(artifact: dict) -> Callable[[np.ndarray, float], list[dict]]:
    classes = {int(k): v for k, v in artifact["classes"].items()}

    def predict(frame: np.ndarray, conf: float) -> list[dict]:
        img_h, img_w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Locate the darkest anomaly region as a deterministic smoke-check detection
        min_val, max_val, min_loc, _ = cv2.minMaxLoc(gray)
        contrast = float(max_val - min_val) / 255.0
        confidence = min(0.99, contrast)
        if confidence < max(0.05, conf):
            return []
        mw, mh = artifact["mean_norm_wh"]
        bw = max(4.0, mw * img_w)
        bh = max(4.0, mh * img_h)
        cx, cy = float(min_loc[0]), float(min_loc[1])
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(float(img_w), cx + bw / 2.0)
        y2 = min(float(img_h), cy + bh / 2.0)
        return [
            {
                "class_id": 0,
                "class_name": classes[0],
                "confidence": round(confidence, 4),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        ]

    return predict


def load_crack_predictor(checkpoint_path: Path) -> Callable[[np.ndarray, float], list[dict]]:
    """Load a checkpoint once and return a predictor for decoded BGR frames."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if checkpoint_path.suffix == ".json":
        return _smoke_predictor(json.loads(checkpoint_path.read_text(encoding="utf-8")))

    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as exc:
        raise RuntimeError("ultralytics is required to load .pt checkpoints.") from exc

    model = ultralytics.YOLO(str(checkpoint_path))
    if model.names != {0: "crack"}:
        raise ValueError(f"Expected a single crack class in {checkpoint_path}, found {model.names!r}")

    def predict(frame: np.ndarray, conf: float) -> list[dict]:
        result = model.predict(source=frame, conf=conf, verbose=False)[0]
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            detections.append({
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)),
                "confidence": round(float(box.conf[0].item()), 4),
                "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            })
        return detections

    return predict


def load_and_predict(checkpoint_path: Path, image_path: Path, conf: float = 0.25) -> list[dict]:
    """Independently load a saved checkpoint and return crack predictions for one image."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Unreadable image file: {image_path}")
    return load_crack_predictor(checkpoint_path)(frame, conf)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for training or predicting with the BeltCrack detector."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Verify splits and train the crack detector")
    train_p.add_argument("--yolo-dir", type=Path, default=DEFAULT_YOLO_DIR)
    train_p.add_argument("--backend", choices=("ultralytics", "smoke"), default="ultralytics")
    train_p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    train_p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    train_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_p.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    train_p.add_argument("--checkpoint", type=Path, default=None)

    pred_p = subparsers.add_parser("predict", help="Load a saved checkpoint and predict on one image")
    pred_p.add_argument("--checkpoint", type=Path, required=True)
    pred_p.add_argument("--image", type=Path, required=True)
    pred_p.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            ckpt = args.checkpoint or (
                DEFAULT_SMOKE_CHECKPOINT if args.backend == "smoke" else DEFAULT_CHECKPOINT
            )
            meta = train_detector(
                yolo_dir=args.yolo_dir,
                checkpoint_path=ckpt,
                backend=args.backend,
                weights=args.weights,
                imgsz=args.imgsz,
                seed=args.seed,
                epochs=args.epochs,
                batch=args.batch,
            )
            print(f"Checkpoint saved: {meta['checkpoint_path']}")
            print(f"SHA-256: {meta['checkpoint_sha256']}")
            print(f"Train/Val sequences: {meta['split_sequences']}")
            return 0

        detections = load_and_predict(args.checkpoint, args.image, conf=args.conf)
        print(json.dumps({"image": str(args.image), "detections": detections}, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
