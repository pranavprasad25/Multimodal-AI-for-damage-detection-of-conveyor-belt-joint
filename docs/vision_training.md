# BeltCrack Crack Detector Training & Smoke Check (T20)

`scripts/train_crack_detector.py` verifies the converted YOLO labels and sequence-disjoint splits from T18/T19, trains the conveyor-belt crack detector, records checkpoint provenance and SHA-256 checksums, and supports independent checkpoint loading for inference.

> [!IMPORTANT]
> **Keep raw images, generated labels, and model weights outside Git.** Checkpoints write to `checkpoints/` and training runs write to `outputs/`, both ignored by [.gitignore](../.gitignore).

## Training Configuration (Ultralytics YOLO)

- **Detector & base weights:** `ultralytics` YOLOv8n (`yolov8n.pt`)
- **Dataset version:** `BeltCrack14ks` (ScienceDB `V1` / DOI [`10.57760/sciencedb.31181`](https://doi.org/10.57760/sciencedb.31181))
- **Classes:** Single class `0: crack`
- **Image size (`imgsz`):** `640`
- **Seed:** `42`
- **Default epochs / batch:** `50` / `16`
- **Output checkpoint & retrieval path:** `checkpoints/beltcrack-yolo-v1.pt` + `checkpoints/beltcrack-yolo-v1.meta.json` (shared with teammates via GitHub Release or team storage outside Git)

### Pre-flight Checks (enforced before training)

`verify_training_inputs()` confirms:
1. `split_manifest.json`, `dataset.yaml`, and `classes.txt` (`["crack"]`) exist in `data/processed/beltcrack_yolo/`.
2. `train.txt` and `val.txt` are non-empty and contain **disjoint sequences**.
3. Every image listed in `train.txt`, `val.txt`, and `test.txt` and its paired `.txt` label file exist.

## Commands

### 1. Real `BeltCrack14ks` training (GPU environment with `ultralytics` installed)

```powershell
# Install ultralytics in your training environment, then run:
.\.venv\Scripts\python.exe -m scripts.train_crack_detector train --backend ultralytics --weights yolov8n.pt --imgsz 640 --seed 42 --epochs 50 --batch 16
.\.venv\Scripts\python.exe -m scripts.train_crack_detector predict --checkpoint checkpoints/beltcrack-yolo-v1.pt --image ..\SIH26008-datasets\vision\beltcrack\BeltCrack14ks\<test_seq>\<frame>.jpg
```

### 2. Reproducible fixture smoke check (CPU / CI environment)

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_train_crack_detector.py -v
```

## Status & Blocker

| Check | Status | Notes |
| --- | --- | --- |
| Pre-flight verification, smoke training, SHA-256 metadata, and independent reload/prediction (`tests/test_train_crack_detector.py`) | Passed | Verified end-to-end on a 3-sequence synthetic fixture (`seq_train`, `seq_val`, `seq_test`), returning `class_name: "crack"` on held-out `seq_test/frame_0001.jpg`. |
| Ultralytics training and checkpoint reload on Windows | Passed | Ultralytics 8.4.236 and PyTorch 2.15.0 CPU loaded two training images and one validation image with their labels. One epoch from `yolov8n.yaml` at 64 pixels and batch size 2 wrote `best.pt`. The evaluator reloaded it and scored one separate synthetic frame. It returned zero detections. This run verifies the training and evaluation path. |
| Real `BeltCrack14ks` fine-tuning (`yolov8n.pt`) | Pending | Blocked on manual browser download of the 8 `BeltCrack14ks` RAR volumes from [ScienceDB](https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2) (`distribution: null` in DOI metadata; unzip password `cv205`) per [docs/beltcrack_staging.md](beltcrack_staging.md). |
