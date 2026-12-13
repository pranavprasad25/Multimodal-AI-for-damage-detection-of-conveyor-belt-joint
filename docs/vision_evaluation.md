# BeltCrack Unseen-Sequence Evaluation (T21)

`scripts/evaluate_crack_detector.py` evaluates a trained crack-detector checkpoint from T20 (`scripts/train_crack_detector.py`) against the locked unseen test sequences from T19 (`data/processed/beltcrack_yolo/test.txt` and `split_manifest.json`).

> [!IMPORTANT]
> **Keep restricted images, weights, and evaluation artifacts outside Git.** Reports write to `outputs/beltcrack_eval_report.json` and review overlays write to `outputs/beltcrack_eval_review/`, both ignored by [.gitignore](../.gitignore).

## Reproducible Evaluation Command

Once `BeltCrack14ks` is staged, split, and trained (`checkpoints/beltcrack-yolo-v1.pt`), run:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_crack_detector --checkpoint checkpoints/beltcrack-yolo-v1.pt --yolo-dir data/processed/beltcrack_yolo --conf 0.25 --iou 0.50 --save-review-images
```

### Recorded Outputs
- **Single supported class:** `crack`
- **Metrics:** `precision`, `recall`, `f1`, and `map50` (all-point interpolated AP at IoU ≥ `0.50` and confidence ≥ `0.25`)
- **Provenance:** `dataset_version`, `checkpoint_sha256`, `test_sequences`, and `test_image_count`
- **Error review categories:** `true_detections` (TP), `missed_cracks` (FN — e.g. small cracks, motion blur, low light), and `false_positives` (FP — e.g. belt seams, surface texture)

## Status

| Check | Status | Notes |
| --- | --- | --- |
| Metric math, leakage guard, and CLI fixture check (`tests/test_evaluate_crack_detector.py`) | Passed | Verified IoU matching, TP/FP/FN precision/recall/mAP@0.50, overlap rejection using checkpoint metadata, SHA-256 for the checkpoint and test list, and review image rendering on a synthetic fixture. The report identifies the backend. |
| Real `BeltCrack14ks` unseen-sequence metrics | Pending | Pending real checkpoint from #79 and manual ScienceDB staging per [docs/beltcrack_staging.md](beltcrack_staging.md). Real metrics will be recorded here only after running against the authorized test sequences. |
