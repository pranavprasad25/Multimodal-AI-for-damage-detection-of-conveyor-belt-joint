# BeltCrack Unseen-Sequence Evaluation (T21)

`scripts/evaluate_crack_detector.py` evaluates a trained crack-detector checkpoint from T20 (`scripts/train_crack_detector.py`) against the locked unseen test sequences from T19 (`data/processed/beltcrack_yolo/test.txt` and `split_manifest.json`).

> [!IMPORTANT]
> **Keep restricted images, weights, and evaluation artifacts outside Git.** Reports write to `outputs/beltcrack_eval_report.json` and review overlays write to `outputs/beltcrack_eval_review/`, both ignored by [.gitignore](../.gitignore).

## Development checks

Use `--split val` while comparing checkpoints or thresholds. This reads
`val.txt` without reading test images. By default it writes
`outputs/beltcrack_validation.json` and, if requested, review images in
`outputs/beltcrack_validation_review/`. Omit the option or use `--split test`
only for the final evaluation. Use different explicit output paths for
different runs if you need to keep the results.

New split manifests record SHA-256 values for the exact frame lists. Both
modes check the selected list against the expected sequences, frame count
and digest when present. Older manifests lack the digest check. Generate a
new manifest before freezing the next evaluation. The list digest covers
paths and ordering, not the bytes of individual images or labels.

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
| Partial real-data training and validation | Unsuitable for the demo | See the [comparison and previous test failures](beltcrack_run_record.md). The longer run missed 65 of 78 validation boxes. |
| Complete unseen-sequence metrics | Pending | [#138](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/138) requires [verified staging](beltcrack_staging.md) and a fresh locked test set. |
