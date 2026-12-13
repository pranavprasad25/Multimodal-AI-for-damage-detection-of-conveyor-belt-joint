# BeltCrack End-to-End Run Record (Issue #91)

This document records the T20/T21 follow-up execution check for **BeltCrack14ks** using the pipeline from [#87](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/87) and [#88](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/88), orchestrated by [scripts/run_beltcrack_pipeline.py](../scripts/run_beltcrack_pipeline.py).

## 1. Data Provenance & Retrieval Check

- **Target dataset:** `BeltCrack14ks` (ScienceDB `V1` / DOI [`10.57760/sciencedb.31181`](https://doi.org/10.57760/sciencedb.31181), CC BY-SA 4.0, 8 RAR volumes, unzip password `cv205`).
- **Local staging check:** Checked `../SIH26008-datasets/vision/beltcrack` and `$env:USERPROFILE\Downloads` for `*BeltCrack*` archives — **not present locally**.
- **Exact blocker:** ScienceDB metadata provides `distribution: null` (no static direct-download URLs; browser-gated download flow on `scidb.cn`), so automated/headless staging is blocked. Running the pipeline without local files exits with status `1` and reports the staging blocker.

## 2. Reproducible Pipeline Command

For a single authorized sequence, use the [staging guide](beltcrack_staging.md) to inspect its annotations. The full command needs staged train, validation, and test sequences under `../SIH26008-datasets/vision/beltcrack/BeltCrack14ks/`.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_beltcrack_pipeline --backend ultralytics --imgsz 640 --seed 42 --epochs 50 --batch 16 --conf 0.25 --iou 0.50 --review-dir outputs/beltcrack_eval_review
```

This executes in order:
1. `scripts/inspect_beltcrack.py` — COCO inspection and sample rendering
2. `scripts/convert_beltcrack_coco_to_yolo.py` — sequence-preserving COCO-to-YOLO conversion
3. `scripts/prepare_vision_splits.py` — sequence-disjoint `train`/`val`/`test` manifests and `dataset.yaml`
4. `scripts/train_crack_detector.py` — detector fine-tuning and SHA-256 checkpoint provenance
5. `scripts/evaluate_crack_detector.py` — locked unseen-sequence evaluation (`precision`, `recall`, `map50`)

The run record includes the checkpoint and test-list SHA-256. A `--backend smoke` run writes separate default reports so those results can be kept alongside the Ultralytics run.

## 3. Recorded Results

| Run | Status | Split (`train`/`val`/`test`) | Checkpoint SHA-256 | Measured Metrics |
| --- | --- | --- | --- | --- |
| Fixture end-to-end pipeline (`tests/test_run_beltcrack_pipeline.py`, `--backend smoke`) | Passed | `1 / 1 / 1` (`seq_01`, `seq_02`, `seq_03`) | Generated per-run (64-char hex) | Synthetic fixture only (`precision=1.0`, `recall=1.0`, `map50=1.0`) |
| Real `BeltCrack14ks` dataset | **Pending** | — | — | **Pending** manual ScienceDB browser download and extraction (`cv205`). Real metrics will be recorded here only after running against the authorized files. |
