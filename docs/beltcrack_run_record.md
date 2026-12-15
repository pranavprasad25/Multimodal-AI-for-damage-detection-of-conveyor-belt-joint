# BeltCrack End-to-End Run Record (Issue #91)

This document records the T20/T21/T22 validation check for **BeltCrack14ks** using the code on `main` ([#87](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/87), [#88](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/88), and [#93](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/93)), orchestrated by [scripts/run_beltcrack_pipeline.py](../scripts/run_beltcrack_pipeline.py).

## 1. Data Provenance & ScienceDB Transfer Check

- **Target dataset:** `BeltCrack14ks` (ScienceDB `V1` / DOI [`10.57760/sciencedb.31181`](https://doi.org/10.57760/sciencedb.31181), CC BY-SA 4.0, 8 RAR volumes, unzip password `cv205`).
- **Local staging check:** `../SIH26008-datasets/vision/beltcrack/BeltCrack14ks` does not exist locally and `$env:USERPROFILE\Downloads` has no `*BeltCrack*` archives.
- **Observed ScienceDB blocker errors:**
  - `https://www.scidb.cn/api/sdb-service/dataset/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98` → `The remote server returned an error: (404) Not Found.`
  - `https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98` → JSON-LD contains `"distribution": null` with no static archive URLs (downloads are gated behind the client-side browser SPA).
  - Running `.\.venv\Scripts\python.exe -m scripts.run_beltcrack_pipeline` exits with status `1`:
    `Error: Staged BeltCrack directory not found at ...\SIH26008-datasets\vision\beltcrack\BeltCrack14ks. Blocked on manual ScienceDB browser download (doi:10.57760/sciencedb.31181, 8 RAR volumes, password 'cv205'). See docs/beltcrack_staging.md.`

## 2. Reproducible Commands

Once `BeltCrack14ks` (or an authorized multi-sequence subset) is staged under `../SIH26008-datasets/vision/beltcrack/BeltCrack14ks/`:

```powershell
# Full pipeline (inspect -> convert -> split -> train -> evaluate -> #93 photo check)
.\.venv\Scripts\python.exe -m scripts.run_beltcrack_pipeline --backend ultralytics --imgsz 640 --seed 42 --epochs 50 --batch 16 --conf 0.25 --iou 0.50

# Standalone #93 photo-to-crack prediction command on a held-out image
.\.venv\Scripts\python.exe -m scripts.predict_crack --image ..\SIH26008-datasets\vision\beltcrack\BeltCrack14ks\<test_seq>\<frame>.jpg --checkpoint checkpoints/beltcrack-yolo-v1.pt --overlay outputs/beltcrack_photo_overlay.png --json
```

## 3. Recorded Results

| Run | Status | Split (`train`/`val`/`test`) | Checkpoint SHA-256 | Evaluation (`P` / `R` / `mAP@0.50`) | Photo Check (`#93`) |
| --- | --- | --- | --- | --- | --- |
| Fixture end-to-end pipeline (`tests/test_run_beltcrack_pipeline.py`, `--backend smoke`) | Passed | `1 / 1 / 1` (`seq_01`, `seq_02`, `seq_03`) | Generated per-run (64-char hex) | `1.0000 / 1.0000 / 1.0000` (synthetic fixture) | `detection_count=1`, `class_name="crack"`, `overlay_produced=True` |
| Real `BeltCrack14ks` dataset | **Pending** | — | — | **Pending** manual ScienceDB browser download & extraction (`cv205`) | **Pending** real checkpoint |
