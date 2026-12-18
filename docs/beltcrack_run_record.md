# BeltCrack End-to-End Run Record (Issue #91)

This document records the T20/T21/T22 validation check for **BeltCrack14ks** using the code on `main` ([#87](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/87), [#88](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/88), and [#93](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/93)), orchestrated by [scripts/run_beltcrack_pipeline.py](../scripts/run_beltcrack_pipeline.py).

## 18 December 2026 · Development comparison

**Neither checkpoint is ready for use.** A longer run reduced the number
of false positives but missed more labeled cracks at the fixed operating
point. These measurements use the validation set used for model selection.
They cannot estimate performance on a new conveyor or an unseen sequence.
The previously examined data42 test frames were excluded from this comparison.

Both runs started from the same YOLOv8n weights and used the 26 training
frames and 66 validation frames identified below. Each validation run used
the repository's prediction path at confidence 0.25 and IoU 0.50. The 78
labeled boxes are on the same 66 frames of data33. Training resolution and
epoch count changed together, so neither effect is isolated.

| Run | True positives | False positives | Misses | Precision | Recall | F1 | AP@0.50 at the confidence cutoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 epochs, 320 px | 22 | 276 | 56 | 0.0738 | 0.2821 | 0.1170 | 0.1187 |
| 20 epochs, 512 px | 13 | 4 | 65 | 0.7647 | 0.1667 | 0.2737 | 0.1667 |

Use the sample preparation instructions below first. The new checkpoint's
SHA-256 was `b578147aa835b12956664c46f5b5b91aea4c3ce20f69dd2d41ebba39dc26fc5e`.
Both validation lists had SHA-256
`f4c6651e6a31d905aa41f169589bba917e915dd471f7a3a43f731dd5acb8b1db`
on Windows. A fresh training run may produce different weights.

~~~powershell
$d = 'D:/SIH26008-datasets/vision/beltcrack'
$env:OMP_NUM_THREADS = '4'
python -m scripts.train_crack_detector train --yolo-dir "$d/run112/yolo" --checkpoint "$d/dec18-dev/best.pt" --weights "$d/yolov8n.pt" --imgsz 512 --epochs 20 --batch 4 --seed 42
foreach ($name in 'run112','dec18-dev') {
    python -m scripts.evaluate_crack_detector --split val --checkpoint "$d/$name/best.pt" --yolo-dir "$d/run112/yolo" --conf 0.25 --iou 0.5 --report "$d/dec18-dev/$name-cli.json"
}
~~~

The [archive checker](beltcrack_staging.md#verify-the-publisher-volumes)
matched all eight expected sizes and MD5 entries to the V1 file catalogue.
No complete local volume passed verification. Another publisher request
failed with `curl: (28) Connection timed out after 20011 milliseconds`.
The partial sample is the only available source here. Reserve fresh,
complete sequences for a new locked test. Never select thresholds on that test.

## 17 December 2026 · Partial real-data run

**The checkpoint missed every labeled test box. Keep it out of the operator workflow.**
This is a reproducibility check on fragments of four sequences. Complete-sequence
evaluation and verification of the eight full volumes continue in [#138](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/138).

### Source and selection

Huang, Ji, Ma and Ye, [BeltCrack](https://doi.org/10.1016/j.patcog.2026.113598),
[ScienceDB V1](https://doi.org/10.57760/sciencedb.31181), BeltCrack14ks, CC BY-SA 4.0.
The [authors](https://github.com/UESTC-nnLab/BeltCrack) link the archive and extraction instructions.
The publisher's exported download list identified all eight volumes. Partial HTTP
206 transfers from volumes 6 and 8 yielded 112 intact LabelMe JSON members.
The range offsets and lengths matched the returned Content-Range headers.
The selected RAR headers matched CRC-checked archive index entries and UnRAR
extracted the selected members without errors. Subsequent requests to
`download.scidb.cn` failed with `curl: (28) Connection timed out after 20005 milliseconds`
before any HTTP response. No full-volume MD5 verification or complete sequence
was possible. No full dataset was staged.

The [selection](beltcrack_sample_frames.json) lists every frame by author split
and sequence. Selection followed availability of intact members, before model
evaluation. Each annotation contains an embedded 3840 × 2160 JPEG. We kept those
bytes, verified dimensions, and converted crack polygons to tight, image-clipped
COCO boxes. These COCO files are derived locally. The original author COCO
export was unavailable. All 112 JPEG hashes were unique and all 148 boxes
converted to YOLO without skips. No sequence ID crossed splits.

| Author split | Sequences sampled | Frames | Boxes |
| --- | --- | ---: | ---: |
| Train | data7, data8 | 26 | 32 |
| Validation | data33 | 66 | 78 |
| Test | data42 | 20 | 38 |

### Reproduce the sample

Use Python 3.11.18, Ultralytics 8.4.236 and PyTorch 2.15.0+cpu as in this Windows
run. Start with the extracted `BeltCrack14ks/json` directory, a fresh external
output directory and the [YOLOv8n initialization weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt).
The pipeline was run against revision `ba5a1e4` with the staging adapter in this change.

~~~powershell
$root = 'D:/SIH26008-datasets'
$d = "$root/vision/beltcrack"
$env:OMP_NUM_THREADS = '4'
python -m scripts.stage_beltcrack_sample "$d/BeltCrack14ks/json" docs/beltcrack_sample_frames.json "$d/sample112"
python -m scripts.run_beltcrack_pipeline --data-dir $root --subset sample112 --yolo-dir "$d/run112/yolo" --checkpoint "$d/run112/best.pt" --report "$d/run112/test.json" --record "$d/run112/record.json" --overlay "$d/run112/photo.png" --review-dir "$d/run112/review" --weights "$d/yolov8n.pt" --imgsz 320 --epochs 5 --batch 4 --seed 42 --conf 0.25 --iou 0.5
python -m scripts.predict_crack --image "$d/sample112/data42/6.jpg" --checkpoint "$d/run112/best.pt" --conf 0.25 --overlay "$d/run112/checked.png" --json
~~~

### Results and integrity

At confidence 0.25 and IoU 0.50 there were **0 true positives, 41 false
positives and 38 misses**. Precision, recall, F1 and single-class AP@0.50 were
all 0.0000. AP here uses predictions retained at the specified confidence.
The independent photo command verified the trained checkpoint via
`--expected-sha256` and returned two incorrect boxes on `data42/6.jpg`
(confidence 0.568 and 0.320). Its overlay was byte-identical to the pipeline's.
Neither training nor thresholds were adjusted against this test result.

| Artifact | SHA-256 |
| --- | --- |
| Sorted source JSON hash manifest | `34b99e0098d3f920b1f89517f4f919ee5dcb27a2653b3b8e6cba637560b8e74e` |
| Initial YOLOv8n weights | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| Test image list (Windows CRLF) | `7c6c50fca5d1e43c06d1c52a6e435a85a9ed6d1b97d48d2edf09aaff76589923` |
| Trained best.pt | `4f5536721cfb458f34329322ee9290833bab2447d3d2a68f4c3953cb98edf169` |

Keep all images, annotations, checkpoints and generated overlays outside Git.
For the next evaluation verify the full volume checksums or an authorized
complete sequence, inspect the matching COCO annotations, and freeze a fresh
independent test set before any further tuning. This sample cannot establish
dataset-wide accuracy, bench performance or rupture prediction.

## Earlier access check and synthetic baseline

- **Target dataset:** `BeltCrack14ks` (ScienceDB `V1` / DOI [`10.57760/sciencedb.31181`](https://doi.org/10.57760/sciencedb.31181), CC BY-SA 4.0, 8 RAR volumes, unzip password `cv205`).
- **Local staging check:** `../SIH26008-datasets/vision/beltcrack/BeltCrack14ks` does not exist locally and `$env:USERPROFILE\Downloads` has no `*BeltCrack*` archives.
- **Observed ScienceDB blocker errors:**
  - `https://www.scidb.cn/api/sdb-service/dataset/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98` → `The remote server returned an error: (404) Not Found.`
  - `https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98` → JSON-LD contains `"distribution": null` with no static archive URLs (downloads are gated behind the client-side browser SPA).
  - Running `.\.venv\Scripts\python.exe -m scripts.run_beltcrack_pipeline` exits with status `1`:
    `Error: Staged BeltCrack directory not found at ...\SIH26008-datasets\vision\beltcrack\BeltCrack14ks. Blocked on manual ScienceDB browser download (doi:10.57760/sciencedb.31181, 8 RAR volumes, password 'cv205'). See docs/beltcrack_staging.md.`

### Full dataset commands

Once `BeltCrack14ks` (or an authorized multi-sequence subset) is staged under `../SIH26008-datasets/vision/beltcrack/BeltCrack14ks/`:

```powershell
# Full pipeline (inspect -> convert -> split -> train -> evaluate -> #93 photo check)
.\.venv\Scripts\python.exe -m scripts.run_beltcrack_pipeline --backend ultralytics --imgsz 640 --seed 42 --epochs 50 --batch 16 --conf 0.25 --iou 0.50

# Standalone #93 photo-to-crack prediction command on a held-out image
.\.venv\Scripts\python.exe -m scripts.predict_crack --image ..\SIH26008-datasets\vision\beltcrack\BeltCrack14ks\<test_seq>\<frame>.jpg --checkpoint checkpoints/beltcrack-yolo-v1.pt --overlay outputs/beltcrack_photo_overlay.png --json
```

### Earlier results

| Run | Status | Split (`train`/`val`/`test`) | Checkpoint SHA-256 | Evaluation (`P` / `R` / `mAP@0.50`) | Photo Check (`#93`) |
| --- | --- | --- | --- | --- | --- |
| Fixture end-to-end pipeline (`tests/test_run_beltcrack_pipeline.py`, `--backend smoke`) | Passed | `1 / 1 / 1` (`seq_01`, `seq_02`, `seq_03`) | Generated per-run (64-char hex) | `1.0000 / 1.0000 / 1.0000` (synthetic fixture) | `detection_count=1`, `class_name="crack"`, `overlay_produced=True` |
| Real `BeltCrack14ks` dataset | **Pending** | — | — | **Pending** manual ScienceDB browser download & extraction (`cv205`) | **Pending** real checkpoint |
