# BeltCrack Sequence-Level Vision Splits (T19)

`scripts/prepare_vision_splits.py` builds sequence-exclusive `train`, `val`, and `test` manifests (`train.txt`, `val.txt`, `test.txt`), `split_manifest.json`, and a YOLO `dataset.yaml` configuration from the converted labels produced by [scripts/convert_beltcrack_coco_to_yolo.py](../scripts/convert_beltcrack_coco_to_yolo.py).

> [!IMPORTANT]
> **Keep all raw images, generated labels, and split manifests outside Git.** Outputs write to `data/processed/beltcrack_yolo/` (ignored by [.gitignore](../.gitignore)).

## Leakage & Integrity Checks

Before writing `train.txt`, `val.txt`, `test.txt`, `split_manifest.json`, and `dataset.yaml`, `prepare_vision_splits.py` enforces:

1. **Sequence exclusivity:** Every sequence belongs to at most one split (fails if any sequence crosses `train`, `val`, or `test`).
2. **Sequence-relative paths:** Manifests store `<sequence>/<frame>` paths so repeated frame names (such as `seq_01/frame_0001.jpg` and `seq_02/frame_0001.jpg`) never collide.
3. **No duplicate frames:** Fails on duplicate frame paths within or across splits.
4. **No missing labels:** Verifies that every frame in every split has a matching `.txt` file under `data/processed/beltcrack_yolo/labels/`.
5. **Consistent class IDs:** Verifies all label rows use valid normalized `[0, 1]` coordinates and class IDs matching `classes.txt` (`0: crack`).

## Usage

Once `BeltCrack14ks` (or an authorized sequence) is staged and converted via T18, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_vision_splits --subset BeltCrack14ks
```

This generates under `data/processed/beltcrack_yolo/`:
- `train.txt`, `val.txt`, `test.txt`
- `split_manifest.json`
- `dataset.yaml` and a generated `ultralytics/` directory with matching `images/` and `labels/` trees and the loader’s image lists. Allow space for a copy of the selected frames. The sequence-relative lists still drive evaluation.

## Verification Status

| Check | Status | Counts / Notes |
| --- | --- | --- |
| Fixture & regression suite (`tests/test_prepare_vision_splits.py`) | Passed | Covers reused frame names across sequences (`train: 2, val: 1, test: 1`), cross-split sequence rejection, duplicate frame rejection, missing label detection, inconsistent class ID detection, and single-sequence CLI run (`train: 0, val: 0, test: 2`). |
| Full `BeltCrack14ks` author splits | Pending | Blocked on manual ScienceDB staging per [docs/beltcrack_staging.md](beltcrack_staging.md); run the command above once staged. |
