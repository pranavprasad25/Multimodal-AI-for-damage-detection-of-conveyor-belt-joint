# BeltCrack COCO-to-YOLO Conversion Guide (T18)

`scripts/convert_beltcrack_coco_to_yolo.py` converts **BeltCrack** COCO JSON annotations into normalized YOLO `.txt` label files while preserving sequence subdirectories and leaving original images and annotations untouched.

> [!IMPORTANT]
> **Keep all raw images and generated YOLO labels outside Git.** Generated labels write to `data/processed/beltcrack_yolo/` and overlay previews write to `outputs/beltcrack_yolo_preview/`, both of which are ignored by [.gitignore](../.gitignore).

## Conversion Rules

1. **Category mapping:** Only the source `crack` category (from `UESTC-nnLab/BeltCrack` `model_data/crack.txt`) maps to YOLO class `0`, recorded in `classes.txt`. Unknown or unmapped categories are skipped and counted rather than fabricated.
2. **Coordinate normalization:** Each COCO pixel box `[x, y, width, height]` is validated against positive finite image dimensions (`width`, `height`) and bounds (`x >= 0`, `y >= 0`, `width > 0`, `height > 0`, `x + width <= img_width`, `y + height <= img_height`), then converted to:
   - `x_center = (x + width / 2) / img_width`
   - `y_center = (y + height / 2) / img_height`
   - `norm_width = width / img_width`
   - `norm_height = height / img_height`
3. **Sequence path preservation:** Each image `file_name` (for example `seq_01/frame_0001.jpg`) maps to `labels/seq_01/frame_0001.txt`, preventing filename collisions across sequences.
4. **Attribution & source preservation:** Original COCO files and raw images under `$CONVEYOR_DATA_DIR/vision/beltcrack/` are read-only inputs. Dataset attribution and license terms remain CC BY-SA 4.0 per [docs/dataset_sources.md](dataset_sources.md).

## Usage

Once a `BeltCrack14ks` subset (or authorized single-sequence sample per [docs/beltcrack_staging.md](beltcrack_staging.md)) is staged locally, run:

```powershell
.\.venv\Scripts\python.exe scripts/convert_beltcrack_coco_to_yolo.py --subset BeltCrack14ks --sample-count 5
```

This writes:
- `data/processed/beltcrack_yolo/classes.txt`
- `data/processed/beltcrack_yolo/labels/<sequence>/<frame>.txt`
- `outputs/beltcrack_yolo_preview/<sequence>/<frame>.jpg` (green = de-normalized YOLO box, orange = original COCO pixel box)

## Verification Status

| Check | Status | Sample Size | Skipped Boxes | Notes |
| --- | --- | --- | --- | --- |
| Labeled COCO fixture tests (`tests/test_convert_beltcrack_coco_to_yolo.py`) | Passed | 2 sequences, 2 frames, 5 fixture annotations | 3 (`unknown_category: 1`, `invalid_box: 2`) | Verifies exact coordinates, dimension fallback, sequence-path preservation, and overlay output. |
| Real `BeltCrack14ks` frames | Pending | — | — | Blocked on manual ScienceDB staging per [docs/beltcrack_staging.md](beltcrack_staging.md); run the command above once staged. |
