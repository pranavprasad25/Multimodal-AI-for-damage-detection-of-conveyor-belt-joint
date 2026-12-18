# BeltCrack Staging & Inspection Plan (T06)

This document records the T06 subset selection, storage plan, expected layout, category schema, retrieval blocker, and local inspection command for the **BeltCrack** vision dataset.

> [!IMPORTANT]
> **Keep all raw images, annotations, and archives outside Git.** Follow the shared dataset root (`../SIH26008-datasets/` or `$CONVEYOR_DATA_DIR`) documented in [README.md](../README.md#dataset-setup) and [docs/dataset_sources.md](dataset_sources.md).

## 1. Chosen Subset & Source Terms

Per [docs/dataset_sources.md](dataset_sources.md) (T02):

- **Chosen primary subset:** **`BeltCrack14ks`**
  - **Size:** 14,087 images across 29 sequences (strong saliency, dense crack scenes).
  - **Why chosen:** Matches the authors' primary evaluation paths (`BeltCrack14ks/annotations/test/coco.json` in `UESTC-nnLab/BeltCrack`'s `vid_map_coco.py`) and provides dense crack examples for T18–T21.
  - **Secondary subset (deferred):** `BeltCrack9kd` (9,645 images across 42 sequences, weak saliency / sparse crack scenes).
- **Source:** ScienceDB `V1` (`1.0.0`), DOI [`10.57760/sciencedb.31181`](https://doi.org/10.57760/sciencedb.31181), [ScienceDB dataset page](https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2).
- **License & terms:** **CC BY-SA 4.0** for the dataset; **Apache-2.0** for `UESTC-nnLab/BeltCrack` baseline code. Attribution and ShareAlike apply to dataset derivatives.
- **Extraction password:** `cv205` (per `UESTC-nnLab/BeltCrack` README).
- **Published checksums.** Compare all eight full volumes with the MD5 values on the ScienceDB download page before extraction. A partial transfer cannot verify a volume.

## 2. Storage Plan & Shared Path Convention

Stage archives and extracted files strictly outside the repository clone:

```text
../SIH26008-datasets/                  # or $CONVEYOR_DATA_DIR
└── vision/
    └── beltcrack/
        ├── _archives/                 # Temporary downloaded multi-part archives (remove after verified extraction)
        └── BeltCrack14ks/             # Extracted primary subset
            ├── annotations/
            │   └── test/
            │       └── coco.json      # COCO-format annotations (plus train/val splits if provided)
            └── <sequence_dirs>/       # Sequential conveyor-belt .jpg frames
```

- **Archive parts and space.** The team's source inventory lists eight RAR volumes for `BeltCrack14ks` (about 15 GiB combined). Select all eight volumes for this subset in ScienceDB and retain their original names together in `_archives/`. The 21-file figure on the DOI record includes both subsets. Budget roughly 30 GiB to start, then check the unpacked size reported by the archive tool before extraction. Test all volumes together using the first volume and the authors' password. [ScienceDB record](https://doi.org/10.57760/sciencedb.31181)

### Verify the publisher volumes

Use the original filenames from the [ScienceDB V1 file list](https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2).
The verifier checks each volume's exact size and compares its MD5 with the
published transfer checksum. It also reports a local SHA-256. Incomplete
chunks cannot satisfy this check. The command returns a nonzero exit code
when any volume is missing, truncated or corrupt.

~~~powershell
python -m scripts.verify_beltcrack_archives "$env:CONVEYOR_DATA_DIR/vision/beltcrack/_archives"
~~~

After all eight pass, test the archive set with the publisher's extraction
instructions and inspect one complete annotated sequence before full staging.
The [partial sample run](beltcrack_run_record.md) records what was actually
available. Do not label sample fragments as complete sequences.

## 3. Expected Category Names & Annotation Schema

Verified against `UESTC-nnLab/BeltCrack` (`model_data/crack.txt` and `vid_map_coco.py`):

- **Category name:** Single defect class `crack`.
- **Annotation format:** COCO JSON (`images`, `annotations` with `[x, y, width, height]` pixel bounding boxes, and `categories`).

## 4. Retrieval Status, Blocker & Minimum Authorized Sample

- **Retrieval status.** The [17 December run](beltcrack_run_record.md) covers 112 real frames from partial sequences. A verified complete sequence and full-volume checks remain pending.
- **Retrieval blocker.** The DOI metadata supplies a landing page and no file URLs. On 13 December 2026 the browser opened the ScienceDB page but showed a blank body where the file controls were expected. The team still needs the matching archive volumes or an authorized sequence with its annotations.
- **Minimum authorized sample needed to proceed:**
  1. **Full staging:** A teammate downloads the `BeltCrack14ks` multi-part archives via browser from the [ScienceDB record](https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2) and extracts them with password `cv205` into `$CONVEYOR_DATA_DIR/vision/beltcrack/BeltCrack14ks/`.
  2. **Minimum sample fallback:** At least **one complete sequence folder** of `.jpg` frames together with its matching **COCO annotation JSON** (`coco.json`) placed under `$CONVEYOR_DATA_DIR/vision/beltcrack/BeltCrack14ks/` so local annotation overlay inspection and T18 COCO-to-YOLO conversion can be verified on real images.

## 5. Local Inspection Command

Once `BeltCrack14ks` (or the minimum single-sequence sample) is staged locally, run:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_beltcrack.py --subset BeltCrack14ks --sample-count 5
```

This validates the COCO JSON structure and bounding-box bounds, prints category names and counts, and writes annotated preview images to `outputs/beltcrack_inspection/` (ignored by Git).
