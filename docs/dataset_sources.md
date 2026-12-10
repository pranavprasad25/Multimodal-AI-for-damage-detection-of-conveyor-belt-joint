# Dataset Sources & Sharing Terms Inventory (T02)

This inventory records the version, license/sharing status, local retrieval path, units/labels, published checksums, and download status or blockers for every dataset referenced in [README.md](../README.md).

> [!IMPORTANT]
> **Keep raw data outside Git.** Store all raw CSVs, images, annotations, and archives in `../SIH26008-datasets/` (or `$CONVEYOR_DATA_DIR`), and keep files from different machines and experiments in separate subdirectories.

## Summary Matrix

| Dataset | Branch / Use | Version | License / Terms | Share in Git? | Published Checksum | Download Status |
| --- | --- | --- | --- | --- | --- | --- |
| **BeltCrack** (`BeltCrack14ks` / `BeltCrack9kd`) | Vision (`vision/beltcrack/`) | ScienceDB `V1` (`1.0.0`) | **CC BY-SA 4.0** (dataset) · **Apache-2.0** (GitHub code) | No (external CC BY-SA 4.0 data & large size) | Not published in ScienceDB JSON-LD or README | Requires browser download from ScienceDB + unzip password `cv205` |
| **Coal-mine conveyor sensor CSV** | Sensor (`sensor/coal-mine-conveyor/`) | Figshare `v1` (`19804159.v1`) | CC BY 4.0 in the versioned DOI metadata | No (project keeps raw datasets outside Git) | MD5 `73e76d398eed7383bc34a7ca2f32b17b` | Available via direct download (`4,848` bytes) and verified locally |
| **CBCD** (optional OpenCV check) | Vision (`vision/cbcd-sample/`) | OSF `vm3wt` | OSF node license field empty; paper is CC BY 4.0 | No (project keeps raw datasets outside Git) | Per-file MD5 and SHA-256 in the OSF files API | Publicly accessible via OSF; optional |

---

## 1. BeltCrack (Primary Vision Dataset)

- **Purpose:** Sequential conveyor-belt crack detection (`T06`, `T18`–`T22`).
- **Original sources:**
  - ScienceDB dataset record: https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2
  - ScienceDB DOI: `https://doi.org/10.57760/sciencedb.31181`
  - Authors' GitHub repo & extraction instructions: https://github.com/UESTC-nnLab/BeltCrack
  - Paper: *Pattern Recognition* (2026), DOI `10.1016/j.patcog.2026.113598` / arXiv `2506.17892`
- **Version & Subsets:** ScienceDB `V1` (`1.0.0`).
  - `BeltCrack14ks`: **14,087** images across **29** sequences (strong saliency, dense crack scenes).
  - `BeltCrack9kd`: **9,645** images across **42** sequences (weak saliency, sparse crack scenes).
- **License & Sharing Terms:**
  - The ScienceDB dataset metadata specifies **CC BY-SA 4.0** (`https://creativecommons.org/licenses/by-sa/4.0/`), which requires attribution and ShareAlike for redistributed dataset derivatives.
  - The authors' baseline code repository (`UESTC-nnLab/BeltCrack`) is licensed under **Apache-2.0**.
  - **What can be shared in this repo:** Source documentation, conversion scripts, and sequence-split manifests only. Raw images, archives, and original annotations must stay outside Git.
- **Local Retrieval Path & Format:**
  - Stage one complete subset under `../SIH26008-datasets/vision/beltcrack/` (preserving its image and annotation folders).
  - Annotations: COCO-compatible hierarchical format with a single crack category (`crack`).
  - Archive extraction password (documented in `UESTC-nnLab/BeltCrack`): `cv205`.
- **Checksum & Download Blockers:**
  - **Checksum:** No MD5/SHA256 checksum is published in the ScienceDB JSON-LD metadata or `UESTC-nnLab/BeltCrack` README; verify archive extraction integrity locally when staging.
  - **Blocker / Status:** ScienceDB does not expose a static direct-download URL in its metadata (`distribution: null`), so teammates must download the multi-part archives manually from the ScienceDB web page and extract them with password `cv205`.

---

## 2. Coal-Mine Conveyor Sensor CSV (Primary Sensor Baseline)

See the [read-only source audit](sensor_source_audit.md) for the original headers, measured ranges, label counts, duplicate checks, and reproduction command.

- **Purpose:** Exploratory tabular operating-state classification (`T03`, `T08`–`T14`).
- **Original sources:**
  - Figshare record: https://figshare.com/articles/figure/dataset_csv/19804159
  - Figshare DOI: `https://doi.org/10.6084/m9.figshare.19804159.v1`
  - Direct file URL: https://ndownloader.figshare.com/files/35203396
- **Version:** Figshare `v1` (`19804159.v1`), single file `dataset.csv` (`4,848` bytes, `150` rows, `6` columns).
- **License & Sharing Terms:**
  - The Figshare API license fields are empty. The versioned DOI registration for Kejun Shen's CSV specifies Creative Commons Attribution 4.0 International. [DataCite rights metadata](https://api.datacite.org/dois/10.6084/m9.figshare.19804159.v1)
  - **What can be shared in this repo:** Preprocessing scripts, split manifests (row IDs + checksums), and documentation. Do **not** commit `dataset.csv`.
- **Local Retrieval Path, Units & Labels:**
  - Place at `../SIH26008-datasets/sensor/coal-mine-conveyor/dataset.csv` (or set `CONVEYOR_DATA_DIR` / `CONVEYOR_CSV_PATH`).
  - **Units:** `皮带速度m/s` (`m/s`), `电机温度℃` (`°C`), `电机电流A` (`A`), `滚筒温度℃` (`°C`, excluded in v1), `皮带张力MP` (`MPa`, excluded in v1).
  - **Target labels (`皮带运行状态`, 30 rows each):** `正常` (`normal`), `打滑` (`slip`), `跑偏` (`misalignment`), `高温` (`high_temperature`), `断带` (`belt_break`).
  - **Known gaps:** No vibration/accelerometer channels, no timestamps, no machine IDs, and no run IDs.
- **Checksum & Download Status:**
  - **Published MD5:** `73e76d398eed7383bc34a7ca2f32b17b`.
  - **Verification commands:** `python scripts/check_setup.py --check-data` or `python scripts/prepare_sensor_data.py --verify-checksum`.
  - **Status:** Publicly downloadable and verified locally.

---

## 3. CBCD — Conveyor Belt Crack Dataset (Optional Vision Check)

- **Purpose:** Optional sample images for verifying OpenCV loading and YOLO-box parsing (`T17` / loader smoke checks).
- **Original sources:**
  - OSF repository: https://osf.io/vm3wt/?view_only=95c5e9423b5a413dbff6931a92ce2195
  - Paper (*PLoS ONE*, 2023): https://doi.org/10.1371/journal.pone.0284788
- **Version:** Public OSF storage (`vm3wt`).
- **License & Sharing Terms:**
  - The OSF node metadata declares **no license** (`node_license: None`), while the associated *PLoS ONE* article is published under **CC BY 4.0**.
  - **What can be shared in this repo:** Links and documentation only; keep downloaded `.jpg` and `.txt` files outside Git.
- **Local Retrieval Path & Format:**
  - Place under `../SIH26008-datasets/vision/cbcd-sample/`.
  - Format: `.jpg` images with paired YOLO-format `.txt` bounding-box label files.
  - Keep strictly separate from `vision/beltcrack/` because CBCD and BeltCrack come from different experiments and label schemas.
- **Checksum & Download Status:**
  - Compare the local file hash with the matching file's `attributes.extra.hashes.sha256` or `md5`. [OSF files API](https://api.osf.io/v2/nodes/vm3wt/files/osfstorage/)
  - **Status:** Publicly accessible on OSF; optional for setup verification.

---

## Dataset Separation Rules

1. **Separate machines and experiments:** Never mix `sensor/coal-mine-conveyor/`, `sensor/belt-drive-vibration/`, `sensor/vbl-va001/`, `vision/beltcrack/`, and `vision/cbcd-sample/` samples in the same folder or assume paired timestamps/joint IDs across them. For vibration benchmark qualification, see [vibration_dataset_qualification.md](vibration_dataset_qualification.md).
2. **No raw data in Git:** Keep all raw files in `SIH26008-datasets/` outside the repository. Only commit scripts, tests, split manifests, and source documentation.
