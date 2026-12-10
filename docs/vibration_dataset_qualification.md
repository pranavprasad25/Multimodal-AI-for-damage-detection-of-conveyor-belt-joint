# Vibration Dataset Qualification (T05)

This document qualifies candidate vibration benchmarks for **T05** and **T15**, checking conveyor and belt-drive sources first and keeping supplementary bearing/machinery datasets strictly separate. All raw files remain external to Git under `../SIH26008-datasets/sensor/`.

## Qualification Summary

| Dataset | Domain / Experiment | Version & Rights | Download / Retrieval Outcome | Run / Machine IDs | Supports Healthy-Only + Independent Held-Out Runs? |
| --- | --- | --- | --- | --- | --- |
| **GAMHE 5.0 Conveyor Belt** (`10.5281/zenodo.23320044`) | Lab-scale belt conveyor (motor + gearbox + pulley) | Zenodo `v1` · **CC BY 4.0** | **Blocked:** `access_right: embargoed` until `2027-04-07` (`files_count: 0`) | 154 acquisition executions (protocols A–H) | **No (inaccessible until 2027-04-07)**; also pre-aggregated 1 s features, no raw waveforms |
| **Mendeley Belt-Drive Vibration** (`10.17632/jf8v2ndydr.1`) | Belt-drive pulley system (driver/driven accelerometers) | Version `1` · **CC BY 4.0** | **Metadata OK, automated download blocked:** `HTTP 403` Cloudflare challenge on `file_downloaded` | 459 runs (17 speeds × 3 pretensions × 3 states × 3 reps) | **Structurally yes** (independent runs per condition), **pending manual browser download** |
| **VBL-VA001** (`10.5281/zenodo.7006575` / `bagustris/VBL-VA001`) | Supplementary pump/bearing rig (NTN 6201) | `v1.0` · **CC BY 4.0** (data) / **MIT** (repo) | **Downloaded & inspected** `feature_VBL-VA001.csv` and `label_VBL-VA001.csv` | **None** in extracted CSV (`4000 × 27` rows, no `run_id`) | **No** (no `run_id`/`machine_id` in inspected CSV; bearing/pump rig, not belt-drive) |
| **NASA IMS Bearings** (`data.nasa.gov/dataset/ims-bearings`) | Supplementary bearing run-to-failure | Legacy archive · Public NASA data | **Header verified:** `302` redirect to S3 `IMS.zip` (>600 MB) | 3 independent tests (`1st_test`, `2nd_test`, `3rd_test`) | Bearing-only experiment; kept separate from belt-drive/conveyor data |

---

## 1. Conveyor & Belt-Drive Benchmarks (Primary)

### 1.1 Multisensor Conveyor Belt Dataset — GAMHE 5.0 Pilot Line

- **Source & Version:** Zenodo record [`23320044`](https://zenodo.org/records/23320044) (parent DOI `10.5281/zenodo.23320043`, CAR CSIC-UPM, v1).
- **Acquisition & Rights:** **CC BY 4.0**. Maxon 148867 DC motor driving a planetary gearbox and pulley belt conveyor across experiments A–H (nominal references, graded belt tension, pulley tension, roller alignment, and gearbox adjustment, with/without 10 kg load).
- **Channels, Units, & Sampling:** 90,112 one-second feature observations (284 features per row: 120 vibration from 3-axis acceleration at **12.8 kHz**, 114 electrical from current/voltage/power at **400 Hz** in mA/mW, 48 acoustic at **48 kHz**, 2 temperature/humidity at **1 Hz**). Raw waveforms are not included.
- **Run IDs & Labels:** 154 acquisition executions with sub-stage ID, speed setpoint (10–100), configuration, and adjustment levels (protocol conditions rather than physical belt damage).
- **Concrete Retrieval Outcome:** Queried `https://zenodo.org/api/records/23320044`; metadata returned `access_right: embargoed`, `embargo_date: 2027-04-07`, `files_count: 0`. No files can be downloaded today.

### 1.2 Experimental Vibration Data for a Belt Drive System (Mendeley Data)

- **Source & Version:** Mendeley Data [`jf8v2ndydr` v1](https://data.mendeley.com/datasets/jf8v2ndydr/1), DOI `10.17632/jf8v2ndydr.1` (*Data in Brief*, Vol. 48, 2023, `10.1016/j.dib.2023.109175`).
- **Acquisition & Rights:** **CC BY 4.0**. Accelerometers mounted on driver and driven pulleys of a belt-drive rig across 17 speeds (400–2000 RPM, step 100), 3 belt pretensions (70, 110, 150 N), and 3 operating states (`normal`/healthy belt, `unbalanced` weight, `faulty` belt), with 3 repetitions each (**459** `.txt` runs).
- **Published Checksums:** Per-file SHA-256 hashes are exposed via `https://data.mendeley.com/public-api/datasets/jf8v2ndydr` (e.g., `1.txt` in sample folder: `446,055` bytes, SHA-256 `ca37cc3b58a78490197b8f6b820ec935bed523f91c1e4db9d3fae6408929ce41`).
- **Concrete Retrieval Outcome & Obstacle:** The Mendeley Data JSON API is reachable, but automated download of `https://data.mendeley.com/public-files/datasets/jf8v2ndydr/files/<file-id>/file_downloaded` returns **`HTTP 403`** with a Cloudflare browser challenge (`challenges.cloudflare.com`). Automated scripts cannot fetch the `.txt` runs without manual browser download.
- **Suitability:** Structurally supports healthy-only training and independent held-out runs (grouped by run/repetition) once staged manually via browser.

---

## 2. Supplementary Machinery Datasets (Kept Separate)

> [!NOTE]
> Bearing and pump-rig vibration datasets represent different machines and fault physics. Keep them strictly separate from belt-drive and mine-conveyor experiments.

### 2.1 VBL-VA001: Lab-Scale Vibration Analysis Dataset (Inspected)

- **Source & Version:** Zenodo [`7006575`](https://zenodo.org/records/7006575) (`v1.0`, **CC BY 4.0**) and companion repository [`bagustris/VBL-VA001`](https://github.com/bagustris/VBL-VA001) (**MIT**).
- **Acquisition, Channels & Sampling:** 3-axis accelerometer sampled at **20 kHz** (5-second segments) on a lab-scale pump/bearing rig (NTN Bearing 6201) across 4 classes: `normal` (0), `misalignment` (1), `unbalance` (2), and `bearing` (3) (1,000 samples per class).
- **Concrete Retrieval Outcome (Verified Local Files):** Downloaded the companion CSVs directly from GitHub to `../SIH26008-datasets/sensor/vbl-va001/`:
  - `feature_VBL-VA001.csv`: `2,118,805` bytes, MD5 `15206b0e0e742e020ce7ee668c6aaf3e` (`4,000` rows × `27` extracted features, no header row).
  - `label_VBL-VA001.csv`: `8,000` bytes, MD5 `592c75995828c277dde784d9886320df` (`4,000` rows × `1` integer label, `1,000` per class).
  - Full raw archive on Zenodo: `VBL-VA001.zip` (`3,795,269,043` bytes, MD5 `dab0c94b205c88551b9ac54a2754d432`).
- **Suitability:** The inspected feature CSV has **no `run_id` or `machine_id`** and no raw waveforms, so it cannot verify run-level independence for T15.

### 2.2 NASA IMS Bearing Dataset

- **Source & Archive:** `https://data.nasa.gov/dataset/ims-bearings` (`https://data.nasa.gov/docs/legacy/IMS.zip`, `302` redirect to NASA S3, >600 MB).
- **Channels & Sampling:** Accelerometers sampled at **20 kHz** across 3 run-to-failure bearing tests (`1st_test`, `2nd_test`, `3rd_test`).
- **Suitability:** Supports run-level bearing anomaly experiments only; kept separate from belt-drive and conveyor-joint modeling.

---

## 3. Local Retrieval Procedure (External to Git)

1. Create separate external directories under `../SIH26008-datasets/sensor/`:
   - `../SIH26008-datasets/sensor/belt-drive-vibration/` (for Mendeley `jf8v2ndydr.1` `.txt` runs downloaded via browser, preserving condition/speed/pretension folders and verifying SHA-256 hashes against the Mendeley API).
   - `../SIH26008-datasets/sensor/vbl-va001/` (supplementary pump/bearing CSVs only).
   - `../SIH26008-datasets/sensor/coal-mine-conveyor/` (existing Figshare `dataset.csv`, which has no vibration channels or run IDs).
2. Never mix files across these directories or commit raw vibration files to Git.
