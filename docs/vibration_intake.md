# Run-Grouped Vibration Intake & Validation (T15 Follow-up)

This document defines the vibration intake manifest and records validation of both the fixture and a real Belt-Drive subset.

## Authorized Belt-Drive Download Check

- **Source:** Mendeley Data [`jf8v2ndydr` v1](https://data.mendeley.com/datasets/jf8v2ndydr/1) (`10.17632/jf8v2ndydr.1`), **CC BY 4.0** (`Creative Commons Attribution 4.0 International`).
- **Checksum source:** Per-file `sha256_hash` exposed by `https://data.mendeley.com/public-api/datasets/jf8v2ndydr`.
- **Verified retrieval:** The individual-file URL returned HTTP 403. The publisher’s [Download All archive](https://data.mendeley.com/public-api/zip/jf8v2ndydr/download/1) supported byte-range reads. A complete transfer timed out. The selected ZIP entries were fetched and checked against their publisher SHA-256 hashes.
- **Verified coverage:** 27 recordings, each with 10,000 finite rows, a sequential sample index, and two acceleration columns. The supplied plot labels acceleration in `g`. The article and workbook did not establish the acquisition rate. See the [measured results](vibration_anomaly_benchmark.md).

At 110 N, select `1.txt`–`3.txt`, `25.txt`–`27.txt`, and `49.txt`–`51.txt` in each folder below. Those triplets represent 400, 1,200, and 2,000 RPM respectively, per the [data article](https://doi.org/10.1016/j.dib.2023.109175) and publisher workbook.

| Folder | Manifest label |
| --- | --- |
| `Data 110-H-0` | `healthy` |
| `Data 110-F-0` | `faulty_belt` |
| `Data 110-H-U` | `unbalanced` |

Preserve filenames and use the folder condition and file number in the run ID (for example, `110-H-0-01`). Use `gunt-pt500.14` for the rig, `g` for the unit, and `400_rpm_110_N`, `1200_rpm_110_N`, or `2000_rpm_110_N` for the operating setting. Add the published SHA-256 for each file. Order rows by healthy, faulty belt, and unbalanced, with ascending file numbers within each group to reproduce the recorded split.

## Intake Manifest Contract

Every vibration intake `manifest.csv` must include one row per unique `run_id`:

| Column | Required | Description |
| --- | --- | --- |
| `file_path` | Yes | Path to the raw recording (relative to `manifest.csv` or absolute) |
| `run_id` | Yes | Unique non-empty run identifier |
| `machine_id` | Optional | Machine/rig identifier when supplied by the source |
| `label` | Yes | Health label (e.g., `healthy`, `unbalanced`, `faulty_belt`) |
| `sampling_hz` | Column required | Positive finite sampling frequency in Hz. For sample-index testing with no confirmed rate, leave it blank and validate with `--allow-unknown-sampling-hz`. |
| `unit` | Yes | Physical unit (e.g., `m/s^2`, `g`) |
| `operating_setting` | Yes | Operating condition (e.g., `1200_rpm_110_N`) |
| `sha256` | Optional | Expected SHA-256 hex digest of `file_path` |

## Fixture Validation Command

Validate the bundled synthetic fixture (`tests/fixtures/vibration_intake/manifest.csv`):

```powershell
python scripts/validate_vibration_intake.py --manifest tests/fixtures/vibration_intake/manifest.csv --min-samples 32
```

Expected output:

```text
Validated 4 runs (healthy=2, non_healthy=2, units=['m/s^2'], sampling_hz=[12800.0])
```

## Malformed-Manifest Failures Checked

`scripts/validate_vibration_intake.py` exits with status `1` and reports all failures when:
- The manifest file is missing or contains `0` rows.
- Any required column (`run_id`, `label`, `sampling_hz`, `unit`, `operating_setting`, `file_path`) is missing.
- Any required field is blank or `run_id` is duplicated.
- `sampling_hz` is non-numeric, non-finite, or `<= 0`.
- A referenced recording file is missing, unreadable, or has fewer valid numeric samples than `--min-samples`.
- A provided `sha256` digest does not match the recording file.
- Fewer than 2 `healthy` runs exist (preventing a run-grouped train/held-out healthy split).

## Tests

```powershell
python -m pytest tests/test_vibration_intake.py -v
```
