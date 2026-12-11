# Run-Grouped Vibration Intake & Validation (T15 Follow-up)

This document defines the vibration intake manifest contract, documents the latest Belt-Drive download check, and records fixture validation for **#77**.

## Authorized Belt-Drive Download Check

- **Source:** Mendeley Data [`jf8v2ndydr` v1](https://data.mendeley.com/datasets/jf8v2ndydr/1) (`10.17632/jf8v2ndydr.1`), **CC BY 4.0** (`Creative Commons Attribution 4.0 International`).
- **Checksum source:** Per-file `sha256_hash` exposed by `https://data.mendeley.com/public-api/datasets/jf8v2ndydr`.
- **Observed download outcome:** Requesting `https://data.mendeley.com/public-files/datasets/jf8v2ndydr/files/f6138d67-359b-48c0-be38-92f15eae491b/file_downloaded` returned:
  - `HTTP/1.1 403 Forbidden`
  - `Cf-Mitigated: challenge`
  - `Server: cloudflare` (`challenges.cloudflare.com`)
- **Real-run readiness:** **0 real runs are staged or ready for the T15 benchmark.** Real evaluation remains pending manual browser download of the `.txt` runs into `../SIH26008-datasets/sensor/belt-drive-vibration/` (external to Git).

## Intake Manifest Contract

Every vibration intake `manifest.csv` must include one row per unique `run_id`:

| Column | Required | Description |
| --- | --- | --- |
| `file_path` | Yes | Path to the raw recording (relative to `manifest.csv` or absolute) |
| `run_id` | Yes | Unique non-empty run identifier |
| `machine_id` | Optional | Machine/rig identifier when supplied by the source |
| `label` | Yes | Health label (e.g., `healthy`, `unbalanced`, `faulty_belt`) |
| `sampling_hz` | Yes | Positive finite sampling frequency in Hz |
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
