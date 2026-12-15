# Vibration anomaly benchmark (T15)

This benchmark uses 27 checksum-verified recordings from [Mendeley Belt-Drive Vibration v1](https://data.mendeley.com/datasets/jf8v2ndydr/1) following [T05 qualification](vibration_dataset_qualification.md).

## Measured results

The subset uses 110 N tension at 400, 1,200, and 2,000 RPM. It contains three recordings per speed and condition. Each recording has 10,000 samples. The benchmark uses the first acceleration channel (column 1, zero-based), measured in `g`. The source material inspected did not establish a sampling frequency, so the window and hop are expressed in samples.

The seed-42 split held out one healthy run per speed (files `3.txt`, `27.txt`, and `49.txt`). Six healthy runs trained both baselines. The 21 held-out runs included three healthy and 18 abnormal recordings. A run counts as flagged when at least one window crosses the model threshold.

| Model | Healthy runs flagged | Faulty-belt runs flagged | Unbalanced runs flagged | Healthy windows flagged | Abnormal windows flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMS threshold | 0/3 | 1/9 | 0/9 | 0/54 | 1/324 |
| Isolation Forest | 0/3 | 3/9 | 0/9 | 0/54 | 4/324 |

RMS flagged one faulty-belt run at 2,000 RPM. Isolation Forest flagged all three faulty-belt runs at 1,200 RPM and none at the other speeds. The JSON report includes counts by operating setting. Both baselines missed most abnormal runs. Three healthy test runs are too few to estimate a reliable false-alarm rate. Conveyor-joint performance needs independently labeled recordings from the project bench.

## Reproduce the benchmark

Use the [intake guide](vibration_intake.md) to populate `manifest-110N-three-speeds.csv`. The measured manifest had SHA-256 `0403eb889adba61b18c171d1790aa37fa561e38096ebd492a4252d65e8ffaa62`. Set `$vibrationData` to the external root where the manifest and recordings are stored.

```powershell
python -m scripts.validate_vibration_intake --manifest "$vibrationData/manifest-110N-three-speeds.csv" --min-samples 10000 --value-column 1 --allow-unknown-sampling-hz
python -m scripts.benchmark_vibration_anomaly --manifest "$vibrationData/manifest-110N-three-speeds.csv" --value-column 1 --stratify-by-setting --output "$vibrationData/benchmark-110N-three-speeds.json"
```

## Expanded 70 N + 150 N Dual-Channel Blind Holdout (#106)

To extend coverage across tensions (`70 N` and `150 N`) and speeds (`400`, `1,200`, `2,000` RPM) while keeping the first 27 scored `110 N` runs completely out of the new evaluation (`--exclude-manifest`), 54 additional SHA-256-verified recordings (`Data 70-*` and `Data 150-*`, files `1–3.txt`, `25–27.txt`, `49–51.txt`) were evaluated across **both acceleration channels** (`--value-columns 1 2`, zero-based). The acquisition rate remains unconfirmed in source metadata, so `sampling_hz` retains its explicit unknown-rate status (`--allow-unknown-sampling-hz`).

The seed-42 stratified split trained on 12 healthy runs (`6` at `70 N`, `6` at `150 N`) and held out 6 healthy runs (`1` per speed/tension) plus 36 abnormal runs (`18` `faulty_belt`, `18` `unbalanced`), with `0` shared run IDs or files with the 27-run `110 N` baseline.

| Model (channels 1 & 2) | Healthy runs flagged | Faulty-belt runs flagged | Unbalanced runs flagged | Healthy windows flagged | Abnormal windows flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined RMS threshold (`q=0.99`) | 0/6 | 6/18 | 6/18 | 0/108 | 216/648 |
| Isolation Forest (`n=100`, `c=0.01`) | 3/6 | 18/18 | 18/18 | 5/108 | 401/648 |

Per-setting breakdown (`--stratify-by-setting`):
- **Combined RMS threshold:** Flagged `3/3` `faulty_belt` and `3/3` `unbalanced` runs at `2000_rpm_70_N` and `2000_rpm_150_N`, `0/3` at `400` and `1,200` RPM, and `0/1` healthy runs at every setting.
- **Isolation Forest:** Flagged `3/3` `faulty_belt` and `3/3` `unbalanced` runs at all six speed/tension settings; flagged `1/1` healthy run at `2000_rpm_70_N`, `2000_rpm_150_N`, and `400_rpm_150_N` (`0/1` at `400_rpm_70_N`, `1200_rpm_70_N`, and `1200_rpm_150_N`).

**Remaining acquisition blocker:** Individual Mendeley file URLs still return `HTTP 403` (Cloudflare browser challenge), so automated staging relies on HTTP byte-range reads against the publisher's Download All ZIP with per-file SHA-256 verification.

**Row-aligned channel validation (#124):** `_load_signals` validates all selected channels on the exact same source rows (rejecting missing, non-numeric, or non-finite samples with the affected 1-based row and 0-based channel, and rejecting repeated channel selections). Re-running the 54-run `70 N + 150 N` dual-channel benchmark (`--exclude-manifest manifest-110N-three-speeds.csv`) confirmed zero gaps across all 54 recordings and **identical** run splits and metrics (`0/6` healthy, `6/18` faulty-belt, `6/18` unbalanced for RMS; `3/6` healthy, `18/18` faulty-belt, `18/18` unbalanced for Isolation Forest).

```powershell
python -m scripts.validate_vibration_intake --manifest "$vibrationData/manifest-70N-150N-blind-holdout.csv" --min-samples 10000 --value-column 2 --allow-unknown-sampling-hz
python -m scripts.benchmark_vibration_anomaly --manifest "$vibrationData/manifest-70N-150N-blind-holdout.csv" --value-columns 1 2 --stratify-by-setting --exclude-manifest "$vibrationData/manifest-110N-three-speeds.csv" --output "$vibrationData/benchmark-70N-150N-dual-channel.json"
```

## Model & Split Protocol (`scripts/benchmark_vibration_anomaly.py`)

- **Run-grouped split first:** Assign entire `run_id`s to `train` (healthy runs only) and `test` (held-out healthy + faulty runs) before creating windows, guaranteeing `train_run_ids` and `test_run_ids` are disjoint.
- **Frozen window & feature contract:** Fixed `window_samples` (default `1024`) and `hop_samples` (default `512`) extracting `rms`, `peak_to_peak`, `crest_factor`, and `std`.
- **Healthy-only baselines:**
  1. **Healthy RMS threshold:** Frozen quantile (default `0.99`) of window `rms` on healthy training runs.
  2. **Isolation Forest:** `StandardScaler` + `IsolationForest` fitted solely on healthy training windows.
- **Reported metrics:** Input column, units, sampling-frequency availability, split IDs, model settings, window counts, and run counts by label and operating setting.
