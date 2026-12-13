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

## Model & Split Protocol (`scripts/benchmark_vibration_anomaly.py`)

- **Run-grouped split first:** Assign entire `run_id`s to `train` (healthy runs only) and `test` (held-out healthy + faulty runs) before creating windows, guaranteeing `train_run_ids` and `test_run_ids` are disjoint.
- **Frozen window & feature contract:** Fixed `window_samples` (default `1024`) and `hop_samples` (default `512`) extracting `rms`, `peak_to_peak`, `crest_factor`, and `std`.
- **Healthy-only baselines:**
  1. **Healthy RMS threshold:** Frozen quantile (default `0.99`) of window `rms` on healthy training runs.
  2. **Isolation Forest:** `StandardScaler` + `IsolationForest` fitted solely on healthy training windows.
- **Reported metrics:** Input column, units, sampling-frequency availability, split IDs, model settings, window counts, and run counts by label and operating setting.
