# Vibration Anomaly Benchmark & T15 Fallback (T15)

This document records the **T15** status following the **T05** qualification in [vibration_dataset_qualification.md](vibration_dataset_qualification.md).

> [!IMPORTANT]
> **No real T15 evaluation ran.** Because no suitable run-identified conveyor or belt-drive vibration files are staged locally, **no measured anomaly scores are reported here**.

## Exact Missing Files and Fields

| Source | Missing Files or Fields | What Comparison Is Prevented |
| --- | --- | --- |
| **Coal-mine conveyor CSV** (`dataset.csv`) | Missing vibration/accelerometer channels, sampling frequency, `run_id`, and `machine_id`. | Cannot compute window features (RMS, peak-to-peak) or split by operating run. |
| **GAMHE 5.0 Conveyor Belt** (`10.5281/zenodo.23320044`) | Missing all 8 experiment CSVs (embargoed on Zenodo until `2027-04-07`) and missing raw waveforms. | Cannot inspect or evaluate any conveyor vibration runs today. |
| **Mendeley Belt-Drive Vibration** (`10.17632/jf8v2ndydr.1`) | Missing the 459 `.txt` vibration run files locally (automated download blocked by Cloudflare `HTTP 403`). | Cannot fit healthy-only models on training runs or compare false-alarm rates on held-out healthy runs vs. faulty-belt/unbalanced runs. |
| **VBL-VA001** (`feature_VBL-VA001.csv`) | Missing `run_id`, `machine_id`, and raw time-series waveforms (plus pump/bearing rig rather than belt-drive). | Cannot verify run-level independence or separate training and held-out runs without leakage. |

## What Makes an Independent Evaluation Possible

To run a valid T15 benchmark without run-level leakage:

1. **Obtain run-identified vibration waveforms** from either:
   - Downloading the **Mendeley Belt-Drive** `.txt` runs (`10.17632/jf8v2ndydr.1`) manually via browser into `../SIH26008-datasets/sensor/belt-drive-vibration/` and verifying SHA-256 hashes, **or**
   - Recording bench conveyor accelerometer runs with explicit `run_id`, `machine_id`, `sampling_hz`, physical unit (e.g., `m/s^2` or `g`), and `label` (`healthy` / fault class).
2. **Create a run manifest CSV** (`manifest.csv`) with columns `run_id`, `label`, `sampling_hz`, `unit`, and `file_path` (each waveform file containing one numeric vibration column or `--value-column` selection).
3. **Run the benchmark script** so runs are split **before** windowing, healthy-only training runs freeze the window size, RMS threshold, and Isolation Forest parameters, and held-out runs report healthy false-alarm rate alongside fault detection:

```powershell
python scripts/benchmark_vibration_anomaly.py --manifest ../SIH26008-datasets/sensor/belt-drive-vibration/manifest.csv
```

## Model & Split Protocol (`scripts/benchmark_vibration_anomaly.py`)

- **Run-grouped split first:** Assign entire `run_id`s to `train` (healthy runs only) and `test` (held-out healthy + faulty runs) before creating windows, guaranteeing `train_run_ids` and `test_run_ids` are disjoint.
- **Frozen window & feature contract:** Fixed `window_samples` (default `1024`) and `hop_samples` (default `512`) extracting `rms`, `peak_to_peak`, `crest_factor`, and `std`.
- **Healthy-only baselines:**
  1. **Healthy RMS threshold:** Frozen quantile (default `0.99`) of window `rms` on healthy training runs.
  2. **Isolation Forest:** `StandardScaler` + `IsolationForest` fitted solely on healthy training windows.
- **Reported metrics (when real data is staged):** Source identity, run split counts, units, model hyperparameters, held-out healthy false-alarm rate (with numerator/denominator), and held-out faulty-run detection rate.
