# Healthy Bench Baseline Preparation & Calibration (T37)

`scripts/calibrate_bench_baseline.py` prepares and validates a versioned healthy bench run manifest, enforces disjoint per-condition `fit`, `tune`, and `holdout` healthy splits, calibrates alert thresholds on `tune` runs, reports held-out healthy false-alert counts per condition, and flags operating settings outside calibration coverage.

> [!IMPORTANT]
> **Fixture vs. measured bench results:** Real bench calibration depends on the approved T34 bench plan and sensor-logger recordings from [#142](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/142). No real bench recordings are staged yet. The bundled `tests/fixtures/bench_healthy_baseline/` files are **synthetic fixtures** (`origin: "synthetic"`, `is_measured_bench_data: false`). Store all real raw bench files **outside Git** under `../SIH26008-datasets/sensor/bench-healthy/`.

## Versioned Run Manifest Contract (`schema_version: 1`)

Each row in `manifest.csv` represents one healthy bench run:

| Field | Required | Description |
| --- | --- | --- |
| `run_id` | Yes | Unique non-empty run identifier |
| `origin` | Yes | `"synthetic"` for fixtures or `"recorded"` for real bench runs |
| `rig_id` | Yes | Bench rig identifier (e.g., `bench-conveyor-01`) |
| `sensor_mounting` | Yes | Mounting location & axis (e.g., `drive-pulley-axial`) |
| `units` | Yes | Physical unit (e.g., `m/s^2`, `g`) |
| `speed_rpm` | Yes | Belt/motor speed setting (RPM) |
| `load_kg` | Yes | Applied load (kg) |
| `operating_setting` | Yes | Combined condition key (e.g., `600_rpm_0_kg`) |
| `label` | Yes | Must be `"healthy"` for baseline calibration runs |
| `recording_quality` | Yes | `"valid"`, `"degraded"`, or `"invalid"` (only `"valid"` runs enter calibration) |
| `split_role` | Yes | `"fit"` (baseline fitting), `"tune"` (threshold selection), or `"holdout"` (unseen healthy false-alert check) |
| `sampling_hz` | Yes | Positive finite acquisition rate in Hz |
| `file_path` | Yes | Path to the external recording file |
| `sha256` | Optional | Expected SHA-256 hex digest of `file_path` |

Every calibrated `operating_setting` must have at least one `fit`, one `tune`, and one unseen `holdout` healthy run with zero `run_id` or file overlap across roles.

## Reproducible Split & Calibration Commands

Exercise the pipeline on the **synthetic fixture**:

```powershell
python -m scripts.calibrate_bench_baseline --manifest tests/fixtures/bench_healthy_baseline/manifest.csv --output data/processed/bench_baseline_fixture.json --check-setting 600_rpm_0_kg --check-setting 1800_rpm_10_kg
```

Run this command once the real recordings from #142 are staged externally in `../SIH26008-datasets/sensor/bench-healthy/`.

```powershell
python -m scripts.calibrate_bench_baseline --manifest ../SIH26008-datasets/sensor/bench-healthy/manifest.csv --output ../SIH26008-datasets/sensor/bench-healthy/calibration-report.json
```

Settings not present in `calibrated_conditions` are flagged as `outside_calibration_coverage` (`in_coverage: false`).

## Tests

```powershell
python -m pytest tests/test_bench_healthy_baseline.py -v
```
