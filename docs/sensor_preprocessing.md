# Sensor CSV Preprocessing & Reproducible Split (T08, T09)

`scripts/prepare_sensor_data.py` validates and normalizes the coal-mine conveyor sensor CSV without modifying the original file, then exports a deterministic stratified train/test split and manifest for downstream training (#44).

## Feature Contract and Units

The [versioned sensor interface](contracts/sensor-v1.0.0.json) links these source headers to the pipeline order, training-only warning ranges, and released label map.

| Raw CSV Column | Normalized Name | Unit | Data Type | Included in v1 |
| --- | --- | --- | --- | --- |
| `皮带速度m/s` | `belt_speed_mps` | `m/s` | `float` | Yes |
| `电机温度℃` | `motor_temp_c` | `°C` | `float` | Yes |
| `电机电流A` | `motor_current_a` | `A` | `float` | Yes |
| `滚筒温度℃` | — | `°C` | `float` | No (excluded in v1) |
| `皮带张力MP` | — | `MPa` | `int` | No (excluded in v1) |

## Operating-State Label Mapping

Target column: `皮带运行状态` → `operating_state`

| Raw Label | Documented Class | Count in Figshare v1 (150 rows) |
| --- | --- | --- |
| `正常` | `normal` | 30 |
| `打滑` | `slip` | 30 |
| `跑偏` | `misalignment` | 30 |
| `高温` | `high_temperature` | 30 |
| `断带` | `belt_break` | 30 |

## How to Run

From the repository root (after placing `dataset.csv` per [README.md](../README.md#dataset-setup)):

```powershell
python scripts/prepare_sensor_data.py --verify-checksum
```

Optional overrides:
- `--input <path>` or `CONVEYOR_CSV_PATH` / `CONVEYOR_DATA_DIR` environment variables.
- `--output-dir <dir>` (defaults to `data/processed`, which is git-ignored).
- `--seed 42` and `--test-size 0.2` (defaults produce 120 train rows / 30 test rows: 24 and 6 per class).

## Generated Outputs (`data/processed/`)

- `sensor_prepared.csv` — All validated rows with `source_row_id`, the three agreed features, and `operating_state`.
- `train.csv` — Stratified training split (with `source_row_id`).
- `test.csv` — Stratified held-out test split (with `source_row_id`).
- `rejected_rows.csv` — Any rows rejected for missing/blank values, non-numeric or non-finite numbers, or unknown labels, with the rejection reason and `source_row_id`.
- `split_manifest.json` — Provenance (source path, MD5 checksum `73e76d398eed7383bc34a7ca2f32b17b`), seed, `test_size`, feature units, `label_map`, class counts, `train_row_ids`, `test_row_ids`, and leakage-check results.

## Leakage Checks & Source CSV Limitations

- **No shared row IDs:** `train_row_ids` and `test_row_ids` are verified disjoint (`shared_row_ids_count == 0`).
- **Exact feature duplicates:** `within_dataset_exact_feature_duplicates` and `cross_split_exact_feature_duplicates` are both `0` on the Figshare v1 CSV (`150` rows).
- **Missing run and machine IDs:** The original coal-mine conveyor CSV contains **no timestamps, machine IDs, or run IDs**. Because rows cannot be grouped by operating run, this split is **exploratory at the row level** and cannot verify independence across runs.
- **Future grouped splitting:** When a future sensor source provides `run_id` or `machine_id` (or synchronized joint-pass identifiers), splitting must switch to grouped stratification (`StratifiedGroupKFold` / group-level holdout) so samples from the same run never appear in both train and test.

## Tests

```powershell
python -m pytest tests/test_prepare_sensor_data.py -v
```
