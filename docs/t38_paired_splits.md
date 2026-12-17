# T38 Paired Recording Split Manifest & Freezing Guide

`scripts/freeze_paired_splits.py` validates a versioned T38 paired sensor/video manifest and freezes `train`, `dev`, and `holdout` splits for the [T27 paired fusion evaluation protocol](paired_fusion_evaluation_protocol.md).

> [!IMPORTANT]
> **Synthetic fixture vs. measured bench recordings:** `tests/fixtures/t38_paired_split_manifest.json` is a **synthetic** fixture (`origin: "synthetic"`, `is_measured_bench_data: false`). Real measured manifests must be populated only after #108, #109, and #110 provide approved paired bench recordings, keeping all raw sensor and video files outside Git.

## Versioned Manifest Fields (`schema_version: 1`)

Each entry in `runs[]` records:
- `run_id`, `sensor_ref`, `video_ref`, `label_ref`, `independent_label`
- `specimen_id` and `session_id` (grouping keys that must not cross between `train`/`dev` and `holdout`)
- `quality` (`"valid"`, `"degraded"`, `"invalid"`) and `split_role` (`"train"`, `"dev"`, `"holdout"`)
- `sensor_sha256` and `video_sha256` (64-character hex digests to detect reused recordings)
- `units`, `speed_rpm`, `load_kg`, and `sampling_hz`

## Freeze and Verify Commands

Freeze the synthetic T38 split and verify it against the saved artifact:

```powershell
python -m scripts.freeze_paired_splits tests/fixtures/t38_paired_split_manifest.json --output outputs/t38-frozen-split.json
python -m scripts.freeze_paired_splits tests/fixtures/t38_paired_split_manifest.json --verify outputs/t38-frozen-split.json
```

## Valid and Rejected Synthetic Cases

- **Valid T38 fixture:** `tests/fixtures/t38_paired_split_manifest.json` freezes `1` train, `1` dev, and `2` holdout runs across disjoint `specimen_id` and `session_id` groups (`split_sha256` verified).
- **Rejected T38 cases:** Reused `sensor_ref` or `video_ref`, duplicate `sensor_sha256` or `video_sha256`, `specimen_id` or `session_id` crossing between `train`/`dev` and `holdout`, and frozen-split drift.
- **Rejected T37 bench condition cases (`scripts/calibrate_bench_baseline.py`):** Changing a 600 RPM holdout row to `units=g` and `speed_rpm=bad-speed` (#125 reproduction), inconsistent `speed_rpm` or `load_kg` within an `operating_setting`, incompatible `units`/`rig_id`/`sensor_mounting`/`sampling_hz`, or blank identifiers.

## Tests

```powershell
python -m pytest tests/test_bench_healthy_baseline.py tests/test_freeze_paired_splits.py -v
```
