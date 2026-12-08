"""Tests for scripts/prepare_sensor_data.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.prepare_sensor_data import (
    FEATURE_COLUMNS,
    LABEL_MAP,
    TARGET_COLUMN,
    compute_md5,
    main,
    prepare_sensor_data,
    resolve_input_csv_path,
)


def _write_sample_csv(path: Path, rows_per_class: int = 4) -> Path:
    records = []
    for idx, raw_label in enumerate(LABEL_MAP.keys()):
        for offset in range(rows_per_class):
            records.append(
                {
                    "皮带速度m/s": f"{3.0 + idx * 0.2 + offset * 0.01:.2f}",
                    "电机温度℃": f"{50.0 + idx * 5.0 + offset * 0.3:.1f}",
                    "电机电流A": f"{210.0 + idx * 10.0 + offset * 0.5:.1f}",
                    "滚筒温度℃": "59.5",
                    "皮带张力MP": "14",
                    "皮带运行状态": raw_label,
                }
            )
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def test_prepare_sensor_data_valid_and_preserves_source(tmp_path: Path):
    src_csv = _write_sample_csv(tmp_path / "dataset.csv", rows_per_class=4)
    before_md5 = compute_md5(src_csv)
    out_dir = tmp_path / "processed"

    manifest = prepare_sensor_data(src_csv, out_dir, seed=42, test_size=0.25)

    assert compute_md5(src_csv) == before_md5
    assert manifest["total_raw_rows"] == 20
    assert manifest["valid_rows"] == 20
    assert manifest["rejected_rows"] == 0
    assert manifest["train_rows"] == 15
    assert manifest["test_rows"] == 5
    assert manifest["leakage_checks"]["shared_row_ids_count"] == 0
    assert manifest["leakage_checks"]["has_run_or_machine_id"] is False

    train_df = pd.read_csv(out_dir / "train.csv")
    test_df = pd.read_csv(out_dir / "test.csv")
    expected_cols = ["source_row_id", *FEATURE_COLUMNS, TARGET_COLUMN]
    assert list(train_df.columns) == expected_cols
    assert list(test_df.columns) == expected_cols
    assert set(train_df[TARGET_COLUMN]).issubset(set(LABEL_MAP.values()))
    assert set(train_df["source_row_id"]).isdisjoint(set(test_df["source_row_id"]))
    assert test_df[TARGET_COLUMN].value_counts().to_dict() == {
        label: 1 for label in LABEL_MAP.values()
    }


def test_reproducible_split_across_runs(tmp_path: Path):
    src_csv = _write_sample_csv(tmp_path / "dataset.csv", rows_per_class=4)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    manifest_a = prepare_sensor_data(src_csv, out_a, seed=42, test_size=0.25)
    manifest_b = prepare_sensor_data(src_csv, out_b, seed=42, test_size=0.25)

    assert manifest_a["train_row_ids"] == manifest_b["train_row_ids"]
    assert manifest_a["test_row_ids"] == manifest_b["test_row_ids"]
    assert (out_a / "train.csv").read_text(encoding="utf-8") == (
        out_b / "train.csv"
    ).read_text(encoding="utf-8")
    assert (out_a / "test.csv").read_text(encoding="utf-8") == (
        out_b / "test.csv"
    ).read_text(encoding="utf-8")


def test_rejects_invalid_and_missing_rows(tmp_path: Path):
    src_csv = _write_sample_csv(tmp_path / "dataset.csv", rows_per_class=4)
    df = pd.read_csv(src_csv, dtype=str)
    bad_rows = pd.DataFrame(
        [
            {
                "皮带速度m/s": "",
                "电机温度℃": "52.0",
                "电机电流A": "220.0",
                "滚筒温度℃": "59.0",
                "皮带张力MP": "14",
                "皮带运行状态": "正常",
            },
            {
                "皮带速度m/s": "not_a_number",
                "电机温度℃": "52.0",
                "电机电流A": "220.0",
                "滚筒温度℃": "59.0",
                "皮带张力MP": "14",
                "皮带运行状态": "打滑",
            },
            {
                "皮带速度m/s": "4.10",
                "电机温度℃": "52.0",
                "电机电流A": "220.0",
                "滚筒温度℃": "59.0",
                "皮带张力MP": "14",
                "皮带运行状态": "unknown_state",
            },
            {
                "皮带速度m/s": "inf",
                "电机温度℃": "52.0",
                "电机电流A": "220.0",
                "滚筒温度℃": "59.0",
                "皮带张力MP": "14",
                "皮带运行状态": "正常",
            },
        ]
    )
    pd.concat([df, bad_rows], ignore_index=True).to_csv(src_csv, index=False)

    out_dir = tmp_path / "processed"
    manifest = prepare_sensor_data(src_csv, out_dir, seed=42, test_size=0.25)

    assert manifest["total_raw_rows"] == 24
    assert manifest["valid_rows"] == 20
    assert manifest["rejected_rows"] == 4

    rejected_df = pd.read_csv(out_dir / "rejected_rows.csv")
    assert list(rejected_df["source_row_id"]) == [20, 21, 22, 23]
    assert "invalid_or_missing_belt_speed_mps" in rejected_df.loc[0, "reason"]
    assert "invalid_or_missing_belt_speed_mps" in rejected_df.loc[1, "reason"]
    assert "unknown_operating_state:unknown_state" in rejected_df.loc[2, "reason"]
    assert "invalid_or_missing_belt_speed_mps" in rejected_df.loc[3, "reason"]


def test_missing_columns_raises_value_error(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"speed": 1.0, "label": "normal"}]).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Missing required column"):
        prepare_sensor_data(bad_csv, tmp_path / "out")


def test_cli_verify_checksum_failure_returns_nonzero(tmp_path: Path, capsys):
    src_csv = _write_sample_csv(tmp_path / "dataset.csv", rows_per_class=2)
    exit_code = main(
        [
            "--input",
            str(src_csv),
            "--output-dir",
            str(tmp_path / "out"),
            "--verify-checksum",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "CSV checksum mismatch" in captured.err


def test_cli_writes_manifest_and_exits_zero(tmp_path: Path, capsys):
    src_csv = _write_sample_csv(tmp_path / "dataset.csv", rows_per_class=5)
    out_dir = tmp_path / "out"
    exit_code = main(["--input", str(src_csv), "--output-dir", str(out_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0, captured.err
    assert "Prepared 25/25 rows" in captured.out
    manifest = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_units"] == {
        "belt_speed_mps": "m/s",
        "motor_temp_c": "°C",
        "motor_current_a": "A",
    }


def test_resolve_input_csv_path_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    custom_dir = tmp_path / "datasets"
    monkeypatch.setenv("CONVEYOR_DATA_DIR", str(custom_dir))
    monkeypatch.delenv("CONVEYOR_CSV_PATH", raising=False)
    assert resolve_input_csv_path() == custom_dir / "sensor/coal-mine-conveyor/dataset.csv"

    custom_csv = tmp_path / "override.csv"
    monkeypatch.setenv("CONVEYOR_CSV_PATH", str(custom_csv))
    assert resolve_input_csv_path() == custom_csv
