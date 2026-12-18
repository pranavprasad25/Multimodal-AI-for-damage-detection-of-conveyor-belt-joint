"""Unit tests for scripts/benchmark_vibration_anomaly.py using synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.benchmark_vibration_anomaly import (
    _load_signals,
    extract_window_features,
    main,
    run_benchmark,
)


def _write_synthetic_runs(base_dir: Path) -> Path:
    rng = np.random.default_rng(42)
    records = []
    for idx in range(4):
        sig = rng.normal(0.0, 0.2, size=2048)
        fpath = base_dir / f"healthy_{idx}.csv"
        np.savetxt(fpath, sig, fmt="%.6f")
        records.append(
            {
                "run_id": f"run_h_{idx}",
                "label": "healthy",
                "sampling_hz": 12800,
                "unit": "m/s^2",
                "file_path": fpath.name,
            }
        )
    for idx in range(2):
        sig = rng.normal(0.0, 1.5, size=2048)
        fpath = base_dir / f"faulty_{idx}.csv"
        np.savetxt(fpath, sig, fmt="%.6f")
        records.append(
            {
                "run_id": f"run_f_{idx}",
                "label": "faulty_belt",
                "sampling_hz": 12800,
                "unit": "m/s^2",
                "file_path": fpath.name,
            }
        )
    manifest_path = base_dir / "manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    return manifest_path


def test_extract_window_features_shape_and_values():
    signal = np.ones(1536, dtype=np.float64) * 2.0
    feats = extract_window_features(signal, window_samples=512, hop_samples=512)
    assert len(feats) == 3
    assert np.allclose(feats["rms"], 2.0)
    assert np.allclose(feats["peak_to_peak"], 0.0)


def test_run_benchmark_splits_by_run_and_detects_faults(tmp_path: Path):
    manifest = _write_synthetic_runs(tmp_path)
    report = run_benchmark(manifest, window_samples=512, hop_samples=512, seed=42)

    assert report["run_split"]["shared_run_ids_count"] == 0
    assert len(report["run_split"]["train_healthy_run_ids"]) == 2
    assert len(report["run_split"]["test_healthy_run_ids"]) == 2
    assert len(report["run_split"]["test_faulty_run_ids"]) == 2

    thresh_res = report["results"]["healthy_rms_threshold"]
    iso_res = report["results"]["isolation_forest"]
    assert thresh_res["held_out_faulty_detection_rate"] == pytest.approx(1.0)
    assert iso_res["held_out_faulty_detection_rate"] == pytest.approx(1.0)


def test_cli_reads_acceleration_column_and_reports_per_setting(tmp_path: Path):
    manifest = _write_synthetic_runs(tmp_path)
    runs = pd.read_csv(manifest)
    runs["operating_setting"] = ["low", "low", "high", "high", "low", "high"]
    runs["sampling_hz"] = np.nan
    runs.to_csv(manifest, index=False)
    for path in runs["file_path"]:
        signal = np.loadtxt(tmp_path / path)
        np.savetxt(tmp_path / path, np.column_stack((np.arange(len(signal)), signal)))

    output = tmp_path / "benchmark.json"
    assert main([
        "--manifest", str(manifest), "--output", str(output), "--value-column", "1",
        "--stratify-by-setting", "--window-samples", "512",
    ]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["value_column"] == 1
    assert report["sampling_hz"] == []
    assert report["unknown_sampling_hz_runs"] == 6
    by_setting = report["results"]["healthy_rms_threshold"]["by_operating_setting"]
    assert {name: result["held_out_runs_by_label"]["faulty_belt"] for name, result in by_setting.items()} == {
        "high": {"runs": 1, "runs_with_flag": 1},
        "low": {"runs": 1, "runs_with_flag": 1},
    }


def test_missing_manifest_exits_nonzero(tmp_path: Path, capsys):
    exit_code = main(["--manifest", str(tmp_path / "missing_manifest.csv")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Vibration manifest not found" in captured.err


def test_multi_channel_and_exclude_manifest(tmp_path: Path):
    manifest = _write_synthetic_runs(tmp_path)
    runs = pd.read_csv(manifest)
    for path in runs["file_path"]:
        sig = np.loadtxt(tmp_path / path)
        np.savetxt(tmp_path / path, np.column_stack((np.arange(len(sig)), sig, sig * 0.5)))

    excl_manifest = tmp_path / "excluded.csv"
    pd.DataFrame(
        [{"run_id": "other_run", "label": "healthy", "sampling_hz": 12800, "unit": "g", "file_path": "other.csv"}]
    ).to_csv(excl_manifest, index=False)

    report = run_benchmark(
        manifest,
        window_samples=512,
        hop_samples=512,
        value_columns=[1, 2],
        exclude_manifest_path=excl_manifest,
    )
    assert report["value_columns"] == [1, 2]
    assert len(report["feature_names"]) == 8
    assert report["excluded_baseline_runs_count"] == 1
    assert report["shared_with_excluded_baseline_count"] == 0

    with pytest.raises(ValueError, match="overlaps with excluded baseline manifest"):
        run_benchmark(
            manifest,
            window_samples=512,
            hop_samples=512,
            value_columns=[1, 2],
            exclude_manifest_path=manifest,
        )


def test_load_signals_rejects_gaps_at_different_positions(tmp_path: Path):
    gapped = tmp_path / "gapped.csv"
    gapped.write_text("0,1,10\n1,,20\n2,3,\n3,4,40\n", encoding="utf-8")

    with pytest.raises(ValueError, match="row 2, channel 1; row 3, channel 2"):
        _load_signals(gapped, [1, 2])


@pytest.mark.parametrize("middle", ["1\t\t20", "", "1\tinf\t20"])
def test_single_channel_does_not_shift_or_drop_missing_rows(tmp_path, middle):
    path = tmp_path / "waveform.txt"
    path.write_text(f"0\t1\t10\n{middle}\n2\t3\t30\n")
    with pytest.raises(ValueError, match="row 2, channel 1"):
        _load_signals(path, [1])


def test_load_signals_rejects_unequal_missing_counts(tmp_path: Path):
    unequal = tmp_path / "unequal.csv"
    unequal.write_text("0,1,10\n1,NaN,20\n2,bad,30\n3,4,inf\n", encoding="utf-8")

    with pytest.raises(ValueError, match="row 2, channel 1; row 3, channel 1; row 4, channel 2"):
        _load_signals(unequal, [1, 2])


def test_load_signals_and_benchmark_reject_repeated_channels(tmp_path: Path):
    intact = tmp_path / "intact.csv"
    intact.write_text("0,1.0,10.0\n1,2.0,20.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate waveform column"):
        _load_signals(intact, [1, 1])

    manifest = _write_synthetic_runs(tmp_path)
    with pytest.raises(ValueError, match="Duplicate waveform column"):
        run_benchmark(manifest, window_samples=512, hop_samples=512, value_columns=[0, 0])


def test_load_signals_accepts_intact_single_and_dual_channels(tmp_path: Path):
    intact = tmp_path / "intact.csv"
    intact.write_text("0,1.0,10.0\n1,2.0,20.0\n2,3.0,30.0\n", encoding="utf-8")

    single = _load_signals(intact, [1])
    assert list(single.keys()) == [1]
    assert np.allclose(single[1], [1.0, 2.0, 3.0])

    dual = _load_signals(intact, [1, 2])
    assert list(dual.keys()) == [1, 2]
    assert np.allclose(dual[1], [1.0, 2.0, 3.0])
    assert np.allclose(dual[2], [10.0, 20.0, 30.0])
