"""Tests for scripts/calibrate_bench_baseline.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.calibrate_bench_baseline import (
    calibrate_bench_baseline,
    check_setting_coverage,
    main,
)

FIXTURE_MANIFEST = (
    Path(__file__).resolve().parent / "fixtures" / "bench_healthy_baseline" / "manifest.csv"
)


def _copy_fixture(tmp_path: Path) -> Path:
    src_dir = FIXTURE_MANIFEST.parent
    for path in src_dir.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    return tmp_path / "manifest.csv"


def test_calibrate_synthetic_fixture_and_flag_outside_coverage(tmp_path: Path, capsys):
    out_json = tmp_path / "bench_cal.json"
    exit_code = main(
        [
            "--manifest",
            str(FIXTURE_MANIFEST),
            "--output",
            str(out_json),
            "--check-setting",
            "600_rpm_0_kg",
            "--check-setting",
            "1800_rpm_10_kg",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "Calibrated synthetic bench baseline" in captured.out

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["origin"] == "synthetic"
    assert report["is_measured_bench_data"] is False
    assert report["split_counts"] == {"fit_runs": 2, "tune_runs": 2, "holdout_runs": 2}

    by_cond = report["holdout_false_alerts_by_condition"]
    assert set(by_cond.keys()) == {"600_rpm_0_kg", "1200_rpm_5_kg"}
    for cond_stats in by_cond.values():
        assert cond_stats["fit_runs"] == 1
        assert cond_stats["tune_runs"] == 1
        assert cond_stats["holdout_healthy_runs"] == 1

    cov = {c["operating_setting"]: c for c in report["coverage_checks"]}
    assert cov["600_rpm_0_kg"]["in_coverage"] is True
    assert cov["600_rpm_0_kg"]["status"] == "covered"
    assert cov["1800_rpm_10_kg"]["in_coverage"] is False
    assert cov["1800_rpm_10_kg"]["status"] == "outside_calibration_coverage"


def test_check_setting_coverage_helper():
    assert check_setting_coverage(["600_rpm_0_kg"], "600_rpm_0_kg")["in_coverage"] is True
    assert (
        check_setting_coverage(["600_rpm_0_kg"], "2000_rpm_10_kg")["status"]
        == "outside_calibration_coverage"
    )


def test_missing_holdout_role_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest)
    df = df[df["run_id"] != "bench_1200_hold"]
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="missing required healthy split role"):
        calibrate_bench_baseline(manifest)


def test_non_valid_recording_quality_rejected(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest)
    df.loc[0, "recording_quality"] = "invalid"
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="only 'valid' healthy runs may enter calibration"):
        calibrate_bench_baseline(manifest)


def test_missing_manifest_exits_nonzero(tmp_path: Path, capsys):
    exit_code = main(["--manifest", str(tmp_path / "missing.csv")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Bench manifest not found" in captured.err
