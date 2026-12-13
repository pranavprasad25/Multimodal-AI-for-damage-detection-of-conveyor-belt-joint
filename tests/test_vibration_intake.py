"""Tests for scripts/validate_vibration_intake.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.validate_vibration_intake import main, validate_intake_manifest

FIXTURE_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "vibration_intake" / "manifest.csv"


def _copy_fixture(tmp_path: Path) -> Path:
    src_dir = FIXTURE_MANIFEST.parent
    for path in src_dir.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    return tmp_path / "manifest.csv"


def test_validate_bundled_synthetic_fixture(capsys):
    summary = validate_intake_manifest(FIXTURE_MANIFEST, min_samples=32)
    assert summary["total_runs"] == 4
    assert summary["healthy_runs"] == 2
    assert summary["non_healthy_runs"] == 2
    assert summary["units"] == ["m/s^2"]
    assert summary["sampling_hz"] == [12800.0]
    assert summary["has_machine_ids"] is True

    exit_code = main(["--manifest", str(FIXTURE_MANIFEST), "--min-samples", "32"])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "Validated 4 runs" in captured.out


def test_missing_manifest_returns_nonzero(tmp_path: Path, capsys):
    exit_code = main(["--manifest", str(tmp_path / "missing.csv")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Vibration intake manifest not found" in captured.err


def test_missing_required_column_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest).drop(columns=["operating_setting"])
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="missing required column"):
        validate_intake_manifest(manifest)


def test_duplicate_run_id_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest)
    df.loc[1, "run_id"] = df.loc[0, "run_id"]
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="duplicate run_id"):
        validate_intake_manifest(manifest)


def test_invalid_sampling_hz_and_blank_setting_raise(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest, dtype=str)
    df.loc[0, "sampling_hz"] = "-100"
    df.loc[1, "operating_setting"] = ""
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="invalid sampling_hz"):
        validate_intake_manifest(manifest)


def test_unknown_rate_requires_explicit_sample_index_mode(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest, dtype=str)
    df["sampling_hz"] = ""
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="invalid sampling_hz"):
        validate_intake_manifest(manifest)

    summary = validate_intake_manifest(manifest, allow_unknown_sampling_hz=True)
    assert summary["sampling_hz"] == []
    assert summary["unknown_sampling_hz_runs"] == 4


def test_checksum_mismatch_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest, dtype=str)
    df.loc[0, "sha256"] = "0" * 64
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_intake_manifest(manifest)


def test_missing_recording_file_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    (tmp_path / "syn_h1.csv").unlink()

    with pytest.raises(ValueError, match="recording file not found"):
        validate_intake_manifest(manifest)


def test_insufficient_healthy_runs_raises(tmp_path: Path):
    manifest = _copy_fixture(tmp_path)
    df = pd.read_csv(manifest)
    df = df[df["run_id"] != "syn_h2"]
    df.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="At least 2 'healthy' runs are required"):
        validate_intake_manifest(manifest)
