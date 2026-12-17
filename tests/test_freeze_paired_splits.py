"""Tests for scripts/freeze_paired_splits.py (T38)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.freeze_paired_splits import freeze_paired_splits, main, verify_frozen_split

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "t38_paired_split_manifest.json"


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_freeze_and_verify_synthetic_t38_manifest(tmp_path: Path, capsys):
    frozen_out = tmp_path / "frozen.json"
    exit_code = main([str(FIXTURE_PATH), "--output", str(frozen_out)])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "Froze synthetic T38 paired split" in captured.out

    assert main([str(FIXTURE_PATH), "--verify", str(frozen_out)]) == 0

    frozen = json.loads(frozen_out.read_text(encoding="utf-8"))
    assert frozen["schema_version"] == 1
    assert frozen["protocol"] == "T27"
    assert frozen["is_measured_bench_data"] is False
    assert frozen["split_counts"] == {"train": 1, "dev": 1, "holdout": 2}


def test_verify_frozen_split_detects_drift():
    manifest = _load_fixture()
    frozen = freeze_paired_splits(manifest)
    drifted = copy.deepcopy(manifest)
    drifted["runs"][0]["split_role"] = "dev"

    with pytest.raises(ValueError, match="Frozen split mismatch"):
        verify_frozen_split(drifted, frozen)


def test_rejects_reused_sensor_ref_and_hash():
    manifest = _load_fixture()
    manifest["runs"][1]["sensor_ref"] = manifest["runs"][0]["sensor_ref"]
    with pytest.raises(ValueError, match="reused sensor_ref"):
        freeze_paired_splits(manifest)

    manifest = _load_fixture()
    manifest["runs"][1]["sensor_sha256"] = manifest["runs"][0]["sensor_sha256"]
    with pytest.raises(ValueError, match="duplicate sensor_sha256"):
        freeze_paired_splits(manifest)


def test_rejects_specimen_or_session_crossing_into_holdout():
    manifest = _load_fixture()
    manifest["runs"][2]["specimen_id"] = manifest["runs"][0]["specimen_id"]
    with pytest.raises(ValueError, match="Specimen group\\(s\\) cross between train/dev and holdout"):
        freeze_paired_splits(manifest)

    manifest = _load_fixture()
    manifest["runs"][2]["session_id"] = manifest["runs"][0]["session_id"]
    with pytest.raises(ValueError, match="Session group\\(s\\) cross between train/dev and holdout"):
        freeze_paired_splits(manifest)
