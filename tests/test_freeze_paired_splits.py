"""Tests for scripts/freeze_paired_splits.py (T38)."""

from __future__ import annotations

import copy
import hashlib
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


@pytest.mark.parametrize("field,value", [
    ("independent_label", "changed"), ("quality", "degraded"), ("speed_rpm", 999),
    ("load_kg", 42), ("label_ref", "other.json"), ("sampling_hz", 25),
])
def test_freeze_detects_metadata_drift(field, value):
    manifest = _load_fixture()
    frozen = freeze_paired_splits(manifest)
    manifest["runs"][0][field] = value
    with pytest.raises(ValueError, match="Frozen split mismatch"):
        verify_frozen_split(manifest, frozen)


def test_detects_artifact_tampering_and_cross_modality_reuse():
    manifest = _load_fixture()
    frozen = freeze_paired_splits(manifest)
    frozen["splits"]["holdout"] = []
    with pytest.raises(ValueError, match="Frozen split mismatch"):
        verify_frozen_split(manifest, frozen)
    manifest["runs"][1]["video_sha256"] = manifest["runs"][0]["sensor_sha256"]
    with pytest.raises(ValueError, match="across modalities"):
        freeze_paired_splits(manifest)


def test_recorded_checks_actual_file_bytes_and_labels(tmp_path):
    manifest = _load_fixture()
    manifest["origin"] = "recorded"
    for row in manifest["runs"]:
        for branch in ("sensor", "video", "label"):
            ref = row[branch + "_ref"]
            path = tmp_path / ref
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(ref.encode())
            if branch != "label":
                row[branch + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = freeze_paired_splits(manifest, tmp_path)
    assert verify_frozen_split(manifest, frozen, tmp_path)
    (tmp_path / manifest["runs"][0]["label_ref"]).write_text("revised")
    with pytest.raises(ValueError, match="Frozen split mismatch"):
        verify_frozen_split(manifest, frozen, tmp_path)
    (tmp_path / manifest["runs"][0]["sensor_ref"]).write_bytes(b"altered")
    with pytest.raises(ValueError, match="sensor file hash mismatch"):
        freeze_paired_splits(manifest, tmp_path)
