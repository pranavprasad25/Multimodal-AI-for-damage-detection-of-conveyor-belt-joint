"""Tests for scripts/replay_sync.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.replay_sync import main, match_replay_records

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "replay_sync" / "replay_cases.json"


def _make_record(**overrides):
    base = {
        "modality": "sensor",
        "origin": "synthetic",
        "dataset_id": "ds-1",
        "run_id": "run-1",
        "pass_id": "pass-1",
        "joint_id": "joint-1",
        "source_id": "sensor-1",
        "model_version": "sensor-v1.0.0",
        "captured_at": "2026-01-01T12:00:00.000Z",
        "clock_provenance": {
            "clock_mode": "shared_clock",
            "clock_domain": "ntp-1",
            "offset_ms": 0.0,
        },
        "quality": "valid",
        "evidence": {"kind": "operating_state", "state": "normal"},
    }
    base.update(overrides)
    return base


def test_fixture_covers_valid_unmatched_unrelated_and_out_of_tolerance(capsys):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    result = match_replay_records(payload, tolerance_ms=250.0)

    assert result["summary"]["paired_events"] == 1
    assert result["summary"]["unmatched_events"] == 3
    assert result["summary"]["rejected_count"] == 2

    paired = [e for e in result["events"] if e["sync"]["status"] == "paired"]
    assert len(paired) == 1
    assert paired[0]["origin"] == "synthetic"
    assert paired[0]["run_id"] == "run-001"
    assert paired[0]["pass_id"] == "pass-001"
    assert paired[0]["joint_id"] == "joint-07"
    assert paired[0]["sync"]["delta_ms"] == pytest.approx(80.0)

    reasons = {r["reason"] for r in result["rejected"]}
    assert reasons == {"unrelated_dataset", "out_of_tolerance"}

    exit_code = main([str(FIXTURE_PATH), "--tolerance-ms", "250"])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    parsed = json.loads(captured.out)
    assert parsed["summary"]["paired_events"] == 1


@pytest.mark.parametrize(
    ("sensor_overrides", "vision_overrides", "expected_reason"),
    [
        ({"run_id": "run-a"}, {"run_id": "run-b"}, "cross_run"),
        ({"pass_id": "pass-a"}, {"pass_id": "pass-b"}, "cross_pass"),
        ({"origin": "recorded"}, {"origin": "synthetic"}, "cross_origin"),
        ({"joint_id": "joint-a"}, {"joint_id": "joint-b"}, "cross_joint"),
        (
            {"clock_provenance": {"clock_mode": "shared_clock", "clock_domain": "clk-a", "offset_ms": 0}},
            {"clock_provenance": {"clock_mode": "shared_clock", "clock_domain": "clk-b", "offset_ms": 0}},
            "mismatched_clock_domain",
        ),
    ],
)
def test_rejects_cross_boundary_joins(sensor_overrides, vision_overrides, expected_reason):
    s = _make_record(modality="sensor", **sensor_overrides)
    v = _make_record(modality="vision", source_id="cam-1", evidence={"detections": []}, **vision_overrides)
    result = match_replay_records([s, v], tolerance_ms=250.0)

    assert result["summary"]["paired_events"] == 0
    assert any(r["reason"] == expected_reason for r in result["rejected"])


def test_rejects_ambiguous_multiple_candidates_in_same_pass():
    s = _make_record(modality="sensor")
    v1 = _make_record(modality="vision", source_id="cam-1", evidence={"detections": []})
    v2 = _make_record(modality="vision", source_id="cam-2", evidence={"detections": []})
    result = match_replay_records([s, v1, v2], tolerance_ms=250.0)

    assert result["summary"]["paired_events"] == 0
    assert any(r["reason"] == "ambiguous_match" for r in result["rejected"])


def test_rejects_malformed_timestamp_without_utc_offset():
    bad = _make_record(captured_at="2026-01-01T12:00:00")
    result = match_replay_records([bad])
    assert result["summary"]["paired_events"] == 0
    assert result["rejected"][0]["reason"] == "malformed_record"
