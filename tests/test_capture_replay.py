import json
from pathlib import Path

import pytest

from scripts.bench_camera_capture import build_capture_record
from scripts.capture_replay import main, replay_capture
from scripts.inspection_store import read_events

FIXTURES = Path(__file__).parent / "fixtures"
LOG = FIXTURES / "bench_sensor_log.json"
PREDICTIONS = FIXTURES / "capture_predictions.json"


@pytest.fixture
def inputs():
    return json.loads(LOG.read_text()), json.loads(PREDICTIONS.read_text())


def test_saved_replay_and_retry(tmp_path, capsys):
    db = tmp_path / "capture.sqlite"
    for inserted in (4, 0):
        main([str(LOG), str(PREDICTIONS), "--database", str(db)])
        result = json.loads(capsys.readouterr().out)
        assert result["storage"] == {"inserted": inserted, "unchanged": 4 - inserted}
        assert result["rejected"] == []
        assert read_events(db) == result["events"]
    first, _, third, fourth = result["events"]
    assert first["sync"]["delta_ms"] == 4
    assert first["reasons"] == ["vibration_anomaly_high", "vision_no_crack_above_review_threshold"]
    assert first["vision"]["reading"]["evidence_ref"] == "samples/belt_sample_1.png"
    reading = first["sensor"]["reading"]
    assert reading["source_id"] == "logger-01"
    assert reading["captured_at"] == "2026-01-01T12:00:03Z"
    assert reading["clock_provenance"]["offset_ms"] == 20
    assert third["status"] == "insufficient_data"
    assert third["reasons"] == ["sensor_invalid_quality", "vision_missing"]
    assert fourth["sensor"]["availability"] == "missing"


@pytest.mark.parametrize("field,value", [
    ("run_id", "other"), ("joint_id", "other"), ("source_id", "other"),
    ("origin", "recorded"), ("evidence_ref", "other.png"),
    ("captured_at", "2026-01-01T12:00:03.025Z"),
    ("clock_provenance", {"clock_mode": "shared_clock", "clock_domain": "other"}),
])
def test_mismatch_rejects_entire_pair(inputs, field, value):
    log, predictions = inputs
    predictions[1][field] = value
    result = replay_capture(log, predictions)
    assert result["rejected"][0]["reason"] == "capture_mismatch"
    assert all(row["pass_id"] != "pass-1" for row in result["records"])


def test_unmatched_prediction_and_duplicate(inputs):
    log, predictions = inputs
    predictions[0]["pass_id"] = "pass-99"
    result = replay_capture(log, predictions)
    assert result["rejected"][0]["reason"] == "no_matching_capture"
    assert result["events"][0]["sensor"]["reading"]["quality"] == "unknown"
    with pytest.raises(ValueError, match="Duplicate"):
        replay_capture(log, predictions + predictions[:1])


def test_outside_tolerance_is_not_reintroduced(inputs):
    result = replay_capture(*inputs, tolerance_ms=5)
    assert {r["pass_id"] for r in result["rejected"]} == {"pass-2"}
    assert [e["pass_id"] for e in result["events"]] == ["pass-1", "pass-3", "pass-4"]


def test_unknown_joint_and_camera_quality(inputs, tmp_path):
    log, predictions = inputs
    row = predictions[-1]
    crop = tmp_path / "crop.png"
    frame = build_capture_record(
        Path(row["evidence_ref"]), crop, clock_domain=log["clock"]["clock_domain"],
        **{k: row[k] for k in ("origin", "dataset_id", "run_id", "pass_id", "source_id", "captured_at")}
    )
    log["frames"][-1] = frame
    row.update(joint_id=None, evidence_ref=str(crop))
    last = replay_capture(log, predictions)["events"][-1]
    assert last["joint_id"] is None
    assert last["vision"]["reading"]["quality"] == "unknown"
    frame["quality"] = "invalid"
    assert replay_capture(log, [])["events"][-1]["vision"]["reading"]["quality"] == "invalid"
    frame["source_id"] = "wrong"
    assert replay_capture(log, [])["rejected"][0]["reason"] == "capture_mismatch"
