"""Contract and rule tests using synthetic observations."""

import json
from copy import deepcopy

import pytest

from scripts.fuse_inspection import evaluate_event, main
from scripts.inspection_evidence import OPERATING_STATES, parse_capture_time, validate_event


NOW = parse_capture_time("2026-01-01T12:00:05Z")
CAPTURE = "2026-01-01T12:00:04Z"


def reading(source, evidence, *, captured_at=CAPTURE, quality="valid"):
    return {
        "source_id": source,
        "model_version": "fixture-v1",
        "captured_at": captured_at,
        "quality": quality,
        "evidence": evidence,
    }


def sensor(state="normal", confidence=1.0):
    probabilities = {
        label: confidence if label == state else (1 - confidence) / (len(OPERATING_STATES) - 1)
        for label in OPERATING_STATES
    }
    return reading("sensor-1", {
        "kind": "operating_state", "state": state, "probabilities": probabilities,
    })


def vision(confidence=None):
    detections = [] if confidence is None else [
        {"label": "crack", "confidence": confidence, "box": [0.1, 0.2, 0.3, 0.4]}
    ]
    return reading("camera-1", {"detections": detections})


def event(sensor_reading=None, vision_reading=None):
    return {
        "schema_version": 1, "origin": "synthetic",
        "run_id": "run-1", "joint_id": "joint-1", "pass_id": "pass-2",
        "sensor": sensor_reading, "vision": vision_reading,
    }


@pytest.mark.parametrize(
    ("sensor_reading", "vision_reading", "status", "data_status"),
    [
        (sensor(), vision(), "no_alert", "complete"),
        (sensor(), vision(0.8), "priority_inspection", "complete"),
        (sensor("belt_break", 0.9), vision(), "priority_inspection", "complete"),
        (sensor("misalignment", 0.8), None, "inspect", "degraded"),
        (None, vision(0.8), "priority_inspection", "degraded"),
        (None, vision(0.5), "review", "degraded"),
        (None, None, "insufficient_data", "unavailable"),
    ],
)
def test_available_evidence_drives_inspection(sensor_reading, vision_reading, status, data_status):
    result = evaluate_event(event(sensor_reading, vision_reading), as_of=NOW)
    assert result["status"] == status
    assert result["data_status"] == data_status
    assert result["sensor"]["reading"] == sensor_reading
    assert result["vision"]["reading"] == vision_reading


@pytest.mark.parametrize(
    ("quality", "capture_time", "availability"),
    [
        ("unknown", CAPTURE, "unknown_quality"),
        ("invalid", CAPTURE, "invalid_quality"),
        ("valid", "2025-12-31T23:59:59Z", "stale"),
        ("valid", "2026-01-01T12:00:06Z", "future"),
    ],
)
def test_unavailable_sensor_cannot_override_available_vision(quality, capture_time, availability):
    suspicious = sensor("belt_break", 1.0)
    suspicious.update(quality=quality, captured_at=capture_time)
    result = evaluate_event(event(suspicious, vision(0.5)), as_of=NOW)
    assert result["status"] == "review"
    assert result["data_status"] == "degraded"
    assert result["sensor"]["availability"] == availability


def test_moderate_concerns_escalate_only_with_pass_identity():
    observation = event(sensor("slip", 0.8), vision(0.6))
    result = evaluate_event(observation, as_of=NOW)
    assert result["status"] == "priority_inspection"
    assert "sensor_and_vision_concern_in_same_pass" in result["reasons"]

    observation["pass_id"] = None
    assert evaluate_event(observation, as_of=NOW)["status"] == "inspect"


def test_persistence_uses_an_earlier_warning_for_the_same_joint_and_model():
    vibration = reading("vibration-1", {"kind": "vibration_anomaly", "score": 0.9})
    current = event(vibration)
    earlier = deepcopy(current)
    earlier["sensor"]["captured_at"] = "2026-01-01T12:00:00Z"
    earlier["pass_id"] = "pass-1"
    result = evaluate_event(current, previous=earlier, as_of=NOW)
    assert result["status"] == "priority_inspection"
    assert "sensor_warning_repeated" in result["reasons"]
    assert result["previous_sensor"] == earlier["sensor"]

    for changed in (
        {**earlier, "run_id": "another-run"},
        {**earlier, "joint_id": None},
        {**earlier, "origin": "recorded"},
        {**earlier, "sensor": {**earlier["sensor"], "model_version": "fixture-v2"}},
        {**earlier, "sensor": {**earlier["sensor"], "captured_at": "2025-12-31T23:59:59Z"}},
        current,
    ):
        assert evaluate_event(current, previous=changed, as_of=NOW)["status"] == "inspect"


@pytest.mark.parametrize(
    ("malformed", "message"),
    [
        ({"schema_version": True}, "schema_version"),
        ({"joint_id": ""}, "joint_id"),
        ({"vision": {**vision(), "captured_at": "2026-01-01T12:00:00"}}, "UTC offset"),
        ({"vision": vision(float("nan"))}, "confidence"),
        ({"sensor": reading("sensor-1", None)}, "evidence"),
        ({"sensor": reading("sensor-1", {
            "kind": "operating_state", "state": "slip", "probabilities": {"slip": 1.0}
        })}, "all documented"),
    ],
)
def test_malformed_payloads_are_rejected(malformed, message):
    with pytest.raises(ValueError, match=message):
        validate_event({**event(), **malformed})


def test_cli_emits_json_for_a_fixture_without_joint_identity(tmp_path, capsys):
    fixture = tmp_path / "event.json"
    source = {"schema_version": 1, "origin": "synthetic", "vision": vision(0.9)}
    fixture.write_text(json.dumps(source), encoding="utf-8")
    main([str(fixture), "--at", NOW.isoformat()])
    output = json.loads(capsys.readouterr().out)
    assert output["joint_id"] is None
    assert output["origin"] == "synthetic"
    assert output["status"] == "priority_inspection"
