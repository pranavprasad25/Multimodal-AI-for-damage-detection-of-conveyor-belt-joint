"""Validation for version 1 of the sensor and vision evidence contract."""

from datetime import datetime
from math import isclose

from scripts.prepare_sensor_data import LABEL_MAP


OPERATING_STATES = frozenset(LABEL_MAP.values())


def parse_capture_time(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("A timestamp must be an ISO 8601 string with a UTC offset.")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("A timestamp must be an ISO 8601 string with a UTC offset.") from exc
    if timestamp.utcoffset() is None:
        raise ValueError("A timestamp must include a UTC offset.")
    return timestamp


def _text(record: dict, key: str) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string.")


def _unit_score(value: object, field: str) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a finite number between 0 and 1.")


def _validate_sensor(evidence: dict) -> None:
    kind = evidence.get("kind")
    if kind == "operating_state":
        state = evidence.get("state")
        if state not in LABEL_MAP.values():
            raise ValueError("Unknown sensor operating state.")
        probabilities = evidence.get("probabilities")
        if probabilities is None:
            return
        if not isinstance(probabilities, dict) or probabilities.keys() != OPERATING_STATES:
            raise ValueError("Sensor probabilities must cover all documented operating states.")
        for value in probabilities.values():
            _unit_score(value, "Sensor probability")
        if not isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Sensor probabilities must sum to 1.")
        if not isclose(probabilities[state], max(probabilities.values()), abs_tol=1e-9):
            raise ValueError("Sensor state must have a highest class probability.")
    elif kind == "vibration_anomaly":
        _unit_score(evidence.get("score"), "Vibration anomaly score")
    else:
        raise ValueError("Unknown sensor evidence kind.")


def _validate_vision(evidence: dict) -> None:
    detections = evidence.get("detections")
    if not isinstance(detections, list):
        raise ValueError("Vision detections must be a list.")
    for detection in detections:
        if not isinstance(detection, dict) or detection.get("label") != "crack":
            raise ValueError("Each detection must identify the supported crack class.")
        _unit_score(detection.get("confidence"), "Detection confidence")
        box = detection.get("box")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("A detection box must contain four normalized coordinates.")
        for coordinate in box:
            _unit_score(coordinate, "Detection box coordinate")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("A detection box must have positive width and height.")


def validate_event(event: dict) -> None:
    """Raise ValueError for malformed evidence, including malformed unavailable branches."""
    if not isinstance(event, dict):
        raise ValueError("An evidence event must be an object.")
    if type(event.get("schema_version")) is not int or event["schema_version"] != 1:
        raise ValueError("An evidence event must use schema_version 1.")
    if event.get("origin") not in ("recorded", "synthetic"):
        raise ValueError("Event origin must be recorded or synthetic.")
    for field in ("run_id", "joint_id", "pass_id"):
        if event.get(field) is not None:
            _text(event, field)

    for name, validate in (("sensor", _validate_sensor), ("vision", _validate_vision)):
        branch = event.get(name)
        if branch is None:
            continue
        if not isinstance(branch, dict):
            raise ValueError(f"{name} must be an object or null.")
        for field in ("source_id", "model_version"):
            _text(branch, field)
        parse_capture_time(branch.get("captured_at"))
        quality = branch.get("quality")
        if quality not in ("valid", "unknown", "invalid"):
            raise ValueError(f"{name} quality must be valid, unknown, or invalid.")
        if branch.get("evidence") is None and quality != "valid":
            continue
        if not isinstance(branch.get("evidence"), dict):
            raise ValueError(f"{name} evidence must be an object when supplied.")
        validate(branch["evidence"])
