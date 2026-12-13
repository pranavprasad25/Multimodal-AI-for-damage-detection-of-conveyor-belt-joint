"""Apply provisional inspection rules to a validated evidence event."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from scripts.inspection_evidence import parse_capture_time, validate_event


INSPECTION_LEVEL = {"no_alert": 0, "review": 1, "inspect": 2, "priority_inspection": 3}
HIGH_SCORE = 0.8
REVIEW_CONFIDENCE = 0.5
DEFAULT_MAX_AGE = timedelta(seconds=5)


def _sensor_rule(evidence: dict) -> tuple[str, str]:
    if evidence["kind"] == "vibration_anomaly":
        if evidence["score"] >= HIGH_SCORE:
            return "inspect", "vibration_anomaly_high"
        return "no_alert", "vibration_anomaly_below_threshold"

    state = evidence["state"]
    probabilities = evidence.get("probabilities")
    confidence = probabilities[state] if probabilities is not None else None
    if state == "normal":
        if confidence is not None and confidence < REVIEW_CONFIDENCE:
            return "review", "sensor_normal_low_confidence"
        return "no_alert", "sensor_normal"
    if confidence is None or confidence < HIGH_SCORE:
        return "review", f"sensor_{state}_confidence_below_threshold_or_unknown"
    if state == "belt_break":
        return "priority_inspection", "sensor_belt_break_high_confidence"
    return "inspect", f"sensor_{state}_high_confidence"


def _vision_rule(evidence: dict) -> tuple[str, str]:
    confidence = max((detection["confidence"] for detection in evidence["detections"]), default=0)
    if confidence >= HIGH_SCORE:
        return "priority_inspection", "vision_crack_high_confidence"
    if confidence >= REVIEW_CONFIDENCE:
        return "review", "vision_crack_review_confidence"
    return "no_alert", "vision_no_crack_above_review_threshold"


def _effective_capture_time(branch: dict) -> datetime:
    return parse_capture_time(branch.get("aligned_at", branch["captured_at"]))


def _branch_result(branch: dict | None, rule, as_of: datetime, max_age: timedelta) -> dict:
    availability = "missing"
    if branch is not None:
        age = as_of - _effective_capture_time(branch)
        if age < timedelta():
            availability = "future"
        elif age > max_age:
            availability = "stale"
        elif branch["quality"] != "valid":
            availability = f"{branch['quality']}_quality"
        else:
            status, reason = rule(branch["evidence"])
            return {
                "availability": "available",
                "status": status,
                "reason": reason,
                "reading": branch,
            }
    return {"availability": availability, "status": None, "reason": None, "reading": branch}


def _sensor_warning_repeated(
    event: dict, previous: dict, sensor: dict, as_of: datetime, max_age: timedelta
) -> bool:
    if sensor["status"] != "inspect" or event.get("joint_id") is None or event.get("run_id") is None:
        return False
    if any(event.get(key) != previous.get(key) for key in ("origin", "run_id", "joint_id")):
        return False
    earlier = _branch_result(previous.get("sensor"), _sensor_rule, as_of, max_age)
    if earlier["reason"] != sensor["reason"]:
        return False
    earlier_reading = earlier["reading"]
    current_reading = sensor["reading"]
    return (
        earlier_reading["source_id"] == current_reading["source_id"]
        and earlier_reading["model_version"] == current_reading["model_version"]
        and _effective_capture_time(earlier_reading)
        < _effective_capture_time(current_reading)
    )


def evaluate_event(
    event: dict,
    *,
    as_of: datetime,
    previous: dict | None = None,
    max_age: timedelta = DEFAULT_MAX_AGE,
) -> dict:
    """Evaluate a supplied event. The caller is responsible for matching branch records."""
    validate_event(event)
    if previous is not None:
        validate_event(previous)
    if as_of.utcoffset() is None:
        raise ValueError("Evaluation time must include a UTC offset.")
    if max_age <= timedelta():
        raise ValueError("Maximum evidence age must be positive.")

    sensor = _branch_result(event.get("sensor"), _sensor_rule, as_of, max_age)
    vision = _branch_result(event.get("vision"), _vision_rule, as_of, max_age)
    statuses = [branch["status"] for branch in (sensor, vision) if branch["status"] is not None]
    status = max(statuses, key=INSPECTION_LEVEL.__getitem__, default="insufficient_data")
    reasons = [
        branch["reason"] or f"{name}_{branch['availability']}"
        for name, branch in (("sensor", sensor), ("vision", vision))
    ]

    previous_sensor = None
    if previous is not None and _sensor_warning_repeated(event, previous, sensor, as_of, max_age):
        previous_sensor = previous["sensor"]
        status = "priority_inspection"
        reasons.append("sensor_warning_repeated")
    elif (
        sensor["status"] == "inspect" and vision["status"] == "review"
        and event.get("run_id") is not None and event.get("pass_id") is not None
    ):
        status = "priority_inspection"
        reasons.append("sensor_and_vision_concern_in_same_pass")

    return {
        "schema_version": 1,
        "policy_version": 1,
        "origin": event["origin"],
        "run_id": event.get("run_id"),
        "joint_id": event.get("joint_id"),
        "pass_id": event.get("pass_id"),
        "evaluated_at": as_of.isoformat(),
        "max_age_seconds": max_age.total_seconds(),
        "status": status,
        "data_status": ("unavailable", "degraded", "complete")[len(statuses)],
        "reasons": reasons,
        "previous_sensor": previous_sensor,
        "sensor": sensor,
        "vision": vision,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path, help="Version 1 evidence event JSON.")
    parser.add_argument("--at", required=True, help="Evaluation time with a UTC offset.")
    parser.add_argument("--previous", type=Path, help="Previous evidence event JSON.")
    parser.add_argument("--max-age-seconds", type=float, default=DEFAULT_MAX_AGE.total_seconds())
    args = parser.parse_args(argv)
    try:
        event = json.loads(args.event.read_text(encoding="utf-8"))
        previous = json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else None
        if args.previous and previous is None:
            raise ValueError("The previous evidence event must be an object.")
        result = evaluate_event(
            event, previous=previous, as_of=parse_capture_time(args.at),
            max_age=timedelta(seconds=args.max_age_seconds),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
