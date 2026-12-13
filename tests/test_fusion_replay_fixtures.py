"""Exercise the T24 replay matcher and T25 fusion rules with synthetic inputs."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts.fuse_inspection import evaluate_event
from scripts.replay_sync import match_replay_records


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "fusion_replay_cases.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES = FIXTURE["cases"]
BRANCHES = ("sensor", "vision")
TIME_ORIGIN = datetime.fromisoformat(FIXTURE["time_origin"])


def fixture_time(milliseconds):
    return TIME_ORIGIN + timedelta(milliseconds=milliseconds)


def test_suite_contains_unique_synthetic_runs_for_the_required_scenarios():
    assert FIXTURE["origin"] == "synthetic"
    case_ids = {case["id"] for case in CASES}
    assert len(case_ids) == len(CASES)
    assert {
        "normal",
        "sensor_only_change",
        "camera_only_damage",
        "weak_signals",
        "conflicting_signals",
        "repeated_sensor_warnings",
        "stale_camera_with_current_sensor_warning",
        "stale_sensor_with_current_healthy_camera",
        "missing_camera_with_sensor_warning",
        "missing_sensor_with_camera_damage",
        "both_branches_missing",
    } <= case_ids


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_replay_fixture_matches_and_fuses_each_pass(case):
    assert case["reason"].strip()
    passes = case["passes"]
    assert passes
    assert len({record["pass_id"] for record in passes}) == len(passes)
    evaluation_times = [record["evaluate_at_ms"] for record in passes]
    assert evaluation_times == sorted(set(evaluation_times))

    run_fields = {
        "origin": FIXTURE["origin"],
        "run_id": case["id"],
        "joint_id": "synthetic-joint",
    }
    raw_by_pass = {}
    for record in passes:
        pass_id = record["pass_id"]
        raw_by_pass[pass_id] = {}
        for branch in BRANCHES:
            sample = record[branch]
            if sample is None:
                continue
            raw_by_pass[pass_id][branch] = {
                **run_fields,
                "dataset_id": "t26-synthetic",
                "pass_id": pass_id,
                "modality": branch,
                "source_id": f"synthetic-{branch}",
                "model_version": "fixture-v2",
                "captured_at": fixture_time(sample["captured_at_ms"]).isoformat(),
                "clock_provenance": {
                    "clock_mode": "shared_clock",
                    "clock_domain": "t26-synthetic-clock",
                    "offset_ms": 0,
                },
                "quality": "valid",
                "evidence": sample["evidence"],
            }

    records = [raw for branches in raw_by_pass.values() for raw in branches.values()]
    replay = match_replay_records(records, tolerance_ms=FIXTURE["tolerance_ms"])
    assert replay["rejected"] == []
    events = {event["pass_id"]: event for event in replay["events"]}
    assert len(events) == len(replay["events"])
    assert events.keys() == {
        record["pass_id"] for record in passes if record["expected"]["sync_status"] is not None
    }

    previous = None
    for record in passes:
        pass_id = record["pass_id"]
        expected = record["expected"]
        event = events.get(pass_id)
        if event is None:
            # A scheduled pass with zero input records has no T24 event.
            # Supply its reference identity to exercise the T25 abstention.
            assert raw_by_pass[pass_id] == {}
            event = {"schema_version": 1, **run_fields, "pass_id": pass_id, "sensor": None, "vision": None}
        else:
            assert event["sync"]["status"] == expected["sync_status"]
            assert event["sync"]["dataset_id"] == "t26-synthetic"
            assert {key: event[key] for key in run_fields} == run_fields

        result = evaluate_event(
            event,
            as_of=fixture_time(record["evaluate_at_ms"]),
            previous=previous,
            max_age=timedelta(seconds=FIXTURE["max_age_seconds"]),
        )
        assert {key: result[key] for key in (*run_fields, "pass_id")} == {
            **run_fields, "pass_id": pass_id,
        }
        assert result["status"] == expected["status"]
        assert result["data_status"] == expected["data_status"]
        assert result["reasons"] == expected["reasons"]

        for branch in BRANCHES:
            raw = raw_by_pass[pass_id].get(branch)
            output = result[branch]
            if raw is None:
                assert event[branch] is None
                assert output["availability"] == "missing"
                assert output["reading"] is None
                assert output["status"] is None
                continue

            assert output["reading"] == event[branch]
            assert output["reading"]["evidence"] == raw["evidence"]
            assert output["reading"]["source_id"] == raw["source_id"]
            assert output["reading"]["model_version"] == raw["model_version"]
            assert datetime.fromisoformat(output["reading"]["captured_at"]) == datetime.fromisoformat(
                raw["captured_at"]
            )
            if expected.get("stale_branch") == branch:
                assert output["availability"] == "stale"
                assert output["status"] is None
            else:
                assert output["availability"] == "available"
                assert output["status"] is not None

        previous_pass = expected.get("previous_sensor_pass")
        assert result["previous_sensor"] == (events[previous_pass]["sensor"] if previous_pass else None)
        previous = event
