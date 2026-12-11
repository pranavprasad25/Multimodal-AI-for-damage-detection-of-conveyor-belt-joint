"""Check the T26 fixture data while the T24/T25 runtime contracts are pending."""

import json
from pathlib import Path

import pytest


FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "fusion_replay_draft.json").read_text(encoding="utf-8")
)
CASES = {case["id"]: case for case in FIXTURE["cases"]}
BRANCHES = ("sensor", "vision")


def test_fixture_has_unique_synthetic_cases_and_covers_requested_scenarios():
    assert FIXTURE["origin"] == "synthetic"
    assert len(CASES) == len(FIXTURE["cases"])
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
    } <= CASES.keys()


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_case_timing_and_expected_evidence_are_consistent(case):
    passes = case["passes"]
    assert passes
    assert case["reason"].strip()
    assert len({record["pass_id"] for record in passes}) == len(passes)
    times = [record["at_ms"] for record in passes]
    assert times == sorted(set(times))

    usable_evidence = set()
    current_branches = set()
    for record in passes:
        current_branches.clear()
        for branch in BRANCHES:
            observation = record[branch]
            if observation is None:
                continue

            assert 0 <= observation["at_ms"] <= record["at_ms"]
            assert observation["signal"] in {"normal", "weak", "strong"}
            quality = observation.get("quality", "current")
            assert quality in {"current", "stale"}
            if quality == "stale":
                assert observation["at_ms"] < record["at_ms"]
                continue

            current_branches.add(branch)
            if observation["signal"] != "normal":
                usable_evidence.add(f'{record["pass_id"]}:{branch}')

    expected = case["expected"]
    assert expected["decision"] in {"no_inspection", "monitor", "inspect", "insufficient_evidence"}
    assert expected["availability"] == ("complete" if len(current_branches) == 2 else "degraded")
    retained = expected["retained_evidence"]
    assert len(set(retained)) == len(retained)
    assert set(retained) <= usable_evidence


@pytest.mark.parametrize(
    ("case_id", "available", "missing"),
    [
        ("missing_camera_with_sensor_warning", "sensor", "vision"),
        ("missing_sensor_with_camera_damage", "vision", "sensor"),
    ],
)
def test_missing_branch_cases_require_retaining_the_available_warning(case_id, available, missing):
    case = CASES[case_id]
    record = case["passes"][-1]
    assert record[missing] is None
    assert record[available]["signal"] == "strong"
    assert record[available].get("quality", "current") == "current"
    assert case["expected"] == {
        "decision": "inspect",
        "availability": "degraded",
        "retained_evidence": [f'{record["pass_id"]}:{available}'],
    }
