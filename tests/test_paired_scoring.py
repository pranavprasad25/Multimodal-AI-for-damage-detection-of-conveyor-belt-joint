import json
from pathlib import Path

import pytest

from scripts.capture_replay import replay_capture
from scripts.evaluate_paired import evaluate, main, records_hash
from scripts.freeze_paired_splits import freeze_paired_splits
from scripts.paired_scoring import score_run, summarize

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def inputs():
    saved = replay_capture(load("bench_sensor_log.json"), load("capture_predictions.json"))
    return load("paired_holdout.json"), saved


def decision(pid, status="no_alert", joint=None, start=None, end=None):
    return dict(pass_id=pid, status=status, joint_id=joint, scheduled_s=start, delivered_s=end,
                emission_s=end, data_status="unavailable" if status == "insufficient_data" else "degraded",
                availability={})


def example(key, passes, event, start, joint):
    return {
        "run_id": key, "operating": [[0, 3600]], "healthy": [[0, start], [start + 10, 3600]],
        "clock_mapping": {"source": "synthetic reference", "verified": True},
        "passes": [{"pass_id": pid, "at_s": t} for pid, t in passes],
        "events": [{"event_id": event, "joint_id": joint, "pass_ids": [passes[0][0]],
                    "window": [start, start + 10], "endpoint": "synthetic", "endpoint_s": start + 8}],
    }


def test_protocol_worked_example():
    a = example("A", [("P1", 101)], "E1", 100, "J1")
    b = example("B", [("P2", 205), ("P3", 299)], "E2", 200, "J2")
    traces = {
        "sensor": [decision("P1", "inspect", "J9", 101, 103), decision("P2"),
                   decision("P3", "inspect", "J2", 299, 300)],
        "vision": [decision("P1", "inspect", "J1", 101, 104),
                   decision("P2", "insufficient_data"), decision("P3")],
        "fusion": [decision("P1", "inspect", "J1", 101, 102),
                   decision("P2", "inspect", None, 205, 209), decision("P3")],
    }
    expected = {
        "sensor": (1, 0.5, 0, 0, 2, 5),
        "vision": (1, 0, 1, 1, 3, 4),
        "fusion": (2, 0, 1, 0.5, 2.5, 2.5),
    }
    for arm, rows in traces.items():
        result = summarize([score_run(a, rows[:1]), score_run(b, rows[1:])])
        assert (result["recall"]["numerator"], result["false_per_operating_hour"]["value"],
                result["joint_overall"]["numerator"], result["joint_among_matches"]["value"],
                result["latency_median_s"], result["lead_median_s"]) == expected[arm]
        assert result["recall"]["denominator"] == result["joint_overall"]["denominator"] == 2
        assert result["early_fraction"]["value"] == 0.5
        assert result["latency_coverage"]["value"] == result["lead_coverage"]["value"] == result["recall"]["value"]
        assert result["false_per_healthy_hour"]["denominator"] == pytest.approx(7180 / 3600)


def test_rearm_duplicates_abstention_and_boundary():
    run = example("A", [(str(i), 100 + i) for i in range(7)], "E", 100, "J1")
    run["events"][0]["pass_ids"] = ["0", "4", "6"]
    statuses = ["inspect", "insufficient_data", "priority_inspection", "review",
                "inspect", "no_alert", "inspect"]
    rows = [decision(str(i), state, "J1", 100 + i, 101 + i) for i, state in enumerate(statuses)]
    rows[-1]["emission_s"] = 110
    result = score_run(run, rows)
    assert [r["transition"] for r in result["trace"]] == [
        "start", "abstain", "repeat", "rearm", "start", "rearm", "start"]
    assert [r["reason"] for r in result["unmatched"]] == ["duplicate", "no_eligible_window"]
    assert result["counts"]["false_healthy"] == 1
    assert result["counts"]["false"] == 2
    assert result["counts"]["matched"] == 1


def test_zero_events_unscorable_time_and_union():
    run = example("A", [("P1", 101)], "E", 100, "J1")
    run.update(operating=[[0, 300], [200, 3600]], excluded=[[102, 104], [103, 106]], healthy=[])
    scored = score_run(run, [decision("P1", "inspect", "J1", 101, 103)])
    assert scored["counts"]["operating_s"] == 3596
    assert scored["counts"]["excluded_s"] == 4
    assert scored["counts"]["outside"] == 1
    assert scored["excluded"][0]["event_id"] == "E"
    metrics = summarize([scored])
    assert metrics["false_per_operating_hour"]["value"] == 0
    for name in ("recall", "joint_overall", "false_per_healthy_hour", "lead_coverage", "latency_coverage"):
        assert metrics[name] == {"numerator": 0, "denominator": 0, "value": None}


def test_missing_clocks_do_not_invent_timing():
    run = example("A", [("P1", 100)], "E", 100, "J1")
    run.pop("clock_mapping")
    row = decision("P1", "inspect", "J1", 110, 104)
    result = summarize([score_run(run, [row])])
    assert result["latency_median_s"] is result["lead_median_s"] is None
    assert result["counts"]["latency_unavailable"] == result["counts"]["lead_unavailable"] == 1
    row["emission_s"] = None
    with pytest.raises(ValueError, match="emission"):
        score_run(run, [row])


def test_capture_replay_three_arms_and_provenance(inputs, tmp_path):
    manifest, saved = inputs
    source, output = tmp_path / "source.json", tmp_path / "output.json"
    source.write_text(json.dumps(saved))
    main([str(FIXTURES / "paired_holdout.json"), str(source), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["config"]["checkpoints"] == manifest["checkpoints"]
    assert len(report["provenance"]["inputs"]) == 2
    assert report["provenance"]["command"][2] == "scripts.evaluate_paired"
    assert report["fusion_minus_baseline"]["vision"]["recall"] == 0.5
    for arm, data in report["runs"]["run-01"].items():
        assert [row["pass_id"] for row in data["trace"]] == [f"pass-{n}" for n in range(1, 5)]
        assert data["trace"][2]["transition"] == "abstain"
        assert data["metrics"]["recall"]["denominator"] == 2
        if arm == "vision":
            assert data["trace"][0]["availability"]["sensor"] == "masked"
            assert data["metrics"]["recall"]["value"] == 0
        else:
            assert data["metrics"]["recall"]["value"] == 0.5
    assert report["pooled"]["fusion"]["latency_median_s"] == 0.5
    assert report["pooled"]["fusion"]["lead_median_s"] == 0.25
    assert report["by_condition"]["synthetic-timing"] == report["pooled"]


def test_empty_holdout_input_keeps_reference_passes(inputs):
    manifest, _ = inputs
    manifest["runs"][0]["records_sha256"] = records_hash([])
    for data in evaluate(manifest, [])["pooled"].values():
        assert data["counts"]["abstain"] == 4
        assert data["counts"]["missed"] == 2


def test_freeze_rejects_changes_and_ambiguous_labels(inputs):
    manifest, saved = inputs
    run = manifest["runs"][0]
    records = saved["records"]
    with pytest.raises(ValueError, match="hash"):
        evaluate(manifest, records[1:])
    with pytest.raises(ValueError, match="outside frozen"):
        evaluate(manifest, [dict(records[0], run_id="training")])
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate(manifest, [dict(records[0], model_version="different")])
    run["events"].append(dict(run["events"][0], event_id="duplicate"))
    with pytest.raises(ValueError, match="Ambiguous"):
        evaluate(manifest, records)


def test_reference_joint_does_not_change_predictions(inputs):
    manifest, saved = inputs
    before = evaluate(manifest, saved["records"])
    manifest["runs"][0]["events"][0]["joint_id"] = "other"
    after = evaluate(manifest, saved["records"])
    assert after["runs"]["run-01"]["fusion"]["trace"] == before["runs"]["run-01"]["fusion"]["trace"]
    assert after["pooled"]["fusion"]["joint_overall"]["value"] == 0


def test_rejected_pair_stays_in_frozen_denominator(inputs):
    manifest, saved = inputs
    manifest["tolerance_ms"] = 1
    result = evaluate(manifest, saved["records"])["runs"]["run-01"]["fusion"]
    assert result["trace"][0]["transition"] == "abstain"
    assert result["trace"][0]["availability"] == {"sensor": "rejected", "vision": "rejected"}
    assert result["rejected"][0]["reason"] == "out_of_tolerance"
    assert result["missed"] == ["E1", "E2"]


def test_no_future_pass_or_early_emission(inputs):
    manifest, saved = inputs
    ref = manifest["runs"][0]["passes"][0]
    ref["timing"]["sensor"]["emission_s"] = 2
    with pytest.raises(ValueError, match="precedes"):
        evaluate(manifest, saved["records"])
    ref["at_s"] = 1
    with pytest.raises(ValueError, match="outside its event window"):
        evaluate(manifest, saved["records"])


def test_t38_verified_holdout_integration(inputs, tmp_path):
    manifest, saved = inputs
    full = load("t38_paired_split_manifest.json")
    full["runs"].pop()
    source = full["runs"][-1]
    source.update(run_id="run-01", independent_label="synthetic inspection targets")
    frozen = freeze_paired_splits(full)
    manifest["split_sha256"] = frozen["split_sha256"]
    manifest["runs"][0].update(specimen_id=source["specimen_id"], session_id=source["session_id"])
    paths = [tmp_path / f"{name}.json" for name in ("full", "frozen", "manifest", "saved", "report")]
    for path, value in zip(paths, (full, frozen, manifest, saved)):
        path.write_text(json.dumps(value))
    command = [str(paths[2]), str(paths[3]), "--split-manifest", str(paths[0]),
               "--frozen-split", str(paths[1]), "--output", str(paths[4])]
    main(command)
    report = json.loads(paths[4].read_text())
    assert len(report["provenance"]["inputs"]) == 4
    assert report["config"]["split_sha256"] == frozen["split_sha256"]
    with pytest.raises(ValueError, match="Supply the T38"):
        evaluate(manifest, saved["records"])
    manifest["runs"][0]["run_id"] = "syn-pair-01"
    with pytest.raises(ValueError, match="frozen T38 holdout"):
        evaluate(manifest, saved["records"], verified_split=frozen)
    full["runs"][0]["quality"] = "invalid"
    paths[0].write_text(json.dumps(full))
    with pytest.raises(SystemExit):
        main(command)
