import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.inspection_replay import replay
from scripts.inspection_store import read_events, save_events


def record(pass_id, time, *, modality="sensor", offset=0, dataset="rig-one"):
    return {
        "modality": modality, "origin": "synthetic", "dataset_id": dataset,
        "run_id": "run-1", "pass_id": pass_id, "joint_id": "joint-1",
        "source_id": modality, "model_version": "fixture-v1",
        "captured_at": f"2026-01-01T00:00:{time}Z",
        "clock_provenance": {
            "clock_mode": "offset_corrected" if offset else "shared_clock",
            "clock_domain": "rig", "offset_ms": offset,
        },
        "quality": "valid", "evidence_ref": f"sample:{pass_id}:{modality}",
        "evidence": {"kind": "vibration_anomaly", "score": 0.9}
        if modality == "sensor" else {"detections": []},
    }


def test_replay_aligns_clocks_and_keeps_provenance():
    records = [
        record("later", "05"),
        record("first", "02", modality="vision"),
        record("first", "12", offset=-10000),
        {"bad": "record"},
        record("separate", "06", dataset="rig-two"),
    ]
    output = replay(records)
    first, later, separate = output["events"]
    assert [e["pass_id"] for e in output["events"]] == ["first", "later", "separate"]
    assert [e["data_status"] for e in output["events"]] == ["complete", "degraded", "degraded"]
    reading = first["sensor"]["reading"]
    assert reading["captured_at"].endswith("12Z")
    assert reading["evidence_ref"] == "sample:first:sensor"
    assert later["status"] == "priority_inspection"
    assert "sensor_warning_repeated" in later["reasons"]
    assert separate["status"] == "inspect"
    assert output["rejected"][0]["reason"] == "malformed_record"
    assert replay(list(reversed(records)))["events"] == output["events"]


def test_invalid_branch_evidence_is_reported_without_losing_other_passes():
    bad = record("bad", "01")
    bad["evidence"]["score"] = 2
    output = replay([bad, record("good", "02")])
    assert [e["pass_id"] for e in output["events"]] == ["good"]
    assert output["rejected"][0]["reason"] == "invalid_evidence"


def test_cli_storage_survives_restart_and_retry(tmp_path):
    database = tmp_path / "state" / "inspection.sqlite"
    source = tmp_path / "records.json"
    source.write_text(json.dumps([record("second", "02"), record("first", "01")]), encoding="utf-8")

    def cli(*args):
        return json.loads(subprocess.check_output(
            [sys.executable, "-m", "scripts.inspection_replay", *map(str, args)], text=True
        ))

    first = cli("run", source, "--database", database)
    assert first["storage"] == {"inserted": 2, "unchanged": 0}
    assert cli("run", source, "--database", database)["storage"] == {"inserted": 0, "unchanged": 2}
    assert cli("read", database)["events"] == first["events"]


def test_conflicting_retry_rolls_back_entire_batch(tmp_path):
    db = tmp_path / "inspection.sqlite"
    existing = replay([record("existing", "02")])["events"][0]
    extra = replay([record("extra", "01")])["events"][0]
    save_events(db, [existing])
    with pytest.raises(ValueError, match="differs"):
        save_events(db, [extra, {**existing, "status": "no_alert"}])
    assert read_events(db) == [existing]


def test_clock_mismatch_is_audited_even_when_the_captures_are_far_apart():
    camera = record("pass", "10", modality="vision")
    camera["clock_provenance"]["clock_domain"] = "unrelated-clock"
    output = replay([record("pass", "00"), camera])
    assert output["events"] == []
    assert [item["reason"] for item in output["rejected"]] == ["mismatched_clock_domain"]
