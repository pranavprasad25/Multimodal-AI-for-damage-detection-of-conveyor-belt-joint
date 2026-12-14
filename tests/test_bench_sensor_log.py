import json
from pathlib import Path

import pytest

from scripts.bench_sensor_log import audit


@pytest.fixture
def capture():
    return json.loads((Path(__file__).parent / "fixtures/bench_sensor_log.json").read_text())


def test_reference_alignment_and_capture_audit(capture):
    result = audit(capture)
    assert result["capture"] == capture
    assert result["sensor_offset_ms"] == 20
    assert result["reference_residual_ms"] == {"pulse-start": 0, "pulse-end": 2}
    assert result["sequence_gaps"] == [{"first": 12, "last": 12, "count": 1}]
    assert result["dropped_samples"] == 1
    assert result["invalid_sequences"] == [14]
    assert result["unmatched_passes"] == ["pass-3", "pass-4"]
    first, second, third, fourth = result["passes"]
    assert first["status"] == second["status"] == "paired"
    assert (first["delta_ms"], second["delta_ms"]) == (4, 12)
    assert first["anchor_sequence"] == 11
    assert first["window_sequences"] == [10, 11]
    assert first["records"][0]["captured_at"] == capture["samples"][1]["captured_at"]
    assert first["records"][1]["evidence_ref"] == capture["frames"][0]["frame_ref"]
    assert third["status"] == "unmatched_sensor_only"
    assert fourth["status"] == "unmatched_vision_only"


def test_documented_offset_and_rejected_pairs(capture):
    capture["clock"] = {"clock_domain": "camera", "offset_ms": 20, "offset_source": "device calibration"}
    capture["frames"][0]["joint_id"] = "different-joint"
    result = audit(capture, tolerance_ms=8)
    assert result["reference_residual_ms"] == {}
    assert [row["rejections"][0]["reason"] for row in result["passes"][:2]] == ["cross_joint", "out_of_tolerance"]
    assert len(result["unmatched_passes"]) == 4


def test_missing_reading_is_visible(capture):
    capture["samples"][0]["values"] = {}
    assert audit(capture)["invalid_sequences"] == [10, 14]


@pytest.mark.parametrize("mutation, message", [
    (lambda c: c["samples"][1].update(sequence=10), "sequence"),
    (lambda c: c["frames"].append(c["frames"][0]), "reference frame"),
    (lambda c: c["clock"].update(references=[]), "reference or a documented offset"),
    (lambda c: c["clock"].update(offset_ms=0), "offset_source"),
    (lambda c: c["samples"][1].update(captured_at="missing"), "timestamp"),
    (lambda c: c["samples"][1].update(joint_id="other"), "conflicting joint"),
])
def test_ambiguous_or_incomplete_logs(capture, mutation, message):
    mutation(capture)
    with pytest.raises(ValueError, match=message):
        audit(capture)
