import hashlib

import pytest

from scripts.evaluate_sensor import score, verify_split_file


def test_split_hash_accepts_platform_line_endings_and_rejects_changed_values(tmp_path):
    path = tmp_path / "test.csv"
    original = b"row,label\r\n32,misalignment\r\n"
    digest = hashlib.sha256(original).hexdigest()
    for data in (original, original.replace(b"\r\n", b"\n")):
        path.write_bytes(data)
        verify_split_file(path, digest)
    path.write_bytes(original.replace(b"misalignment", b"normal"))
    with pytest.raises(ValueError, match="differs from the split"):
        verify_split_file(path, digest)


def test_scores_distinguish_a_missed_fault_from_a_false_alarm():
    result = score(["slip", "slip", "normal"], ["normal", "slip", "normal"], ["slip", "normal"])
    assert result["confusion_matrix"] == [[1, 1], [0, 1]]
    assert result["normal_false_alarms"] == {"count": 0, "normal_rows": 1, "rate": 0.0}
    assert result["per_class"]["normal"]["precision"] == 0.5
    assert result["per_class"]["slip"]["recall"] == 0.5
