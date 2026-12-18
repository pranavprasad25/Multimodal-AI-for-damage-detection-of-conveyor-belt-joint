import hashlib
import json

from scripts import verify_beltcrack_archives as archives


def test_reports_all_missing_volumes(tmp_path, capsys):
    assert archives.main([str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert len(report["volumes"]) == 8
    assert all(row["status"] == "missing" for row in report["volumes"])


def test_size_and_checksum_are_both_required(tmp_path, monkeypatch):
    payload = b"fixture"
    digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    monkeypatch.setattr(archives, "VOLUMES", [(len(payload), digest)])
    path = tmp_path / "BeltCrack14ks.part01.rar"
    path.write_bytes(payload[:-1])
    assert archives.verify_volumes(tmp_path)["volumes"][0]["status"] == "size_mismatch"
    path.write_bytes(payload.upper())
    assert archives.verify_volumes(tmp_path)["volumes"][0]["status"] == "checksum_mismatch"
    path.write_bytes(payload)
    result = archives.verify_volumes(tmp_path)
    assert result["verified"]
    assert result["volumes"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
