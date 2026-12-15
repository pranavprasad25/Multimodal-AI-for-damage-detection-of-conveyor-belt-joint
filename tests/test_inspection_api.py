import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from scripts.inspection_api import make_server
from scripts.sensor_model import DEFAULT_MODEL


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def records():
    return json.loads((ROOT / "tests/fixtures/replay_sync/dashboard_demo.json").read_text())


@pytest.fixture
def api(tmp_path):
    def start(model=DEFAULT_MODEL):
        server = make_server(tmp_path / "events.db", model, ROOT / "samples", 0)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))

        def request(path, data=None):
            connection = HTTPConnection(*server.server_address, timeout=10)
            try:
                body = json.dumps(data) if data is not None else None
                route = path if path.startswith("/") else "/api/" + path
                connection.request("POST" if body is not None else "GET", route, body,
                                        {"Content-Type": "application/json"})
                response = connection.getresponse()
                raw = response.read()
                parsed = json.loads(raw) if response.getheader("Content-Type") == "application/json" else raw
                return response.status, parsed
            finally:
                connection.close()
        return request

    servers = []
    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join()
        server.server_close()


def test_dashboard_assets_serve_the_saved_replay_fixture(api, records):
    request = api()
    status, page = request("/")
    assert status == 200
    assert b'/dashboard/dashboard.js' in page
    assert b'/dashboard/style.css' in page
    assert request("/dashboard/dashboard.js")[0] == 200
    assert request("/dashboard/style.css")[0] == 200
    assert request("/dashboard/demo.json") == (200, records)
    assert request("/dashboard/inspection_api.py")[0] == 404


def test_saved_dashboard_and_retries(api, records):
    request = api()
    assert request("runs") == (200, {"runs": []})
    status, result = request("samples", records[::-1])
    assert status == 201
    assert result["storage"] == {"inserted": 3, "unchanged": 0}
    assert request("samples", records)[1]["storage"] == {"inserted": 0, "unchanged": 3}
    run, = request("runs")[1]["runs"]
    base = f"runs/{run['run_key']}"
    assert request(base + "/joints")[1]["joints"][0]["pass_count"] == 3
    first = request(base + "/events?joint=joint-07&limit=1")[1]
    second = request(base + "/events?after=" + first["next_cursor"])[1]
    assert first["events"] + second["events"] == result["events"]
    assert request(base + "/events?unknown_joint=true")[1]["events"] == []
    assert [e["data_status"] for e in result["events"]] == ["complete", "degraded", "unavailable"]
    image_event, missing, _ = result["events"]
    path = "events/" + image_event["event_id"]
    assert request(path) == (200, image_event)
    assert request(path + "/evidence/vision") == (200, (ROOT / "samples/belt_sample_1.png").read_bytes())
    assert request("events/" + missing["event_id"] + "/evidence/vision")[0] == 404
    records[1]["evidence_ref"] = "samples/belt_sample_2.png"
    assert request("samples", records)[0] == 409


def test_atomically_reject_bad_input(api, records):
    request = api()
    records[-1]["captured_at"] = "missing clock"
    status, result = request("samples", records)
    assert status == 422
    assert result["details"][0]["record_index"] == len(records) - 1
    assert request("runs")[1] == {"runs": []}
    assert request("samples", [])[0] == 422


def raw_sensor(record):
    del record["evidence"]
    record["readings"] = {"belt_speed_mps": 3.72, "motor_temp_c": 57.4, "motor_current_a": 248.6}
    return record


def test_raw_sample_failures(api, records, tmp_path):
    request = api(tmp_path / "missing.joblib")
    sensor = raw_sensor(records[0])
    assert request("samples", [sensor])[0] == 503
    del sensor["readings"]["motor_current_a"]
    assert request("samples", [sensor])[0] == 422
    assert request("samples", [records[1]])[1]["events"][0]["sensor"]["availability"] == "missing"


@pytest.mark.skipif(not DEFAULT_MODEL.is_file(), reason="install the released checkpoint to run locally")
def test_released_sensor_with_saved_vision(api, records):
    request = api()
    status, result = request("samples", [raw_sensor(records[0]), records[1]])
    assert status == 201
    event, = result["events"]
    assert event["sensor"]["reading"]["evidence"]["state"] == "belt_break"
    assert event["vision"]["reading"]["evidence"]["detections"] == []
    assert event["data_status"] == "complete"
