"""Exercise the exact operator replay and restart path with no installed model."""

import json
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

from scripts.inspection_api import make_server
from scripts.inspection_store import read_events


@contextmanager
def dashboard(db):
    samples = Path(__file__).resolve().parents[1] / "samples"
    with make_server(db, db.with_name("missing.joblib"), samples, 0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()

        def request(path, expected=200, payload=None):
            client = HTTPConnection(*server.server_address, timeout=10)
            try:
                if payload is None:
                    client.request("GET", path)
                else:
                    client.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
                response = client.getresponse()
                data = response.read()
                assert response.status == expected, (path, response.status, data[:180])
                return json.loads(data) if response.getheader("Content-Type") == "application/json" else data
            finally:
                client.close()
        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def test_dashboard_demo_survives_restart_without_weights(tmp_path):
    db = tmp_path / "fresh.sqlite"
    with dashboard(db) as request:
        assert request("/api/runs") == {"runs": []}
        demo = request("/dashboard/demo.json")
        first = request("/api/samples", 201, demo)
        assert first["storage"] == {"inserted": 3, "unchanged": 0}
        assert request("/api/samples", 200, demo)["storage"] == {"inserted": 0, "unchanged": 3}
        request("/api/samples", 422, [])
        sensor = dict(demo[0], run_id="raw-demo")
        sensor.pop("evidence")
        sensor["readings"] = {"belt_speed_mps": 3.72, "motor_temp_c": 57.4, "motor_current_a": 248.6}
        request("/api/samples", 503, [sensor])
        before = read_events(db)
        assert before == first["events"]

    with dashboard(db) as request:
        run, = request("/api/runs")["runs"]
        assert run["run_id"] == "dashboard-demo" and run["pass_count"] == 3
        events = request(f"/api/runs/{run['run_key']}/events")["events"]
        assert events == before
        assert [(e["pass_id"], e["data_status"]) for e in events] == [
            ("pass-001", "complete"), ("pass-002", "degraded"), ("pass-003", "unavailable")]
        complete, alert, unavailable = events
        assert complete["sensor"]["reading"]["evidence"]["state"] == "normal"
        assert request(f"/api/events/{complete['event_id']}/evidence/vision").startswith(b"\x89PNG")
        assert alert["status"] == "inspect" and alert["sensor"]["reading"]["evidence"]["score"] == 0.91
        assert alert["vision"]["availability"] == "missing"
        assert unavailable["status"] == "insufficient_data"
        assert request("/api/samples", 200, demo)["storage"]["unchanged"] == 3
        assert read_events(db) == before
