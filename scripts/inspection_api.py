"""Local HTTP interface to the inspection replay, sensor model and saved runs."""

import argparse
import hashlib
import io
import json
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from scripts.evaluate_sensor import RELEASE_SHA256
from scripts.inspection_replay import _reject_constant, replay
from scripts.inspection_store import read_events, save_events
from scripts.sensor_model import DEFAULT_MODEL, FEATURE_COLUMNS, predict_evidence


DASHBOARD_DIR = Path(__file__).with_name("operator_dashboard")
DASHBOARD_ASSETS = {
    "/": (DASHBOARD_DIR / "index.html", "text/html; charset=utf-8"),
    "/dashboard/style.css": (DASHBOARD_DIR / "style.css", "text/css; charset=utf-8"),
    "/dashboard/dashboard.js": (DASHBOARD_DIR / "dashboard.js", "text/javascript; charset=utf-8"),
    "/dashboard/demo.json": (
        DASHBOARD_DIR.parents[1] / "tests/fixtures/replay_sync/dashboard_demo.json",
        "application/json",
    ),
}


class ApiError(ValueError):
    def __init__(self, status, message, details=None):
        super().__init__(message)
        self.status = status
        self.details = details


def submit(database, model, records):
    if not isinstance(records, list) or not records:
        raise ApiError(422, "Send a nonempty JSON array of replay records.")
    prepared = []
    for index, record in enumerate(records):
        if isinstance(record, dict) and "readings" in record:
            if (record.get("modality") != "sensor" or record.get("quality") != "valid"
                    or "evidence" in record or record.get("model_version") != "sensor-v1.0.0"):
                raise ApiError(422, f"Record {index}: readings require a valid sensor-v1.0.0 sensor record without evidence.")
            readings = record["readings"]
            if (not isinstance(readings, dict) or set(readings) != set(FEATURE_COLUMNS)
                    or any(type(v) not in (int, float) for v in readings.values())):
                raise ApiError(422, f"Record {index}: supply numeric readings for {', '.join(FEATURE_COLUMNS)}.")
            try:
                weights = model.read_bytes()
            except OSError as exc:
                raise ApiError(503, "Install the released sensor-v1.0.0 checkpoint.") from exc
            if hashlib.sha256(weights).hexdigest() != RELEASE_SHA256:
                raise ApiError(503, "The checkpoint does not match the released sensor-v1.0.0 SHA-256.")
            record = record.copy()
            try:
                record["evidence"] = predict_evidence(io.BytesIO(weights), record.pop("readings"))
            except (ValueError, OverflowError) as exc:
                raise ApiError(422, f"Record {index}: {exc}") from exc
        prepared.append(record)

    result = replay(prepared)
    if result["rejected"]:
        raise ApiError(422, "Correct the rejected records and resubmit the batch.", result["rejected"])
    try:
        result["storage"] = save_events(database, result["events"])
    except ValueError as exc:
        raise ApiError(409, str(exc)) from exc
    return result


def run_key(event):
    identity = [event["origin"], event["sync"]["dataset_id"], event["run_id"]]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def group_rows(events, field):
    groups = {}
    for event in events:
        key = run_key(event) if field == "run_key" else event[field]
        row = groups.setdefault(key, {field: key, "pass_count": 0})
        if field == "run_key":
            row.update(origin=event["origin"], dataset_id=event["sync"]["dataset_id"], run_id=event["run_id"])
        row.update(latest_event_id=event["event_id"], latest_evaluated_at=event["evaluated_at"])
        row["pass_count"] += 1
    return list(groups.values())


def event_page(events, query):
    if set(query) - {"joint", "unknown_joint", "status", "after", "limit"}:
        raise ApiError(400, "Unsupported event filter.")
    if "unknown_joint" in query and ("joint" in query or query["unknown_joint"] != "true"):
        raise ApiError(400, "Use joint=<id> or unknown_joint=true.")
    try:
        limit = int(query.get("limit", 100))
    except ValueError:
        limit = 0
    if not 1 <= limit <= 500:
        raise ApiError(400, "limit must be an integer from 1 to 500.")
    if "after" in query:
        for index, event in enumerate(events):
            if event["event_id"] == query["after"]:
                events = events[index + 1:]
                break
        else:
            raise ApiError(400, "after must identify an event in this run.")
    events = [e for e in events if ("joint" not in query or e["joint_id"] == query["joint"])
              and ("unknown_joint" not in query or e["joint_id"] is None)
              and ("status" not in query or e["status"] == query["status"])]
    return {"events": events[:limit], "next_cursor": events[limit - 1]["event_id"] if len(events) > limit else None}


def vision_image(root, event):
    reading = event["vision"]["reading"] or {}
    ref = reading.get("evidence_ref")
    if ref:
        relative = Path(ref)
        if not relative.is_absolute() and relative.parts and relative.parts[0] == root.name:
            path = (root.parent / relative).resolve()
            types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
            if path.is_relative_to(root) and path.suffix.lower() in types and path.is_file():
                return types[path.suffix.lower()], path.read_bytes()
    raise ApiError(404, "No saved image is available for this event.")


def make_server(database, model, evidence_root, port):
    save_events(database, [])
    root = evidence_root.resolve()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status, payload, content_type="application/json"):
            body = json.dumps(payload, allow_nan=False).encode() if content_type == "application/json" else payload
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def dispatch(self):
            parts = urlsplit(self.path)
            route = parts.path.strip("/").split("/")
            if self.command == "POST":
                if route != ["api", "samples"]:
                    raise ApiError(404, "Unknown endpoint.")
                if self.headers.get_content_type() != "application/json":
                    raise ApiError(415, "Send Content-Type application/json.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ApiError(413, "Send a nonempty JSON body of at most 2000000 bytes.")
                records = json.loads(self.rfile.read(length), parse_constant=_reject_constant)
                result = submit(database, model, records)
                self.send_data(201 if result["storage"]["inserted"] else 200, result)
                return

            if parts.path in DASHBOARD_ASSETS:
                path, content_type = DASHBOARD_ASSETS[parts.path]
                payload = path.read_bytes()
                if content_type == "application/json":
                    payload = json.loads(payload)
                self.send_data(200, payload, content_type)
                return

            events = read_events(database)
            if route == ["api", "runs"]:
                self.send_data(200, {"runs": group_rows(events, "run_key")})
                return
            if len(route) == 4 and route[:2] == ["api", "runs"]:
                selected = [e for e in events if run_key(e) == route[2]]
                if not selected:
                    raise ApiError(404, "Unknown run key.")
                if route[3] == "joints":
                    self.send_data(200, {"joints": group_rows(selected, "joint_id")})
                    return
                if route[3] == "events":
                    query = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
                    self.send_data(200, event_page(selected, query))
                    return
            if len(route) >= 3 and route[:2] == ["api", "events"]:
                event = next((e for e in events if e["event_id"] == route[2]), None)
                if event is None:
                    raise ApiError(404, "Unknown event ID.")
                if len(route) == 3:
                    self.send_data(200, event)
                    return
                if route[3:] == ["evidence", "vision"]:
                    kind, body = vision_image(root, event)
                    self.send_data(200, body, kind)
                    return
            raise ApiError(404, "Unknown endpoint.")

        def handle_request(self):
            try:
                self.dispatch()
            except ApiError as exc:
                self.send_data(exc.status, {"error": str(exc), "details": exc.details})
            except (ValueError, OverflowError, RecursionError) as exc:
                self.send_data(400, {"error": str(exc)})
            except (sqlite3.Error, OSError):
                self.send_data(503, {"error": "Local storage is unavailable."})

        do_GET = do_POST = handle_request

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("outputs/inspection.sqlite"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--evidence-root", type=Path, default=Path("samples"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(args.database, args.model, args.evidence_root, args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
