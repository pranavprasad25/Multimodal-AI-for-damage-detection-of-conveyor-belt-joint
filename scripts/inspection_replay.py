"""Replay synchronized inspection evidence and optionally save the results."""

import argparse
import hashlib
import json
import math
import sqlite3
from datetime import timedelta
from pathlib import Path

from scripts.fuse_inspection import DEFAULT_MAX_AGE, evaluate_event
from scripts.inspection_evidence import parse_capture_time
from scripts.inspection_store import read_events, save_events
from scripts.replay_sync import DEFAULT_TOLERANCE_MS, match_replay_records


def replay(records, *, tolerance_ms=DEFAULT_TOLERANCE_MS, max_age=DEFAULT_MAX_AGE):
    if not isinstance(records, list):
        raise ValueError("Replay input must be an array of branch records.")
    if max_age <= timedelta():
        raise ValueError("Maximum evidence age must be positive.")

    matched = match_replay_records(records, tolerance_ms=tolerance_ms)
    pending = []
    for event in matched["events"]:
        sync = event["sync"]
        identity = (event["origin"], sync["dataset_id"], event["run_id"], event["pass_id"])
        as_of = max(
            parse_capture_time(branch["aligned_at"])
            for name in ("sensor", "vision") if (branch := event[name]) is not None
        )
        pending.append((as_of, identity, event))

    events = []
    previous_by_joint = {}
    rejected = list(matched["rejected"])
    for as_of, identity, event in sorted(pending, key=lambda item: item[:2]):
        history_key = (*identity[:3], event["sync"]["clock_domain"], event["joint_id"])
        try:
            result = evaluate_event(
                event, as_of=as_of, previous=previous_by_joint.get(history_key), max_age=max_age
            )
        except ValueError as error:
            rejected.append({
                "reason": "invalid_evidence", "origin": identity[0], "dataset_id": identity[1],
                "run_id": identity[2], "pass_id": identity[3], "detail": str(error),
            })
            continue
        previous_by_joint[history_key] = event
        identity_json = json.dumps([result["schema_version"], result["policy_version"], *identity])
        result.update(
            event_id=hashlib.sha256(identity_json.encode("utf-8")).hexdigest(),
            evaluated_at=as_of.isoformat(timespec="microseconds"),
            sync=event["sync"],
        )
        events.append(result)
    events.sort(key=lambda event: (event["evaluated_at"], event["event_id"]))
    return {
        "schema_version": 1,
        "summary": {**matched["summary"], "evaluated_events": len(events), "rejected_count": len(rejected)},
        "events": events,
        "rejected": rejected,
    }


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number {value} is not supported.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Replay a JSON array of branch records.")
    run.add_argument("input", type=Path)
    run.add_argument("--database", type=Path)
    run.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS)
    run.add_argument("--max-age-seconds", type=float, default=DEFAULT_MAX_AGE.total_seconds())
    read = commands.add_parser("read", help="Read stored events in chronological order.")
    read.add_argument("database", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "read":
            result = {"schema_version": 1, "events": read_events(args.database)}
        else:
            if not math.isfinite(args.max_age_seconds):
                raise ValueError("Maximum evidence age must be finite.")
            records = json.loads(args.input.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant)
            result = replay(
                records, tolerance_ms=args.tolerance_ms, max_age=timedelta(seconds=args.max_age_seconds)
            )
            if args.database is not None:
                result["storage"] = save_events(args.database, result["events"])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
