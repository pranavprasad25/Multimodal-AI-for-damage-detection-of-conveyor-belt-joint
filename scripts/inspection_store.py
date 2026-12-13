"""Transactional storage for versioned offline inspection events."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path


def save_events(database: Path, events: list[dict]) -> dict:
    """Insert one replay atomically. Identical retries reuse the existing rows."""
    database.parent.mkdir(parents=True, exist_ok=True)
    inserted = 0
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS inspection_events (
                event_id TEXT PRIMARY KEY,
                evaluated_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS inspection_events_time
            ON inspection_events (evaluated_at, event_id)
        """)
        for event in events:
            payload = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
            event_id = event["event_id"]
            cursor = connection.execute(
                "INSERT INTO inspection_events VALUES (?, ?, ?) ON CONFLICT(event_id) DO NOTHING",
                (event_id, event["evaluated_at"], payload),
            )
            if cursor.rowcount:
                inserted += 1
            else:
                (existing,) = connection.execute(
                    "SELECT payload FROM inspection_events WHERE event_id = ?", (event_id,)
                ).fetchone()
                if existing != payload:
                    raise ValueError(f"Stored event {event_id} differs from this replay.")
    return {"inserted": inserted, "unchanged": len(events) - inserted}


def read_events(database: Path) -> list[dict]:
    """Read a snapshot in chronological order, including stable tie ordering."""
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute(
            "SELECT payload FROM inspection_events ORDER BY evaluated_at, event_id"
        )
        return [json.loads(payload) for (payload,) in rows]
