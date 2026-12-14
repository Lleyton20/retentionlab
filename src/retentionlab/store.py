"""SQLite event store.

One fact table (`events`) plus a derived `users` dimension built at ingest
time — the small end of the star-schema pattern analytics engineers use in
warehouses: immutable events in, modeled tables out. SQLite keeps the whole
project runnable with zero infrastructure; every query in analytics.py is
plain SQL that ports to Postgres/DuckDB with minor date-function changes.
"""

from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id     TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    occurred_at  TEXT NOT NULL,          -- ISO-8601 UTC
    session_id   TEXT,
    amount_cents INTEGER,
    variant      TEXT,
    ingested_at  TEXT NOT NULL,
    is_late      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_user_time ON events(user_id, occurred_at);
CREATE INDEX IF NOT EXISTS idx_events_type_time ON events(event_type, occurred_at);

CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    signed_up_at TEXT NOT NULL,
    cohort_week  TEXT NOT NULL,          -- Monday of signup week, YYYY-MM-DD
    variant      TEXT,
    activated_at TEXT
);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    # check_same_thread=False: the API serves from worker threads; access is
    # read-only after seeding, and SQLite serialises writes internally.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn
