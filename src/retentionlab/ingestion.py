"""Ingestion: validate, dedupe, and model raw events.

Guarantees:
- Schema validation per event; bad rows are rejected with a counted reason,
  never silently dropped or silently accepted.
- Idempotent: re-ingesting the same stream inserts nothing twice
  (event_id primary key + INSERT OR IGNORE), so pipeline reruns are safe.
- Late / out-of-order events are accepted (event time, not arrival time,
  drives every metric) but flagged `is_late` when they arrive >48h after
  they occurred, so data-quality can be monitored.
- The `users` dimension (cohort week, variant, activation) is rebuilt from
  events after each ingest, so it can never drift from the fact table.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .generator import EVENT_TYPES

LATE_THRESHOLD = timedelta(hours=48)


@dataclass
class IngestReport:
    received: int = 0
    inserted: int = 0
    duplicates: int = 0
    late: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        rejected = sum(self.rejected.values())
        return (f"received={self.received} inserted={self.inserted} "
                f"duplicates={self.duplicates} late={self.late} "
                f"rejected={rejected} {self.rejected if rejected else ''}").strip()


def _validate(event: dict) -> str | None:
    """Return a rejection reason, or None if the event is well-formed."""
    for key in ("event_id", "user_id", "event_type", "occurred_at"):
        if not event.get(key):
            return f"missing_{key}"
    # Every text field is interpolated into a TEXT column: a list or dict
    # would raise at executemany and take the whole batch down with it, and
    # an int would be silently coerced to text. Require strings explicitly.
    for key in ("event_id", "user_id", "session_id"):
        value = event.get(key)
        if value is not None and not isinstance(value, str):
            return f"bad_{key}"
    if event["event_type"] not in EVENT_TYPES:
        return "unknown_event_type"
    try:
        occurred = datetime.fromisoformat(event["occurred_at"])
    except (ValueError, TypeError):
        return "bad_timestamp"
    if occurred.tzinfo is None:
        return "naive_timestamp"
    amount = event.get("amount_cents")
    if event["event_type"] == "purchase":
        # bool is an int subclass: True would be stored as a $0.01 purchase.
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            return "bad_amount"
    elif amount is not None:
        return "amount_on_non_purchase"
    if event.get("variant") not in (None, "A", "B"):
        return "bad_variant"
    return None


def ingest(conn: sqlite3.Connection, events: list[dict],
           ingested_at: datetime | None = None) -> IngestReport:
    ingested_at = ingested_at or datetime.now(timezone.utc)
    if ingested_at.tzinfo is None:
        raise ValueError("ingested_at must be timezone-aware")
    report = IngestReport(received=len(events))
    rows = []
    for event in events:
        if not isinstance(event, dict):
            report.rejected["not_an_object"] = \
                report.rejected.get("not_an_object", 0) + 1
            continue
        reason = _validate(event)
        if reason:
            report.rejected[reason] = report.rejected.get(reason, 0) + 1
            continue
        occurred = datetime.fromisoformat(event["occurred_at"])
        arrived = ingested_at
        if event.get("ingested_at"):
            try:
                arrived = datetime.fromisoformat(event["ingested_at"])
            except (ValueError, TypeError):
                report.rejected["bad_ingested_at"] = \
                    report.rejected.get("bad_ingested_at", 0) + 1
                continue
            # A timestamp without an offset cannot be compared with the
            # aware occurred_at; reject the row, not the batch.
            if arrived.tzinfo is None:
                report.rejected["naive_ingested_at"] = \
                    report.rejected.get("naive_ingested_at", 0) + 1
                continue
        is_late = int(arrived - occurred > LATE_THRESHOLD)
        report.late += is_late
        rows.append((event["event_id"], event["user_id"], event["event_type"],
                     event["occurred_at"], event.get("session_id"),
                     event.get("amount_cents"), event.get("variant"),
                     arrived.isoformat(), is_late))
    before = conn.total_changes
    conn.executemany(
        "INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?,?,?)", rows)
    report.inserted = conn.total_changes - before
    report.duplicates = len(rows) - report.inserted
    conn.commit()
    rebuild_users(conn)
    return report


def rebuild_users(conn: sqlite3.Connection) -> None:
    """Rebuild the users dimension from signup/activate events.

    Cohort week = Monday of the signup week. SQLite has no date_trunc, so:
    date(signed_up_at, 'weekday 0', '-6 days') lands on that week's Monday
    for any weekday (verified in tests).
    """
    conn.execute("DELETE FROM users")
    conn.execute("""
        INSERT INTO users (user_id, signed_up_at, cohort_week, variant, activated_at)
        SELECT s.user_id,
               MIN(s.occurred_at),
               date(MIN(s.occurred_at), 'weekday 0', '-6 days'),
               s.variant,
               (SELECT MIN(a.occurred_at) FROM events a
                 WHERE a.user_id = s.user_id AND a.event_type = 'activate')
        FROM events s
        WHERE s.event_type = 'signup'
        GROUP BY s.user_id, s.variant
    """)
    conn.commit()
