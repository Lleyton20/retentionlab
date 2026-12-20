"""Incremental model: daily_activity, built dbt-style from the fact table.

Analytics engineers rarely rebuild a whole derived table on every run.
The standard warehouse pattern (dbt's `incremental` materialization with
an `insert_overwrite`-style merge) is:

- keep a **watermark**: the latest day the model has fully processed;
- on an incremental run, rebuild only the days from
  `watermark - lookback_days` onward, deleting those days' old rows and
  re-deriving them from the fact table;
- the lookback window is what saves the model from the classic
  incremental bug: a late-arriving event for an already-modeled day.
  Events are flagged late at >48h in ingestion, so the default 3-day
  lookback covers the flagged-late horizon with a day to spare.

Honest limits, stated up front:

- An event that arrives *after* the lookback window has passed its day
  is NOT picked up by an incremental run. Only a full refresh
  (`full_refresh=True`) corrects it. That is the real tradeoff of
  incremental modeling — cheaper runs in exchange for a bounded
  staleness window — and the tests pin it down rather than hiding it.
- Rebuilding a day is deterministic: the same fact table always yields
  the same rows, so an incremental run over unchanged data changes
  nothing (idempotent, like ingestion).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

MODEL_NAME = "daily_activity"
DEFAULT_LOOKBACK_DAYS = 3

MODEL_SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_activity (
    day            TEXT PRIMARY KEY,     -- YYYY-MM-DD (UTC event date)
    active_users   INTEGER NOT NULL,     -- distinct users with any event
    sessions       INTEGER NOT NULL,     -- distinct session ids
    events         INTEGER NOT NULL,     -- all events that day
    purchases      INTEGER NOT NULL,     -- purchase events
    revenue_cents  INTEGER NOT NULL      -- sum of purchase amounts
);
CREATE TABLE IF NOT EXISTS model_state (
    model          TEXT PRIMARY KEY,
    watermark_day  TEXT,                 -- latest day fully modeled
    updated_at     TEXT NOT NULL
);
"""

_AGGREGATE = """
    SELECT date(occurred_at) AS day,
           COUNT(DISTINCT user_id) AS active_users,
           COUNT(DISTINCT session_id) AS sessions,
           COUNT(*) AS events,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END)
               AS purchases,
           COALESCE(SUM(CASE WHEN event_type = 'purchase'
                             THEN amount_cents ELSE 0 END), 0)
               AS revenue_cents
    FROM events
"""


@dataclass
class ModelReport:
    model: str
    mode: str                    # "full" or "incremental"
    days_rebuilt: int
    rows_written: int
    watermark_before: str | None
    watermark_after: str | None

    def summary(self) -> str:
        return (f"model={self.model} mode={self.mode} "
                f"days_rebuilt={self.days_rebuilt} "
                f"rows_written={self.rows_written} "
                f"watermark={self.watermark_before} -> {self.watermark_after}")


def ensure_model_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(MODEL_SCHEMA)
    conn.commit()


def _watermark(conn: sqlite3.Connection) -> str | None:
    row = conn.execute(
        "SELECT watermark_day FROM model_state WHERE model = ?",
        (MODEL_NAME,)).fetchone()
    return row[0] if row else None


def _rebuild_range(conn: sqlite3.Connection,
                   first_day: str | None) -> tuple[int, int]:
    """Delete modeled days >= first_day (all days when None) and re-derive
    them from the fact table. Returns (days_rebuilt, rows_written)."""
    if first_day is None:
        days = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT date(occurred_at) "
            "FROM events)").fetchone()[0]
        conn.execute("DELETE FROM daily_activity")
        cursor = conn.execute(
            f"INSERT INTO daily_activity {_AGGREGATE} "
            "GROUP BY date(occurred_at)")
    else:
        days = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT date(occurred_at) "
            "FROM events WHERE date(occurred_at) >= ?)",
            (first_day,)).fetchone()[0]
        conn.execute("DELETE FROM daily_activity WHERE day >= ?",
                     (first_day,))
        cursor = conn.execute(
            f"INSERT INTO daily_activity {_AGGREGATE} "
            "WHERE date(occurred_at) >= ? GROUP BY date(occurred_at)",
            (first_day,))
    return days, cursor.rowcount


def build_daily_activity(conn: sqlite3.Connection,
                         full_refresh: bool = False,
                         lookback_days: int = DEFAULT_LOOKBACK_DAYS,
                         now: datetime | None = None) -> ModelReport:
    """Build (or incrementally update) the daily_activity model.

    Incremental runs rebuild from `watermark - lookback_days`; a first
    run, an empty fact table, or `full_refresh=True` rebuilds everything.
    """
    if lookback_days < 0:
        raise ValueError("lookback_days must be >= 0")
    ensure_model_tables(conn)
    before = _watermark(conn)
    latest = conn.execute(
        "SELECT MAX(date(occurred_at)) FROM events").fetchone()[0]

    if full_refresh or before is None or latest is None:
        mode = "full"
        days, written = _rebuild_range(conn, None)
    else:
        mode = "incremental"
        first_day = conn.execute(
            "SELECT date(?, '-' || ? || ' days')",
            (before, lookback_days)).fetchone()[0]
        days, written = _rebuild_range(conn, first_day)

    after = latest
    conn.execute(
        "INSERT INTO model_state (model, watermark_day, updated_at) "
        "VALUES (?, ?, ?) ON CONFLICT(model) DO UPDATE SET "
        "watermark_day = excluded.watermark_day, "
        "updated_at = excluded.updated_at",
        (MODEL_NAME, after,
         (now or datetime.now(timezone.utc)).isoformat()))
    conn.commit()
    return ModelReport(model=MODEL_NAME, mode=mode, days_rebuilt=days,
                       rows_written=written, watermark_before=before,
                       watermark_after=after)


def daily_activity(conn: sqlite3.Connection) -> list[dict]:
    """Read the modeled table (empty until the model has been built)."""
    ensure_model_tables(conn)
    return [dict(row) for row in conn.execute(
        "SELECT day, active_users, sessions, events, purchases, "
        "revenue_cents FROM daily_activity ORDER BY day")]
