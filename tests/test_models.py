"""Incremental model tests: hand-computed aggregates, plus the three
properties that make incremental modeling trustworthy — equivalence
with a full refresh inside the lookback window, idempotency, and the
honest failure mode outside it (a too-late event needs a full refresh).
"""

import pytest

from retentionlab.ingestion import ingest
from retentionlab.models import build_daily_activity, daily_activity
from retentionlab.store import connect


def _ev(eid, user, etype, when, session=None, amount=None):
    return {"event_id": eid, "user_id": user, "event_type": etype,
            "occurred_at": when, "session_id": session,
            "amount_cents": amount, "variant": "A",
            "ingested_at": when}


# Hand-computed:
#  2026-09-07: u1 signup, u1 session s1, u2 session s2
#              -> active 2, sessions 2, events 3, purchases 0, revenue 0
#  2026-09-08: u1 purchase $10, u2 session s3
#              -> active 2, sessions 1, events 2, purchases 1, revenue 1000
FIXTURE = [
    _ev("e1", "u1", "signup", "2026-09-07T09:00:00+00:00"),
    _ev("e2", "u1", "session", "2026-09-07T10:00:00+00:00", session="s1"),
    _ev("e3", "u2", "session", "2026-09-07T11:00:00+00:00", session="s2"),
    _ev("e4", "u1", "purchase", "2026-09-08T09:00:00+00:00", amount=1000),
    _ev("e5", "u2", "session", "2026-09-08T10:00:00+00:00", session="s3"),
]

EXPECTED = [
    {"day": "2026-09-07", "active_users": 2, "sessions": 2, "events": 3,
     "purchases": 0, "revenue_cents": 0},
    {"day": "2026-09-08", "active_users": 2, "sessions": 1, "events": 2,
     "purchases": 1, "revenue_cents": 1000},
]


@pytest.fixture()
def conn():
    c = connect()
    ingest(c, FIXTURE)
    return c


def test_full_build_matches_hand_computed(conn):
    report = build_daily_activity(conn)
    assert report.mode == "full"
    assert report.rows_written == 2
    assert report.watermark_before is None
    assert report.watermark_after == "2026-09-08"
    assert daily_activity(conn) == EXPECTED


def test_incremental_matches_full_refresh_within_lookback(conn):
    build_daily_activity(conn)
    extra = [
        # A late event for an already-modeled day, inside the lookback.
        _ev("e6", "u3", "session", "2026-09-08T12:00:00+00:00",
            session="s4"),
        # A brand-new day.
        _ev("e7", "u1", "session", "2026-09-09T09:00:00+00:00",
            session="s5"),
        _ev("e8", "u1", "purchase", "2026-09-09T10:00:00+00:00",
            amount=500),
    ]
    ingest(conn, extra)
    report = build_daily_activity(conn)
    assert report.mode == "incremental"
    assert report.watermark_after == "2026-09-09"

    fresh = connect()
    ingest(fresh, FIXTURE + extra)
    build_daily_activity(fresh)
    assert daily_activity(conn) == daily_activity(fresh)
    day8 = daily_activity(conn)[1]
    assert day8["active_users"] == 3 and day8["events"] == 3


def test_incremental_is_idempotent(conn):
    build_daily_activity(conn)
    first = daily_activity(conn)
    report = build_daily_activity(conn)
    assert report.mode == "incremental"
    assert daily_activity(conn) == first == EXPECTED


def test_event_older_than_lookback_needs_full_refresh(conn):
    build_daily_activity(conn)
    # Advance the watermark well past the fixture days.
    ingest(conn, [_ev("e6", "u1", "session", "2026-09-20T09:00:00+00:00",
                      session="s9")])
    build_daily_activity(conn)
    # Now a very late event lands on 2026-09-07 — outside the 3-day
    # lookback from the 2026-09-20 watermark.
    ingest(conn, [_ev("e7", "u9", "session", "2026-09-07T12:00:00+00:00",
                      session="s10")])
    build_daily_activity(conn)
    day7 = daily_activity(conn)[0]
    assert day7["events"] == 3  # stale: the late event is not reflected
    build_daily_activity(conn, full_refresh=True)
    day7 = daily_activity(conn)[0]
    assert day7["events"] == 4 and day7["active_users"] == 3


def test_empty_store_builds_nothing():
    conn = connect()
    report = build_daily_activity(conn)
    assert report.rows_written == 0
    assert report.watermark_after is None
    assert daily_activity(conn) == []


def test_negative_lookback_rejected(conn):
    with pytest.raises(ValueError):
        build_daily_activity(conn, lookback_days=-1)
