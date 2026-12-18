"""Hand-computed fixture tests: every expected number below is derived by
hand from the fixture, not from the code under test."""

from datetime import datetime, timezone

import pytest

from retentionlab import analytics
from retentionlab.generator import generate
from retentionlab.ingestion import ingest
from retentionlab.store import connect

# Cohort week of Monday 2026-09-07. Four users sign up that week.
#  u1: activates, sessions W0 + W1 + W2, purchases $10 in W1
#  u2: activates, session W0 only
#  u3: activates, sessions W0 + W2
#  u4: never activates, no sessions
# Retention: W0 = 3/4 = 75%, W1 = 1/4 = 25%, W2 = 2/4 = 50%.
# Funnel: signup 4, activate 3 (75%), purchase 1 (25% start, 33.3% prev).
def _ev(eid, user, etype, when, variant="A", amount=None):
    return {"event_id": eid, "user_id": user, "event_type": etype,
            "occurred_at": when, "session_id": None,
            "amount_cents": amount, "variant": variant,
            "ingested_at": when}


FIXTURE = [
    _ev("e01", "u1", "signup", "2026-09-07T09:00:00+00:00"),
    _ev("e02", "u2", "signup", "2026-09-08T09:00:00+00:00"),
    _ev("e03", "u3", "signup", "2026-09-13T09:00:00+00:00"),  # Sunday
    _ev("e04", "u4", "signup", "2026-09-09T09:00:00+00:00", variant="B"),
    _ev("e05", "u1", "activate", "2026-09-07T10:00:00+00:00"),
    _ev("e06", "u2", "activate", "2026-09-08T10:00:00+00:00"),
    _ev("e07", "u3", "activate", "2026-09-13T10:00:00+00:00"),
    _ev("e08", "u1", "session", "2026-09-07T11:00:00+00:00"),
    _ev("e09", "u2", "session", "2026-09-09T11:00:00+00:00"),
    _ev("e10", "u3", "session", "2026-09-13T11:00:00+00:00"),
    _ev("e11", "u1", "session", "2026-09-15T11:00:00+00:00"),  # W1
    _ev("e12", "u1", "purchase", "2026-09-15T12:00:00+00:00", amount=1000),
    _ev("e13", "u1", "session", "2026-09-22T11:00:00+00:00"),  # W2
    _ev("e14", "u3", "session", "2026-09-23T11:00:00+00:00"),  # W2
    # Anchor event so W2 has fully elapsed (latest date 2026-09-27).
    _ev("e15", "u2", "session", "2026-09-27T11:00:00+00:00"),  # W2 too
]
# With e15, W2 retention = u1,u2,u3 = 3/4 = 75%.


@pytest.fixture()
def conn():
    c = connect()
    ingest(c, FIXTURE)
    return c


def test_cohort_week_is_monday(conn):
    weeks = {r[0] for r in conn.execute("SELECT cohort_week FROM users")}
    assert weeks == {"2026-09-07"}  # Sunday signup belongs to Monday's week


def test_cohort_retention_hand_computed(conn):
    cohorts = analytics.cohort_retention(conn, max_week=3)
    assert len(cohorts) == 1
    assert cohorts[0]["users"] == 4
    assert cohorts[0]["retention"][:3] == [75.0, 25.0, 75.0]
    assert cohorts[0]["retention"][3] is None  # not elapsed, not 0


def test_anchored_retention_hand_computed(conn):
    # Sessions by signup-relative day (latest event date 2026-09-27):
    #  u1 (signup 09-07): D0, D8, D15 · u2 (09-08): D1, D19
    #  u3 (09-13): D0, D10 · u4 (09-09): none
    anchored = analytics.anchored_retention(conn, offsets=(0, 1, 7, 14, 30))
    assert anchored["users"] == 4
    assert anchored["retention"][:4] == [50.0, 25.0, 0.0, 0.0]
    assert anchored["retained"][:4] == [2, 1, 0, 0]
    assert anchored["eligible_users"][:4] == [4, 4, 4, 4]
    # Day 30 has not elapsed for anyone: censored, not 0%.
    assert anchored["eligible_users"][4] == 0
    assert anchored["retention"][4] is None


def test_funnel_hand_computed(conn):
    steps = {s["step"]: s for s in analytics.funnel(conn)}
    assert steps["signup"]["users"] == 4
    assert steps["activate"]["users"] == 3
    assert steps["activate"]["conversion_from_previous"] == 75.0
    assert steps["purchase"]["users"] == 1
    assert steps["purchase"]["conversion_from_start"] == 25.0
    assert steps["purchase"]["conversion_from_previous"] == pytest.approx(33.3)
    assert steps["purchase"]["drop_off"] == 2


def test_revenue_hand_computed(conn):
    rev = analytics.revenue(conn)
    assert rev["total_revenue"] == 10.0
    assert rev["arpu"] == 2.5
    assert rev["arppu"] == 10.0
    assert rev["payer_conversion_pct"] == 25.0


def test_engagement_windows(conn):
    eng = analytics.engagement(conn)  # as of 2026-09-27
    assert eng["dau"] == 1          # only u2 on the last day
    assert eng["wau"] == 3          # u1, u3, u2 within trailing 7 days
    assert eng["mau"] == 3
    assert eng["stickiness"] == pytest.approx(1 / 3, abs=0.001)


def test_ingestion_dedupes_and_is_idempotent():
    c = connect()
    first = ingest(c, FIXTURE + FIXTURE[:5])  # 5 duplicates in-stream
    assert first.inserted == len(FIXTURE)
    assert first.duplicates == 5
    second = ingest(c, FIXTURE)               # full rerun inserts nothing
    assert second.inserted == 0
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == len(FIXTURE)


def test_ingestion_rejects_bad_rows_with_reasons():
    c = connect()
    bad = [
        {"event_id": "x1", "user_id": "u", "event_type": "teleport",
         "occurred_at": "2026-09-07T09:00:00+00:00"},
        {"event_id": "x2", "user_id": "u", "event_type": "purchase",
         "occurred_at": "2026-09-07T09:00:00+00:00", "amount_cents": -5},
        {"event_id": "x3", "user_id": "u", "event_type": "session",
         "occurred_at": "2026-09-07T09:00:00"},  # naive timestamp
        {"user_id": "u", "event_type": "session",
         "occurred_at": "2026-09-07T09:00:00+00:00"},
    ]
    report = ingest(c, bad)
    assert report.inserted == 0
    assert report.rejected == {"unknown_event_type": 1, "bad_amount": 1,
                                "naive_timestamp": 1, "missing_event_id": 1}


def test_late_events_flagged_not_dropped():
    c = connect()
    late = _ev("late1", "u9", "signup", "2026-09-07T09:00:00+00:00")
    late["ingested_at"] = "2026-09-12T09:00:00+00:00"  # 5 days later
    report = ingest(c, [late])
    assert report.inserted == 1 and report.late == 1
    assert c.execute("SELECT is_late FROM events").fetchone()[0] == 1


def test_ingestion_rejects_malformed_rows_without_aborting_the_batch():
    c = connect()
    good = _ev("g1", "u1", "signup", "2026-09-07T09:00:00+00:00")
    naive_ingested = _ev("g2", "u2", "signup", "2026-09-07T09:00:00+00:00")
    naive_ingested["ingested_at"] = "2026-09-08T10:00:00"  # valid ISO, no offset
    bool_amount = _ev("g3", "u3", "purchase", "2026-09-07T09:00:00+00:00",
                      amount=True)
    list_id = {**_ev("g4", "u4", "signup", "2026-09-07T09:00:00+00:00"),
               "event_id": ["g4"]}
    dict_user = {**_ev("g5", "u5", "signup", "2026-09-07T09:00:00+00:00"),
                 "user_id": {"id": 5}}
    int_session = {**_ev("g6", "u6", "session", "2026-09-07T09:00:00+00:00"),
                   "session_id": 12}
    report = ingest(c, [good, naive_ingested, bool_amount, list_id, dict_user,
                        int_session])
    assert report.received == 6
    assert report.inserted == 1
    assert report.rejected == {
        "naive_ingested_at": 1, "bad_amount": 1, "bad_event_id": 1,
        "bad_user_id": 1, "bad_session_id": 1}
    row = c.execute("SELECT event_id, amount_cents FROM events").fetchone()
    assert (row[0], row[1]) == ("g1", None)
    assert "naive_ingested_at" in report.summary()
    # A stream line that is not an event object at all is counted, not fatal.
    garbage = ingest(c, ["garbage"])  # type: ignore[list-item]
    assert garbage.received == 1 and garbage.inserted == 0
    assert garbage.rejected == {"not_an_object": 1}


def test_ingest_rejects_naive_received_timestamp():
    c = connect()
    with pytest.raises(ValueError, match="timezone-aware"):
        ingest(c, [_ev("g1", "u1", "signup", "2026-09-07T09:00:00+00:00")],
               ingested_at=datetime(2026, 9, 8, 10, 0))
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_generator_is_seeded_and_shaped():
    a = generate(users=500, seed=7)
    b = generate(users=500, seed=7)
    assert [e["event_id"] for e in a.events] == [e["event_id"] for e in b.events]
    assert a.synthetic is True
    c = connect()
    report = ingest(c, a.events)
    assert report.duplicates > 0          # redelivery is modeled
    assert report.rejected == {}
    cohorts = analytics.cohort_retention(c)
    assert len(cohorts) == 12
    first = cohorts[0]["retention"]
    # Week 0 is partial for late-week signups, so decay is asserted from
    # week 1: early retention must exceed the week-11 tail.
    assert first[1] > first[11]
    assert all(v is None or 0 <= v <= 100 for row in cohorts
               for v in row["retention"])


def test_experiment_detects_planted_effect():
    c = connect()
    ingest(c, generate(users=4000, seed=42).events)
    counts = analytics.experiment_counts(c)
    rate_a = counts["A"]["converted"] / counts["A"]["assigned"]
    rate_b = counts["B"]["converted"] / counts["B"]["assigned"]
    assert rate_b > rate_a  # planted 68% vs 62% activation
