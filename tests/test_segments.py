"""Segment / Simpson's-paradox tests with hand-computed counts.

The reversal fixture is the classic Simpson structure, with counts chosen
so every expected rate can be verified by hand:

  cohort 2026-09-07 ("easy"): A 90/100 = 90%,  B 10/10 = 100%  (B +10 pts)
  cohort 2026-09-14 ("hard"): A 0/10 = 0%,     B 10/100 = 10%  (B +10 pts)

B is better in BOTH cohorts, yet pooled A = 90/110 = 81.8% beats pooled
B = 20/110 = 18.2%, because A sat mostly in the easy cohort and B mostly
in the hard one. Standardizing both variants onto the pooled mix
(each cohort is 110/220 = 50% of users) gives A 45%, B 55%: diff +10 pts,
the opposite sign from the crude -63.6 pts — a reversal.
"""

import pytest

from retentionlab import analytics
from retentionlab.generator import generate
from retentionlab.ingestion import ingest
from retentionlab.store import connect


def _events_for(cohort_monday, variant, assigned, converted, seq_start):
    """Signup events on `cohort_monday`, activate events for the first
    `converted` users. Returns (events, next_seq)."""
    events = []
    seq = seq_start
    for i in range(assigned):
        seq += 1
        user = f"s{seq:05d}"
        day = cohort_monday
        events.append({"event_id": f"e{seq}a", "user_id": user,
                       "event_type": "signup",
                       "occurred_at": f"{day}T09:00:00+00:00",
                       "session_id": None, "amount_cents": None,
                       "variant": variant,
                       "ingested_at": f"{day}T09:00:00+00:00"})
        if i < converted:
            events.append({"event_id": f"e{seq}b", "user_id": user,
                           "event_type": "activate",
                           "occurred_at": f"{day}T10:00:00+00:00",
                           "session_id": None, "amount_cents": None,
                           "variant": variant,
                           "ingested_at": f"{day}T10:00:00+00:00"})
    return events, seq


def _simpson_conn():
    events, seq = [], 0
    for monday, variant, assigned, converted in (
            ("2026-09-07", "A", 100, 90), ("2026-09-07", "B", 10, 10),
            ("2026-09-14", "A", 10, 0), ("2026-09-14", "B", 100, 10)):
        # Second cohort signs up in its own week: shift the signup dates.
        batch, seq = _events_for(monday, variant, assigned, converted, seq)
        events.extend(batch)
    conn = connect()
    ingest(conn, events)
    return conn


def test_segment_rates_hand_computed():
    result = analytics.segment_experiment(_simpson_conn())
    assert result["users"] == 220
    by_segment = {s["segment"]: s for s in result["segments"]}
    easy, hard = by_segment["2026-09-07"], by_segment["2026-09-14"]
    assert (easy["rate_a"], easy["rate_b"], easy["diff"]) == (0.9, 1.0, 0.1)
    assert (hard["rate_a"], hard["rate_b"], hard["diff"]) == (0.0, 0.1, 0.1)
    assert easy["A"] == {"assigned": 100, "converted": 90}
    assert hard["B"] == {"assigned": 100, "converted": 10}


def test_simpson_reversal_detected():
    result = analytics.segment_experiment(_simpson_conn())
    assert result["crude"]["rate_a"] == pytest.approx(90 / 110, abs=1e-4)
    assert result["crude"]["rate_b"] == pytest.approx(20 / 110, abs=1e-4)
    assert result["crude"]["diff"] == pytest.approx(-0.6364, abs=1e-4)
    assert result["standardized"] == {"rate_a": 0.45, "rate_b": 0.55,
                                      "diff": 0.1}
    assert result["reversal"] is True
    assert result["opposing_segments"] == ["2026-09-07", "2026-09-14"]
    assert result["standardized_excluded_users"] == 0


def test_no_reversal_when_mix_is_balanced():
    events, seq = [], 0
    for monday, variant, assigned, converted in (
            ("2026-09-07", "A", 50, 25), ("2026-09-07", "B", 50, 30),
            ("2026-09-14", "A", 50, 25), ("2026-09-14", "B", 50, 30)):
        batch, seq = _events_for(monday, variant, assigned, converted, seq)
        events.extend(batch)
    conn = connect()
    ingest(conn, events)
    result = analytics.segment_experiment(conn)
    assert result["crude"]["diff"] == pytest.approx(0.1)
    assert result["standardized"]["diff"] == pytest.approx(0.1)
    assert result["reversal"] is False
    assert result["opposing_segments"] == []


def test_segment_missing_variant_is_none_not_zero():
    events, _ = _events_for("2026-09-07", "A", 40, 20, 0)
    conn = connect()
    ingest(conn, events)
    result = analytics.segment_experiment(conn)
    only = result["segments"][0]
    assert only["rate_a"] == 0.5
    assert only["rate_b"] is None  # no B users assigned — not a 0% rate
    assert only["diff"] is None
    assert result["standardized"]["diff"] is None
    assert result["standardized_excluded_users"] == 40
    assert result["reversal"] is False


def test_unknown_segment_rejected():
    conn = connect()
    with pytest.raises(ValueError):
        analytics.segment_experiment(conn, segment="user_id; DROP TABLE users")


def test_demo_segments_sum_to_experiment_totals():
    conn = connect()
    ingest(conn, generate(users=4000, seed=42).events)
    result = analytics.segment_experiment(conn)
    totals = analytics.experiment_counts(conn)
    for variant in ("A", "B"):
        assigned = sum(s[variant]["assigned"] for s in result["segments"])
        converted = sum(s[variant]["converted"] for s in result["segments"])
        assert assigned == totals[variant]["assigned"]
        assert converted == totals[variant]["converted"]
    assert len(result["segments"]) == 12
    # The demo's planted effect is uniform, so no cohort reversal is
    # expected; the standardized diff must keep the crude diff's sign.
    assert result["reversal"] is False
    assert result["standardized"]["diff"] > 0
