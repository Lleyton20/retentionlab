"""Range (bounded-window) retention, hand-computed from the fixture.

Users (latest event date 2026-09-27; Dn = days after the user's own signup):
  u1 signup 09-07: sessions D0, D8, D15
  u2 signup 09-08: sessions D1, D19
  u3 signup 09-13: sessions D0, D10
  u4 signup 09-09: none

D0-D7  eligible 4 (all windows elapsed), retained u1,u2,u3 -> 75.0
D0-D14 eligible 4, retained u1,u2,u3 -> 75.0
D0-D20 eligible 1 (only u1's window elapsed), retained u1 (D15) -> 100.0
D8-D14 eligible 4, retained u1 (D8), u3 (D10) -> 50.0
D1-D7  eligible 4, retained u2 (D1) -> 25.0
D0-D30 eligible 0 (nobody's window elapsed yet) -> None, not 0%
"""

import pytest

from retentionlab import analytics
from retentionlab.ingestion import ingest
from retentionlab.store import connect


def _ev(eid, user, etype, when, variant="A", amount=None):
    return {"event_id": eid, "user_id": user, "event_type": etype,
            "occurred_at": when, "session_id": None, "amount_cents": amount,
            "variant": variant, "ingested_at": when}


FIXTURE = [
    _ev("u1s", "u1", "signup", "2026-09-07T09:00:00+00:00"),
    _ev("u1a", "u1", "session", "2026-09-07T11:00:00+00:00"),   # D0
    _ev("u1b", "u1", "session", "2026-09-15T11:00:00+00:00"),   # D8
    _ev("u1c", "u1", "session", "2026-09-22T11:00:00+00:00"),   # D15
    _ev("u2s", "u2", "signup", "2026-09-08T09:00:00+00:00"),
    _ev("u2a", "u2", "session", "2026-09-09T11:00:00+00:00"),   # D1
    _ev("u2b", "u2", "session", "2026-09-27T11:00:00+00:00"),   # D19
    _ev("u3s", "u3", "signup", "2026-09-13T09:00:00+00:00"),
    _ev("u3a", "u3", "session", "2026-09-13T11:00:00+00:00"),   # D0
    _ev("u3b", "u3", "session", "2026-09-23T11:00:00+00:00"),   # D10
    _ev("u4s", "u4", "signup", "2026-09-09T09:00:00+00:00"),
]

WINDOWS = ((0, 7), (0, 14), (0, 20), (8, 14), (1, 7), (0, 30))


@pytest.fixture()
def conn():
    c = connect()
    ingest(c, FIXTURE)
    return c


def test_range_retention_hand_computed(conn):
    result = analytics.range_retention(conn, WINDOWS)
    assert result["as_of"] == "2026-09-27"
    assert result["users"] == 4
    by_label = {w["label"]: w for w in result["windows"]}
    assert by_label["D0-D7"]["retention"] == 75.0
    assert (by_label["D0-D7"]["retained"], by_label["D0-D7"]["eligible_users"]) == (3, 4)
    assert by_label["D0-D14"]["retention"] == 75.0
    assert (by_label["D0-D20"]["retained"], by_label["D0-D20"]["eligible_users"]) == (1, 1)
    assert by_label["D0-D20"]["retention"] == 100.0
    assert by_label["D8-D14"]["retention"] == 50.0
    assert (by_label["D8-D14"]["retained"], by_label["D8-D14"]["eligible_users"]) == (2, 4)
    assert by_label["D1-D7"]["retention"] == 25.0
    assert by_label["D1-D7"]["retained"] == 1


def test_unelapsed_window_is_censored_not_zero(conn):
    by_label = {w["label"]: w for w in analytics.range_retention(conn, WINDOWS)["windows"]}
    assert by_label["D0-D30"]["eligible_users"] == 0
    assert by_label["D0-D30"]["retention"] is None
    assert by_label["D0-D30"]["retained"] == 0


def test_a_range_is_at_least_its_first_day(conn):
    # D0-D7 includes D0, so it can never read below the anchored D0 rate.
    anchored0 = analytics.anchored_retention(conn, offsets=(0,))["retention"][0]
    ranged = analytics.range_retention(conn, ((0, 7),))["windows"][0]["retention"]
    assert ranged >= anchored0


def test_default_windows_and_empty_store():
    empty = analytics.range_retention(connect())
    assert empty["as_of"] is None and empty["users"] == 0
    assert [w["label"] for w in empty["windows"]] == [
        "D0-D7", "D0-D14", "D0-D30", "D0-D60"]
    assert all(w["retention"] is None and w["eligible_users"] == 0
               for w in empty["windows"])


def test_bad_windows_raise():
    c = connect()
    for bad in ((-1, 7), (8, 7), (0, 7.5), (0, True), "ab", (0,), (0, 7, 9)):
        with pytest.raises(ValueError, match="window"):
            analytics.range_retention(c, (bad,))  # type: ignore[arg-type]
