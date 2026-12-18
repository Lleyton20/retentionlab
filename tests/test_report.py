"""Markdown report tests: degenerate experiments and the normal path."""

from retentionlab.ingestion import ingest
from retentionlab.report import render_markdown
from retentionlab.store import connect


def _ev(eid, user, etype, when, variant="A", amount=None):
    return {"event_id": eid, "user_id": user, "event_type": etype,
            "occurred_at": when, "session_id": None, "amount_cents": amount,
            "variant": variant, "ingested_at": when}


def _conn(events):
    conn = connect()
    ingest(conn, events)
    return conn


def test_empty_store_report_renders_placeholders_not_tracebacks():
    text = render_markdown(connect())
    assert "No signups ingested yet" in text
    assert "No events ingested yet" in text
    assert "No A/B result yet" in text
    assert "No randomised users yet" in text
    assert "None" not in text


def test_zero_control_rate_report_does_not_raise():
    # Control converts nobody: relative lift is undefined and the 2-point
    # planning estimate is impossible on a 0% baseline.
    events = [_ev("s1", "a1", "signup", "2026-09-07T09:00:00+00:00")]
    events += [_ev(f"sb{i}", f"b{i}", "signup", "2026-09-07T09:00:00+00:00",
                   variant="B") for i in range(3)]
    events += [_ev("ba1", "b1", "activate", "2026-09-08T09:00:00+00:00",
                   variant="B")]
    text = render_markdown(_conn(events))
    assert "Control A: 0/1 = 0.0%" in text
    assert "Treatment B: 1/3 = 33.3%" in text
    assert "relative lift n/a (0% control rate)" in text
    assert "not estimable on a 0.0% baseline" in text


def test_saturated_control_rate_report_does_not_raise():
    events = [_ev(f"sa{i}", f"a{i}", "signup", "2026-09-07T09:00:00+00:00")
              for i in range(90)]
    events += [_ev(f"aa{i}", f"a{i}", "activate", "2026-09-08T09:00:00+00:00")
               for i in range(90)]
    events += [_ev(f"sb{i}", f"b{i}", "signup", "2026-09-07T09:00:00+00:00",
                   variant="B") for i in range(10)]
    text = render_markdown(_conn(events))
    assert "Control A: 90/90 = 100.0%" in text
    assert "not estimable on a 100.0% baseline" in text


def test_single_variant_report_explains_instead_of_raising():
    events = [_ev(f"s{i}", f"u{i}", "signup", "2026-09-07T09:00:00+00:00")
              for i in range(5)]
    text = render_markdown(_conn(events))
    assert "No A/B result yet" in text


def test_healthy_experiment_report_keeps_planning_line():
    events = [_ev(f"sa{i}", f"a{i}", "signup", "2026-09-07T09:00:00+00:00")
              for i in range(50)]
    events += [_ev(f"aa{i}", f"a{i}", "activate", "2026-09-08T09:00:00+00:00")
               for i in range(25)]
    events += [_ev(f"sb{i}", f"b{i}", "signup", "2026-09-07T09:00:00+00:00",
                   variant="B") for i in range(50)]
    events += [_ev(f"ab{i}", f"b{i}", "activate", "2026-09-08T09:00:00+00:00",
                   variant="B") for i in range(30)]
    text = render_markdown(_conn(events))
    assert "Control A: 25/50 = 50.0%" in text
    assert "Treatment B: 30/50 = 60.0%" in text
    assert "relative lift +20.0%" in text
    assert "Planning: detecting a 2-point lift on a 50% baseline" in text
    assert "## Range retention (at least one session inside the window)" in text
