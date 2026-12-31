"""Product analytics in SQL: cohorts, funnel, engagement, revenue.

Every metric is computed from the events fact table with plain SQL — the
same queries an analyst would run in a warehouse. Definitions are stated
explicitly because metric definitions are where analytics goes wrong:

- Retained in week N: user had >=1 session in the Nth week after their
  signup week (week 0 = signup week itself).
- Funnel: signup -> activate -> purchase, each step counting distinct users
  who ever reached it; drop-off is step-over-step.
- DAU/WAU/MAU: distinct session users in the trailing 1/7/30 days ending
  on the latest event date in the store. Stickiness = DAU/MAU.
- ARPU: total revenue / all signed-up users. ARPPU: revenue / paying users.
"""

from __future__ import annotations

import sqlite3


def cohort_retention(conn: sqlite3.Connection, max_week: int = 11) -> list[dict]:
    """Weekly cohort retention matrix.

    Returns one row per cohort: {cohort_week, users, retention: [pct|None]}
    where retention[n] is the % of the cohort active in week n. Weeks that
    have not fully elapsed yet are None, not 0 — reporting them as 0% is the
    classic cohort-chart lie.
    """
    latest = conn.execute("SELECT MAX(date(occurred_at)) FROM events").fetchone()[0]
    # Denominators and numerators are queried separately: counting cohort
    # size inside the join would only count users active that week.
    cohorts: dict[str, dict] = {}
    for row in conn.execute("""
            SELECT cohort_week, COUNT(*) AS users FROM users
            GROUP BY cohort_week ORDER BY cohort_week"""):
        cohorts[row["cohort_week"]] = {
            "cohort_week": row["cohort_week"], "users": row["users"],
            "retained": {}}
    for row in conn.execute("""
            SELECT u.cohort_week,
                   CAST((julianday(date(e.occurred_at, 'weekday 0', '-6 days'))
                         - julianday(u.cohort_week)) / 7 AS INTEGER) AS week_offset,
                   COUNT(DISTINCT e.user_id) AS retained
            FROM users u
            JOIN events e ON e.user_id = u.user_id AND e.event_type = 'session'
            GROUP BY u.cohort_week, week_offset"""):
        cohort = cohorts.get(row["cohort_week"])
        if cohort and row["week_offset"] is not None \
                and 0 <= row["week_offset"] <= max_week:
            cohort["retained"][row["week_offset"]] = row["retained"]

    result = []
    for cohort in cohorts.values():
        retention = []
        for week in range(max_week + 1):
            # A cohort week is only reportable once it has fully elapsed.
            week_end = conn.execute(
                "SELECT date(?, '+' || ? || ' days')",
                (cohort["cohort_week"], (week + 1) * 7 - 1)).fetchone()[0]
            if latest is None or week_end > latest:
                retention.append(None)
            else:
                retained = cohort["retained"].get(week, 0)
                retention.append(round(100 * retained / cohort["users"], 1)
                                 if cohort["users"] else None)
        result.append({"cohort_week": cohort["cohort_week"],
                       "users": cohort["users"], "retention": retention})
    return result


def anchored_retention(conn: sqlite3.Connection,
                       offsets: tuple[int, ...] = (0, 1, 3, 7, 14, 30, 60)) -> dict:
    """Classic (exact-day) retention anchored to each user's signup day.

    The calendar cohort matrix anchors everyone to a Monday, so a Friday
    signup gets a 3-day "week 0" — the partial-week effect that makes W0
    read low. This view anchors to the signup day itself: retained at
    day N means the user had >=1 session on exactly signup_date + N days.

    Censoring is per offset: a user counts in day N's denominator only
    once that day has fully elapsed (signup_date + N <= latest event
    date). Days nobody has reached yet report None, never 0%.
    """
    latest = conn.execute("SELECT MAX(date(occurred_at)) FROM events").fetchone()[0]
    users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    retention, retained_counts, eligible_counts = [], [], []
    for offset in offsets:
        eligible = conn.execute("""
            SELECT COUNT(*) FROM users
            WHERE date(signed_up_at, '+' || ? || ' days') <= date(?)
        """, (offset, latest)).fetchone()[0] if latest else 0
        retained = conn.execute("""
            SELECT COUNT(DISTINCT u.user_id) FROM users u
            JOIN events e ON e.user_id = u.user_id AND e.event_type = 'session'
            WHERE date(e.occurred_at) = date(u.signed_up_at, '+' || ? || ' days')
              AND date(u.signed_up_at, '+' || ? || ' days') <= date(?)
        """, (offset, offset, latest)).fetchone()[0] if latest else 0
        eligible_counts.append(eligible)
        retained_counts.append(retained)
        retention.append(round(100 * retained / eligible, 1) if eligible else None)
    return {"as_of": latest, "users": users,
            "offsets_days": list(offsets), "retention": retention,
            "retained": retained_counts, "eligible_users": eligible_counts}


def rolling_retention(conn: sqlite3.Connection,
                      windows: tuple[int, ...] = (0, 1, 3, 7, 14, 30, 60)) -> dict:
    """Rolling (range) retention anchored to each user's signup day.

    Retained in window N means the user had >=1 session on any day from
    signup day (D0) through signup_date + N days, inclusive. This answers
    a different question from the exact-day view: "did they come back at
    all in their first week?" rather than "were they active on day 7
    itself?" — so it always reads >= the exact-day value at the same N,
    and is non-decreasing as the window widens.

    Censoring matches the exact-day view: a user counts in window N's
    denominator only once the whole window has elapsed
    (signup_date + N <= latest event date). Windows nobody has fully
    reached report None, never 0%.
    """
    latest = conn.execute("SELECT MAX(date(occurred_at)) FROM events").fetchone()[0]
    users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    retention, retained_counts, eligible_counts = [], [], []
    for window in windows:
        eligible = conn.execute("""
            SELECT COUNT(*) FROM users
            WHERE date(signed_up_at, '+' || ? || ' days') <= date(?)
        """, (window, latest)).fetchone()[0] if latest else 0
        retained = conn.execute("""
            SELECT COUNT(DISTINCT u.user_id) FROM users u
            JOIN events e ON e.user_id = u.user_id AND e.event_type = 'session'
            WHERE date(e.occurred_at) >= date(u.signed_up_at)
              AND date(e.occurred_at) <= date(u.signed_up_at, '+' || ? || ' days')
              AND date(u.signed_up_at, '+' || ? || ' days') <= date(?)
        """, (window, window, latest)).fetchone()[0] if latest else 0
        eligible_counts.append(eligible)
        retained_counts.append(retained)
        retention.append(round(100 * retained / eligible, 1) if eligible else None)
    return {"as_of": latest, "users": users,
            "windows_days": list(windows), "retention": retention,
            "retained": retained_counts, "eligible_users": eligible_counts}


def funnel(conn: sqlite3.Connection) -> list[dict]:
    steps = ["signup", "activate", "purchase"]
    counts = {}
    for step in steps:
        counts[step] = conn.execute(
            "SELECT COUNT(DISTINCT user_id) FROM events WHERE event_type = ?",
            (step,)).fetchone()[0]
    result = []
    previous = None
    for step in steps:
        users = counts[step]
        result.append({
            "step": step,
            "users": users,
            "conversion_from_start": round(100 * users / counts["signup"], 1)
            if counts["signup"] else None,
            "conversion_from_previous": round(100 * users / previous, 1)
            if previous else None,
            "drop_off": (previous - users) if previous is not None else None,
        })
        previous = users
    return result


def engagement(conn: sqlite3.Connection) -> dict:
    latest = conn.execute("SELECT MAX(date(occurred_at)) FROM events").fetchone()[0]
    if latest is None:
        return {"as_of": None, "dau": 0, "wau": 0, "mau": 0, "stickiness": None}

    def active(days: int) -> int:
        return conn.execute("""
            SELECT COUNT(DISTINCT user_id) FROM events
            WHERE event_type = 'session'
              AND date(occurred_at) > date(?, '-' || ? || ' days')
              AND date(occurred_at) <= date(?)
        """, (latest, days, latest)).fetchone()[0]

    dau, wau, mau = active(1), active(7), active(30)
    return {"as_of": latest, "dau": dau, "wau": wau, "mau": mau,
            "stickiness": round(dau / mau, 3) if mau else None}


def revenue(conn: sqlite3.Connection) -> dict:
    row = conn.execute("""
        SELECT COALESCE(SUM(amount_cents), 0) AS cents,
               COUNT(*) AS purchases,
               COUNT(DISTINCT user_id) AS payers
        FROM events WHERE event_type = 'purchase'
    """).fetchone()
    users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total = row["cents"] / 100
    return {
        "total_revenue": round(total, 2),
        "purchases": row["purchases"],
        "paying_users": row["payers"],
        "payer_conversion_pct": round(100 * row["payers"] / users, 1) if users else None,
        "arpu": round(total / users, 2) if users else None,
        "arppu": round(total / row["payers"], 2) if row["payers"] else None,
        "avg_order_value": round(total / row["purchases"], 2) if row["purchases"] else None,
    }


_SEGMENTS = {"cohort_week": "u.cohort_week"}


def segment_experiment(conn: sqlite3.Connection,
                       segment: str = "cohort_week",
                       metric_event: str = "activate",
                       min_users: int = 30) -> dict:
    """Experiment rates per segment, with a Simpson's-paradox check.

    An aggregate lift can be an artefact of mix: if variant B happens to
    land mostly in a hard cohort week and A mostly in an easy one, the
    crude (pooled) diff can point the opposite way from every segment.
    This returns, per segment, each variant's assigned/converted counts
    and rate, plus two aggregate diffs:

    - ``crude_diff``: pooled B rate minus pooled A rate (what a headline
      report shows).
    - ``standardized_diff``: each variant's rates re-weighted by the
      *pooled* segment mix (direct standardization), so both variants are
      scored on the same population. Segments where either variant has
      no assigned users cannot be standardized and are excluded, with
      their user count reported in ``standardized_excluded_users``;
      weights renormalize over the segments that remain.

    ``reversal`` is True only when the crude and standardized diffs are
    both non-zero and have opposite signs — the aggregate is then
    misleading and the segment view should be trusted instead.
    ``opposing_segments`` lists segments with at least ``min_users``
    users whose own diff opposes the crude sign; smaller segments are
    listed in ``segments`` but never flagged, because a handful of users
    can flip a sign by chance. Rates are proportions (0-1); a rate is
    None, never 0, when its variant has no assigned users in a segment.
    """
    if segment not in _SEGMENTS:
        raise ValueError(f"unknown segment: {segment!r} "
                         f"(choose from {sorted(_SEGMENTS)})")
    column = _SEGMENTS[segment]
    rows = conn.execute(f"""
        SELECT {column} AS segment, u.variant AS variant,
               COUNT(*) AS assigned,
               SUM(CASE WHEN EXISTS (
                   SELECT 1 FROM events e
                   WHERE e.user_id = u.user_id AND e.event_type = ?
               ) THEN 1 ELSE 0 END) AS converted
        FROM users u
        WHERE u.variant IN ('A', 'B')
        GROUP BY segment, u.variant
        ORDER BY segment
    """, (metric_event,)).fetchall()

    by_segment: dict[str, dict] = {}
    for row in rows:
        entry = by_segment.setdefault(row["segment"], {
            "segment": row["segment"],
            "A": {"assigned": 0, "converted": 0},
            "B": {"assigned": 0, "converted": 0}})
        entry[row["variant"]] = {"assigned": row["assigned"],
                                  "converted": row["converted"]}

    segments, total_assigned = [], 0
    crude = {"A": [0, 0], "B": [0, 0]}  # variant -> [converted, assigned]
    for entry in by_segment.values():
        for variant in ("A", "B"):
            counts = entry[variant]
            entry[f"rate_{variant.lower()}"] = (
                round(counts["converted"] / counts["assigned"], 4)
                if counts["assigned"] else None)
            crude[variant][0] += counts["converted"]
            crude[variant][1] += counts["assigned"]
        entry["users"] = entry["A"]["assigned"] + entry["B"]["assigned"]
        entry["diff"] = (
            round(entry["rate_b"] - entry["rate_a"], 4)
            if entry["rate_a"] is not None and entry["rate_b"] is not None
            else None)
        total_assigned += entry["users"]
        segments.append(entry)

    def _rate(pair: list[int]) -> float | None:
        return round(pair[0] / pair[1], 4) if pair[1] else None

    crude_a, crude_b = _rate(crude["A"]), _rate(crude["B"])
    crude_diff = (round(crude_b - crude_a, 4)
                  if crude_a is not None and crude_b is not None else None)

    std_a = std_b = 0.0
    std_weight = 0.0
    excluded = 0
    for entry in segments:
        if entry["rate_a"] is None or entry["rate_b"] is None:
            excluded += entry["users"]
            continue
        weight = entry["users"] / total_assigned if total_assigned else 0.0
        std_a += weight * entry["rate_a"]
        std_b += weight * entry["rate_b"]
        std_weight += weight
    if std_weight:
        std_a, std_b = std_a / std_weight, std_b / std_weight
        standardized_diff = round(std_b - std_a, 4)
        standardized = {"rate_a": round(std_a, 4), "rate_b": round(std_b, 4)}
    else:
        standardized_diff = None
        standardized = {"rate_a": None, "rate_b": None}

    def _sign(value: float | None) -> int:
        return 0 if not value else (1 if value > 0 else -1)

    reversal = bool(crude_diff and standardized_diff
                    and _sign(crude_diff) != _sign(standardized_diff))
    opposing = [e["segment"] for e in segments
                if crude_diff and e["diff"]
                and _sign(e["diff"]) != _sign(crude_diff)
                and e["users"] >= min_users]
    return {
        "segment": segment, "metric_event": metric_event,
        "users": total_assigned, "segments": segments,
        "crude": {"rate_a": crude_a, "rate_b": crude_b, "diff": crude_diff},
        "standardized": {**standardized, "diff": standardized_diff},
        "standardized_excluded_users": excluded,
        "reversal": reversal, "opposing_segments": opposing,
        "min_users_for_opposition": min_users,
    }


def experiment_ratio_pairs(conn: sqlite3.Connection,
                           numerator_event: str = "purchase",
                           denominator_event: str = "session") -> dict:
    """Per-user (numerator, denominator) pairs for a ratio metric.

    One pair per user who generated at least one denominator event:
    a user with zero sessions has no defined purchases-per-session,
    so they are outside this metric's population — stated here rather
    than silently counted as 0. The population size per variant is
    returned alongside the pairs so the exclusion is visible.
    """
    pairs: dict[str, list[tuple[float, float]]] = {}
    for variant in ("A", "B"):
        rows = conn.execute("""
            SELECT
              (SELECT COUNT(*) FROM events e
               WHERE e.user_id = u.user_id AND e.event_type = ?) AS num,
              (SELECT COUNT(*) FROM events e
               WHERE e.user_id = u.user_id AND e.event_type = ?) AS den
            FROM users u WHERE u.variant = ?
        """, (numerator_event, denominator_event, variant)).fetchall()
        pairs[variant] = [(float(r["num"]), float(r["den"]))
                          for r in rows if r["den"] > 0]
    return pairs


def experiment_ratio(conn: sqlite3.Connection,
                     numerator_event: str = "purchase",
                     denominator_event: str = "session") -> dict:
    """Ratio-metric A/B test (delta method) over per-user pairs."""
    from .stats import ratio_ab_test

    pairs = experiment_ratio_pairs(conn, numerator_event, denominator_event)
    result = ratio_ab_test(pairs["A"], pairs["B"])
    return {"numerator_event": numerator_event,
            "denominator_event": denominator_event,
            "users": {"A": len(pairs["A"]), "B": len(pairs["B"])},
            "result": result}


def experiment_srm(conn: sqlite3.Connection, alpha: float = 0.001) -> dict:
    """Sample-ratio-mismatch check on the demo experiment's assignment.

    The generator randomises 50/50, so the configured proportions are
    equal halves — stated here, not inferred from the observed counts
    (inferring them would make the check pass by construction). Counts
    come from the users dimension: everyone randomised, whether or not
    they ever activated.
    """
    from .stats import sample_ratio_mismatch

    counts = experiment_counts(conn)
    observed = [counts["A"]["assigned"], counts["B"]["assigned"]]
    result = sample_ratio_mismatch(observed, [0.5, 0.5], alpha=alpha)
    return {"variants": ["A", "B"], "observed": observed,
            "expected_proportions": result.expected_proportions,
            "expected_counts": result.expected_counts,
            "chi_square": result.chi_square,
            "degrees_of_freedom": result.degrees_of_freedom,
            "p_value": result.p_value, "alpha": result.alpha,
            "mismatch": result.mismatch, "verdict": result.verdict()}


def experiment_counts(conn: sqlite3.Connection,
                      metric_event: str = "activate") -> dict:
    """Per-variant denominators/numerators for the A/B test.

    Denominator = users randomised (signed up) in the variant; numerator =
    those who performed the metric event. Counting only users who showed up
    again would break randomisation — everyone assigned counts.
    """
    result = {}
    for variant in ("A", "B"):
        assigned = conn.execute(
            "SELECT COUNT(*) FROM users WHERE variant = ?", (variant,)).fetchone()[0]
        converted = conn.execute("""
            SELECT COUNT(DISTINCT u.user_id) FROM users u
            JOIN events e ON e.user_id = u.user_id AND e.event_type = ?
            WHERE u.variant = ?
        """, (metric_event, variant)).fetchone()[0]
        result[variant] = {"assigned": assigned, "converted": converted}
    return result
