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
