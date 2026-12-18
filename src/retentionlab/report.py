"""Markdown report rendering from analytics results."""

from __future__ import annotations

import sqlite3

from . import analytics
from .stats import peeking_warning, sample_size_per_group, two_proportion_ztest

MDE_POINTS = 0.02


def experiment_result(conn: sqlite3.Connection) -> dict:
    counts = analytics.experiment_counts(conn, "activate")
    a, b = counts["A"], counts["B"]
    result = two_proportion_ztest(a["converted"], a["assigned"],
                                  b["converted"], b["assigned"])
    return {"counts": counts, "result": result}


def _money(value: float | None) -> str:
    return "—" if value is None else f"${value:,.2f}"


def _planning_line(control_rate: float) -> str:
    """Sample-size sentence, or why it is not estimable on this baseline."""
    try:
        needed = sample_size_per_group(control_rate, MDE_POINTS)
    except ValueError:
        return (f"Planning: a {MDE_POINTS * 100:.0f}-point lift is not estimable "
                f"on a {control_rate:.1%} baseline (it needs 0% < baseline < 98%); "
                "pick a smaller MDE to plan this test.")
    return (f"Planning: detecting a {MDE_POINTS * 100:.0f}-point lift on a "
            f"{control_rate:.0%} baseline at 80% power needs {needed:,} "
            "users/group. Peeking daily for 10 days would inflate the "
            "false-positive rate to "
            f"~{peeking_warning(10)['approx_false_positive_rate']:.0%} at "
            "nominal 5% — pre-register and analyse once.")


def _experiment_lines(conn: sqlite3.Connection) -> list[str]:
    """The A/B section. A degenerate experiment — no randomised users, or
    one variant empty — is described, never allowed to raise."""
    lines = ["## A/B test: activation rate", ""]
    try:
        exp = experiment_result(conn)
    except ValueError:
        return lines + ["No A/B result yet: each variant needs at least one "
                        "assigned user before a z-test is defined.", ""]
    counts, r = exp["counts"], exp["result"]
    lift = ("n/a (0% control rate)" if r.relative_lift_pct is None
            else f"{r.relative_lift_pct:+.1f}%")
    lines += [
        f"Control A: {counts['A']['converted']}/{counts['A']['assigned']} "
        f"= {r.control_rate:.1%}. "
        f"Treatment B: {counts['B']['converted']}/{counts['B']['assigned']} "
        f"= {r.treatment_rate:.1%}.",
        f"Absolute diff {r.absolute_diff:+.2%} "
        f"(95% CI {r.ci_low:+.2%} to {r.ci_high:+.2%}), "
        f"relative lift {lift}, z={r.z_statistic:.2f}, p={r.p_value:.4g}.",
        f"**Verdict:** {r.verdict()}",
        "",
        _planning_line(r.control_rate),
        "",
    ]
    return lines


def render_markdown(conn: sqlite3.Connection, ingest_summary: str = "") -> str:
    cohorts = analytics.cohort_retention(conn)
    funnel = analytics.funnel(conn)
    engagement = analytics.engagement(conn)
    revenue = analytics.revenue(conn)

    lines = [
        "# RetentionLab report",
        "",
        "> Data is **synthetic** (seeded generator, planted effects). "
        "Numbers demonstrate the pipeline, not a real business.",
        "",
    ]
    if ingest_summary:
        lines += [f"Ingestion: `{ingest_summary}`", ""]

    lines += ["## Cohort retention (% of cohort with a session that week)", ""]
    header = "| Cohort | Users | " + " | ".join(
        f"W{w}" for w in range(12)) + " |"
    lines += [header, "|" + "---|" * 14]
    for cohort in cohorts:
        cells = ["—" if v is None else f"{v:.1f}" for v in cohort["retention"]]
        lines.append(f"| {cohort['cohort_week']} | {cohort['users']} | "
                     + " | ".join(cells) + " |")
    lines += ["", "— = week has not fully elapsed yet (not 0%).", ""]
    if not cohorts:
        lines += ["No signups ingested yet, so there are no cohorts to report.", ""]

    anchored = analytics.anchored_retention(conn)
    lines += ["## Day-anchored retention (exact day since signup)", "",
              "Anchored to each user's own signup day, so no partial first "
              "week. A user counts only once that day has fully elapsed.",
              "",
              "| Day | " + " | ".join(f"D{d}" for d in anchored["offsets_days"]) + " |",
              "|" + "---|" * (len(anchored["offsets_days"]) + 1),
              "| Retained % | " + " | ".join(
                  "—" if v is None else f"{v:.1f}" for v in anchored["retention"]) + " |",
              "| Eligible users | " + " | ".join(
                  str(n) for n in anchored["eligible_users"]) + " |",
              ""]

    ranges = analytics.range_retention(conn)
    lines += ["## Range retention (at least one session inside the window)", "",
              "Bounded windows start at the user's own signup day (D0, "
              "inclusive). A window is reported once its last day has "
              "elapsed for the user; — means nobody's window has elapsed yet.",
              "",
              "| Window | Retained % | Retained users | Eligible users |",
              "|---|---|---|---|"]
    for window in ranges["windows"]:
        pct = "—" if window["retention"] is None else f"{window['retention']:.1f}"
        lines.append(f"| {window['label']} | {pct} | {window['retained']} | "
                     f"{window['eligible_users']} |")
    lines += [""]

    lines += ["## Funnel", "",
              "| Step | Users | From start | From previous | Drop-off |",
              "|---|---|---|---|---|"]
    for step in funnel:
        from_start = ("—" if step["conversion_from_start"] is None
                      else f"{step['conversion_from_start']:.1f}%")
        prev = "—" if step["conversion_from_previous"] is None \
            else f"{step['conversion_from_previous']:.1f}%"
        drop = "—" if step["drop_off"] is None else str(step["drop_off"])
        lines.append(f"| {step['step']} | {step['users']} | "
                     f"{from_start} | {prev} | {drop} |")

    if engagement["as_of"] is None:
        lines += ["", "## Engagement", "", "No events ingested yet.", ""]
    else:
        stickiness = ("—" if engagement["stickiness"] is None
                      else str(engagement["stickiness"]))
        lines += ["", "## Engagement", "",
                  f"As of {engagement['as_of']}: DAU {engagement['dau']}, "
                  f"WAU {engagement['wau']}, MAU {engagement['mau']}, "
                  f"stickiness (DAU/MAU) {stickiness}.",
                  ""]

    payer_pct = ("—" if revenue["payer_conversion_pct"] is None
                 else f"{revenue['payer_conversion_pct']}%")
    lines += ["## Revenue", "",
              f"Total {_money(revenue['total_revenue'])} from "
              f"{revenue['purchases']} purchases by {revenue['paying_users']} "
              f"paying users ({payer_pct} of signups). "
              f"ARPU {_money(revenue['arpu'])}, "
              f"ARPPU {_money(revenue['arppu'])}, "
              f"average order {_money(revenue['avg_order_value'])}.",
              ""]

    lines += _experiment_lines(conn)

    seg = analytics.segment_experiment(conn)
    fmt = lambda v: "—" if v is None else f"{v:+.1%}"
    lines += ["## A/B test by cohort week (Simpson's-paradox check)", "",
              "Per-cohort activation rates, plus the pooled diff "
              "re-weighted onto the same cohort mix for both variants "
              "(direct standardization). A sign flip between the two "
              "diffs means the pooled headline is a mix artefact.",
              ""]
    if not seg["segments"]:
        return "\n".join(lines + ["No randomised users yet — nothing to segment."])
    lines += ["| Cohort | A assigned | A rate | B assigned | B rate | Diff |",
              "|---|---|---|---|---|---|"]
    for s in seg["segments"]:
        rate = lambda v: "—" if v is None else f"{v:.1%}"
        lines.append(f"| {s['segment']} | {s['A']['assigned']} | "
                     f"{rate(s['rate_a'])} | {s['B']['assigned']} | "
                     f"{rate(s['rate_b'])} | {fmt(s['diff'])} |")
    lines += ["",
              f"Crude diff {fmt(seg['crude']['diff'])}; standardized diff "
              f"{fmt(seg['standardized']['diff'])}. "
              + ("**Reversal:** the pooled result is misleading — trust "
                 "the segments."
                 if seg["reversal"] else
                 "No reversal: standardizing for cohort mix keeps the "
                 "pooled diff's sign."),
              ""]

    return "\n".join(lines)
