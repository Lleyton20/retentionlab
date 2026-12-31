"""Markdown report rendering from analytics results."""

from __future__ import annotations

import sqlite3

from . import analytics
from .stats import (peeking_warning, sample_size_per_group,
                    sequential_boundaries, two_proportion_ztest)


def experiment_result(conn: sqlite3.Connection) -> dict:
    counts = analytics.experiment_counts(conn, "activate")
    a, b = counts["A"], counts["B"]
    result = two_proportion_ztest(a["converted"], a["assigned"],
                                  b["converted"], b["assigned"])
    return {"counts": counts, "result": result}


def render_markdown(conn: sqlite3.Connection, ingest_summary: str = "") -> str:
    cohorts = analytics.cohort_retention(conn)
    funnel = analytics.funnel(conn)
    engagement = analytics.engagement(conn)
    revenue = analytics.revenue(conn)
    exp = experiment_result(conn)
    r = exp["result"]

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

    rolling = analytics.rolling_retention(conn)
    lines += ["## Rolling retention (active on any day in D0–DN)", "",
              "Range retention: a user counts if they had a session on "
              "any day from signup through day N. It answers 'did they "
              "come back at all in the window?', so it reads at or above "
              "the exact-day view and never falls as the window widens. "
              "A user counts only once the whole window has elapsed.",
              "",
              "| Window | " + " | ".join(f"D0–{d}" for d in rolling["windows_days"]) + " |",
              "|" + "---|" * (len(rolling["windows_days"]) + 1),
              "| Retained % | " + " | ".join(
                  "—" if v is None else f"{v:.1f}" for v in rolling["retention"]) + " |",
              "| Eligible users | " + " | ".join(
                  str(n) for n in rolling["eligible_users"]) + " |",
              ""]

    lines += ["## Funnel", "",
              "| Step | Users | From start | From previous | Drop-off |",
              "|---|---|---|---|---|"]
    for step in funnel:
        prev = "—" if step["conversion_from_previous"] is None \
            else f"{step['conversion_from_previous']:.1f}%"
        drop = "—" if step["drop_off"] is None else str(step["drop_off"])
        lines.append(f"| {step['step']} | {step['users']} | "
                     f"{step['conversion_from_start']:.1f}% | {prev} | {drop} |")

    lines += ["", "## Engagement", "",
              f"As of {engagement['as_of']}: DAU {engagement['dau']}, "
              f"WAU {engagement['wau']}, MAU {engagement['mau']}, "
              f"stickiness (DAU/MAU) {engagement['stickiness']}.",
              "", "## Revenue", "",
              f"Total ${revenue['total_revenue']:,.2f} from "
              f"{revenue['purchases']} purchases by {revenue['paying_users']} "
              f"paying users ({revenue['payer_conversion_pct']}% of signups). "
              f"ARPU ${revenue['arpu']}, ARPPU ${revenue['arppu']}, "
              f"average order ${revenue['avg_order_value']}.",
              "", "## A/B test: activation rate", "",
              f"Control A: {exp['counts']['A']['converted']}/"
              f"{exp['counts']['A']['assigned']} = {r.control_rate:.1%}. "
              f"Treatment B: {exp['counts']['B']['converted']}/"
              f"{exp['counts']['B']['assigned']} = {r.treatment_rate:.1%}.",
              f"Absolute diff {r.absolute_diff:+.2%} "
              f"(95% CI {r.ci_low:+.2%} to {r.ci_high:+.2%}), "
              f"relative lift {r.relative_lift_pct:+.1f}%, "
              f"z={r.z_statistic:.2f}, p={r.p_value:.4g}.",
              f"**Verdict:** {r.verdict()}",
              "",
              f"Planning: detecting a 2-point lift on a "
              f"{r.control_rate:.0%} baseline at 80% power needs "
              f"{sample_size_per_group(r.control_rate, 0.02):,} users/group. "
              f"Peeking daily for 10 days would inflate the false-positive "
              f"rate to ~{peeking_warning(10)['approx_false_positive_rate']:.0%} "
              f"at nominal 5% — pre-register and analyse once.",
              ""]

    srm = analytics.experiment_srm(conn)
    lines += ["## Randomisation check (sample ratio mismatch)", "",
              "Before any result above is read: the assignment counts "
              "are chi-square-tested against the configured 50/50 split. "
              "A mismatch would mean the randomisation (or its logging) "
              "is broken and no result from this experiment should be "
              "trusted until it is fixed. The alarm threshold is "
              "alpha=0.001 — assignment counts are large, so this is a "
              "data-quality gate, not an effect test.",
              "",
              f"Assigned: A {srm['observed'][0]:,}, B "
              f"{srm['observed'][1]:,} (expected "
              f"{srm['expected_counts'][0]:,.1f} each). "
              f"chi2={srm['chi_square']:.2f}, df="
              f"{srm['degrees_of_freedom']}, p={srm['p_value']:.4g}.",
              f"**Verdict:** {srm['verdict']}",
              ""]

    seq = sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], spending="obf")
    lines += ["## Sequential monitoring plan (Lan-DeMets, O'Brien-Fleming)", "",
              "If this experiment had to be watched while it ran, five "
              "equally spaced looks under an O'Brien-Fleming spending "
              "function would keep the total false-positive rate at 5% — "
              "at the price of these boundaries, far stricter than 1.96 "
              "early on. The demo experiment above was analysed once, at "
              "the end; this plan is not applied to it retroactively.",
              "",
              "| Look | Information | Alpha spent (cum.) | Reject if |z| ≥ |",
              "|---|---|---|---|"]
    for b in seq:
        lines.append(f"| {b.look} | {b.information_fraction:.0%} | "
                     f"{b.cumulative_alpha_spent:.4f} | {b.boundary_z:.3f} |")
    lines += [""]

    ratio = analytics.experiment_ratio(conn)
    rr = ratio["result"]
    lines += ["## A/B test: purchases per session (ratio metric, delta method)", "",
              "A ratio metric is not a proportion — its variance comes "
              "from both counts and their per-user correlation, estimated "
              "with the delta method over per-user (purchases, sessions) "
              "pairs. Population: users with at least one session "
              f"(A {ratio['users']['A']:,}, B {ratio['users']['B']:,}).",
              "",
              f"Control A: {rr.control_ratio:.3f} purchases/session. "
              f"Treatment B: {rr.treatment_ratio:.3f}.",
              f"Absolute diff {rr.absolute_diff:+.3f} "
              f"(95% CI {rr.ci_low:+.3f} to {rr.ci_high:+.3f}), "
              f"z={rr.z_statistic:.2f}, p={rr.p_value:.4g}.",
              f"**Verdict:** {rr.verdict()}",
              ""]

    seg = analytics.segment_experiment(conn)
    fmt = lambda v: "—" if v is None else f"{v:+.1%}"
    lines += ["## A/B test by cohort week (Simpson's-paradox check)", "",
              "Per-cohort activation rates, plus the pooled diff "
              "re-weighted onto the same cohort mix for both variants "
              "(direct standardization). A sign flip between the two "
              "diffs means the pooled headline is a mix artefact.",
              "",
              "| Cohort | A assigned | A rate | B assigned | B rate | Diff |",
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
