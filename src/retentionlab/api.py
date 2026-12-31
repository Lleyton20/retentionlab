"""FastAPI metrics service + dashboard.

    uvicorn retentionlab.api:app --app-dir src

On startup with an empty store it seeds the synthetic demo dataset, so the
dashboard works immediately. The dashboard is one static HTML page with
hand-rolled inline SVG — no CDN, no build step, works offline.
"""

from __future__ import annotations

import html
import os
import sqlite3

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from . import analytics, models
from .generator import generate
from .ingestion import ingest
from .report import experiment_result
from .store import connect

app = FastAPI(title="RetentionLab", version="0.1.0")
_conn: sqlite3.Connection | None = None


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = connect(os.environ.get("RETENTIONLAB_DB", ":memory:"))
        if _conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0:
            ingest(_conn, generate().events)
    return _conn


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "data": "synthetic"}


@app.get("/metrics/cohorts")
def cohorts() -> list[dict]:
    return analytics.cohort_retention(get_conn())


@app.get("/metrics/retention-anchored")
def retention_anchored() -> dict:
    return analytics.anchored_retention(get_conn())


@app.get("/metrics/retention-rolling")
def retention_rolling() -> dict:
    return analytics.rolling_retention(get_conn())


@app.get("/metrics/funnel")
def funnel() -> list[dict]:
    return analytics.funnel(get_conn())


@app.get("/metrics/engagement")
def engagement() -> dict:
    return analytics.engagement(get_conn())


@app.get("/metrics/revenue")
def revenue() -> dict:
    return analytics.revenue(get_conn())


@app.get("/metrics/daily-activity")
def daily_activity() -> dict:
    conn = get_conn()
    report = models.build_daily_activity(conn)
    return {"model": report.model, "mode": report.mode,
            "watermark_day": report.watermark_after,
            "days": models.daily_activity(conn)}


@app.get("/metrics/experiment-segments")
def experiment_segments() -> dict:
    return analytics.segment_experiment(get_conn())


@app.get("/metrics/experiment-ratio")
def experiment_ratio() -> dict:
    exp = analytics.experiment_ratio(get_conn())
    r = exp["result"]
    return {"numerator_event": exp["numerator_event"],
            "denominator_event": exp["denominator_event"],
            "users": exp["users"], "control_ratio": r.control_ratio,
            "treatment_ratio": r.treatment_ratio,
            "absolute_diff": r.absolute_diff,
            "relative_lift_pct": r.relative_lift_pct,
            "z_statistic": r.z_statistic, "p_value": r.p_value,
            "ci": [r.ci_low, r.ci_high], "significant": r.significant,
            "verdict": r.verdict()}


@app.get("/metrics/experiment-sequential")
def experiment_sequential(looks: int = 5, spending: str = "obf") -> dict:
    """Lan-DeMets alpha-spending plan for monitoring an experiment.

    Returns the boundary for each of ``looks`` equally spaced looks:
    reject only if that look's |z| reaches its boundary, and the total
    false-positive rate stays at alpha. This is a plan for a future
    monitored run — the demo experiment was analysed once, at the end.
    """
    from fastapi import HTTPException

    from .stats import sequential_boundaries

    if not 1 <= looks <= 20:
        raise HTTPException(status_code=422,
                            detail="looks must be between 1 and 20")
    fractions = [(i + 1) / looks for i in range(looks)]
    try:
        bounds = sequential_boundaries(fractions, spending=spending)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"spending": spending, "alpha": 0.05, "looks": looks,
            "boundaries": [
                {"look": b.look,
                 "information_fraction": b.information_fraction,
                 "cumulative_alpha_spent": round(b.cumulative_alpha_spent, 5),
                 "boundary_z": round(b.boundary_z, 3),
                 "nominal_p": round(b.nominal_p, 5)} for b in bounds]}


@app.get("/metrics/experiment-srm")
def experiment_srm() -> dict:
    return analytics.experiment_srm(get_conn())


@app.get("/metrics/experiment")
def experiment() -> dict:
    exp = experiment_result(get_conn())
    r = exp["result"]
    return {"counts": exp["counts"], "control_rate": r.control_rate,
            "treatment_rate": r.treatment_rate,
            "absolute_diff": r.absolute_diff,
            "relative_lift_pct": r.relative_lift_pct,
            "z_statistic": r.z_statistic, "p_value": r.p_value,
            "ci": [r.ci_low, r.ci_high], "significant": r.significant,
            "verdict": r.verdict()}


def _cohort_table(conn: sqlite3.Connection) -> str:
    rows = []
    for cohort in analytics.cohort_retention(conn):
        cells = []
        for value in cohort["retention"]:
            if value is None:
                cells.append('<td class="na">—</td>')
            else:
                # Green intensity scales with retention; text stays readable.
                alpha = min(value / 70, 1) * 0.75
                cells.append(
                    f'<td style="background:rgba(22,163,74,{alpha:.2f})">'
                    f"{value:.0f}</td>")
        rows.append(f"<tr><td>{html.escape(cohort['cohort_week'])}</td>"
                    f"<td>{cohort['users']}</td>{''.join(cells)}</tr>")
    header = "".join(f"<th>W{w}</th>" for w in range(12))
    return (f"<table><tr><th>Cohort</th><th>Users</th>{header}</tr>"
            + "".join(rows) + "</table>")


def _anchored_line(conn: sqlite3.Connection) -> str:
    anchored = analytics.anchored_retention(conn)
    parts = []
    for day, value in zip(anchored["offsets_days"], anchored["retention"]):
        parts.append(f"D{day}: {'—' if value is None else f'{value:.1f}%'}")
    return " · ".join(parts)


def _rolling_line(conn: sqlite3.Connection) -> str:
    rolling = analytics.rolling_retention(conn)
    parts = []
    for day, value in zip(rolling["windows_days"], rolling["retention"]):
        parts.append(f"D0–{day}: {'—' if value is None else f'{value:.1f}%'}")
    return " · ".join(parts)


def _segment_line(conn: sqlite3.Connection) -> str:
    seg = analytics.segment_experiment(conn)
    crude, std = seg["crude"]["diff"], seg["standardized"]["diff"]
    fmt = lambda v: "—" if v is None else f"{v:+.1%}"
    verdict = ("REVERSAL: the pooled result flips after standardizing "
               "for cohort mix — trust the segments."
               if seg["reversal"] else
               "No reversal: the standardized diff keeps the pooled "
               "diff's sign.")
    return (f"Crude B−A {fmt(crude)} · standardized B−A {fmt(std)} "
            f"across {len(seg['segments'])} cohort weeks. {verdict}")


def _funnel_svg(conn: sqlite3.Connection) -> str:
    steps = analytics.funnel(conn)
    max_users = max((s["users"] for s in steps), default=1) or 1
    bars = []
    for i, step in enumerate(steps):
        width = 520 * step["users"] / max_users
        y = i * 44
        bars.append(
            f'<rect x="110" y="{y}" width="{width:.0f}" height="32" rx="4" '
            f'fill="#2563eb"/>'
            f'<text x="0" y="{y + 21}">{html.escape(step["step"])}</text>'
            f'<text x="{118 + width:.0f}" y="{y + 21}">'
            f'{step["users"]} ({step["conversion_from_start"]:.1f}%)</text>')
    return f'<svg width="760" height="{len(steps) * 44}" role="img">' \
           + "".join(bars) + "</svg>"


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    conn = get_conn()
    eng = analytics.engagement(conn)
    rev = analytics.revenue(conn)
    exp = experiment_result(conn)
    r = exp["result"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>RetentionLab — product analytics (synthetic data)</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#111}}
table{{border-collapse:collapse;font-size:.85rem}}
td,th{{border:1px solid #ddd;padding:.3rem .45rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}
.na{{color:#999}} .cards{{display:flex;gap:1rem;flex-wrap:wrap}}
.card{{border:1px solid #ddd;border-radius:.5rem;padding:1rem;min-width:10rem}}
.card b{{font-size:1.4rem;display:block}}
</style></head><body>
<h1>RetentionLab</h1>
<p>Product analytics on <strong>synthetic</strong> seeded data — cohorts,
funnel, engagement, revenue, and an A/B test with a planted effect.</p>
<div class="cards">
<div class="card">DAU<b>{eng['dau']}</b>as of {eng['as_of']}</div>
<div class="card">MAU<b>{eng['mau']}</b>stickiness {eng['stickiness']}</div>
<div class="card">Revenue<b>${rev['total_revenue']:,.0f}</b>ARPU ${rev['arpu']}</div>
<div class="card">A/B activation<b>{r.control_rate:.1%} → {r.treatment_rate:.1%}</b>
p={r.p_value:.4g}</div>
</div>
<h2>Cohort retention (% active)</h2>{_cohort_table(conn)}
<h2>Day-anchored retention (exact day since signup)</h2>
<p>{_anchored_line(conn)}</p>
<h2>Rolling retention (active on any day in the window)</h2>
<p>{_rolling_line(conn)}</p>
<h2>Experiment by cohort week (Simpson check)</h2>
<p>{_segment_line(conn)}</p>
<h2>Randomisation check (sample ratio mismatch)</h2>
<p>{html.escape(analytics.experiment_srm(conn)['verdict'])}</p>
<h2>Funnel</h2>{_funnel_svg(conn)}
<p>{html.escape(r.verdict())}</p>
</body></html>"""
