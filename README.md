# RetentionLab

**Know whether users stay, where they drop off, and whether a change actually worked.**

RetentionLab is a product analytics pipeline: it ingests raw product events,
cleans and models them, and answers the three questions every product team
asks — *are cohorts retaining, where does the funnel leak, and did the
experiment move the metric?* Cohort retention matrices, funnel conversion,
DAU/WAU/MAU stickiness, revenue/ARPU, and A/B test statistics implemented
from scratch, served through a FastAPI dashboard and a one-command CLI report.

> **Honest data note:** the demo dataset is **synthetic** — a seeded
> generator with stated assumptions and a planted experiment effect. It
> mimics the shape of real event data (duplicates, late arrivals,
> out-of-order delivery, retention decay) so the pipeline can be exercised
> and tested. No number here describes a real business.

## Demo (30 seconds)

```bash
pip install -e .
python -m retentionlab demo
```

Real captured output (seed 42, 4,000 synthetic users, 12 weeks):

```
Ingestion: received=25822 inserted=25560 duplicates=262 late=530 rejected=0

Cohort retention (% of cohort with a session that week)
2026-09-07  users=237   W0 45.1  W1 58.6  W2 51.5  W4 35.0  W8 12.2  W11 6.3
2026-09-14  users=251   W0 48.6  W1 58.2  W2 56.6  W4 39.4  W8 17.1
... (12 weekly cohorts; unelapsed weeks shown as —, never 0%)

Day-anchored retention (exact day since signup, per-day censoring):
  D0 9.7  D1 25.3  D3 23.9  D7 20.4  D14 14.6  D30 7.1  D60 2.3
  (D1 > D0 because activation takes hours — the first session often
  lands the next day; the calendar W0 above mixes both effects)

Rolling retention (active on any day from signup through day N):
  D0 9.7  D0-1 32.3  D0-3 51.1  D0-7 60.7  D0-14 63.3  D0-30 64.4
  D0-60 67.3 — same eligible users per window as the exact-day view
  (rolling answers "came back at all in the window?", so it reads
  higher and never falls as the window widens; D0-7 60.7% vs the
  exact-day D7 20.4% is the definition difference, not a discrepancy)

Funnel: signup 3999 (100%) -> activate 2595 (64.9%) -> purchase 763 (19.1%)
Engagement: DAU 162, WAU 1250, MAU 2212, stickiness 0.073
Revenue: $32,128.57, ARPU $8.03, ARPPU $42.11

A/B test (activation): A 61.1% vs B 68.6%, diff +7.48%
  (95% CI +4.53% to +10.43%), relative lift +12.2%, z=4.95, p=7.3e-07

Randomisation check (sample ratio mismatch, chi-square): assigned
  A 1,986 / B 2,013 against the configured 50/50 split (expected
  1,999.5 each) — chi2=0.18, p=0.67, no mismatch at the strict
  alpha=0.001 alarm threshold. A split that is not the configured
  split means the randomisation is broken and no result should be
  trusted until it is fixed, so this gate runs before results are read

Sequential plan (Lan-DeMets alpha-spending, O'Brien-Fleming, 5 equally
  spaced looks): reject only if |z| ≥ 4.383 / 3.099 / 2.556 / 2.258 /
  2.060 at 20/40/60/80/100% of the planned sample — peeking at the
  fixed 1.96 line would inflate false positives, these boundaries keep
  the total at 5%. (Plan only: the demo test was analysed once, at
  the end; also served at /metrics/experiment-sequential)

Segment check (experiment by cohort week): crude diff +7.5%,
  standardized diff (both variants re-weighted onto the same cohort
  mix) +7.4% — no Simpson's reversal; the headline is not a mix artefact

Ratio metric (purchases per session, delta method): A 0.053 vs
  B 0.058, diff +0.004 (95% CI -0.003 to +0.011), p=0.22 — not
  significant: B activates more users, but purchases per session do
  not measurably move. A ratio's variance comes from both counts
  and their per-user correlation, not a proportion formula
```

Dashboard + API:

```bash
uvicorn retentionlab.api:app --app-dir src   # http://127.0.0.1:8000
```

Endpoints: `/metrics/cohorts`, `/metrics/retention-anchored`,
`/metrics/retention-rolling`,
`/metrics/funnel`, `/metrics/engagement`,
`/metrics/revenue`, `/metrics/experiment`,
`/metrics/experiment-segments`, `/metrics/experiment-ratio`,
`/metrics/experiment-sequential`, `/metrics/experiment-srm`,
`/metrics/daily-activity`, `/health`.
The dashboard is one
static page with hand-rolled inline SVG — no CDN, works offline.

Incremental model (`daily_activity`, dbt-style watermark + lookback):

```bash
python -m retentionlab demo --db demo.db   # seed a file-backed store
python -m retentionlab build-daily --db demo.db
python -m retentionlab build-daily --db demo.db   # second run: incremental
```

Real captured output (seed 42 demo data, 85 modeled days):

```
model=daily_activity mode=full days_rebuilt=85 rows_written=85 watermark=None -> 2026-11-30
model=daily_activity mode=incremental days_rebuilt=4 rows_written=4 watermark=2026-11-30 -> 2026-11-30
```

The first build models every day; later builds only rebuild the days
from `watermark − 3 days` onward, so late-arriving events (flagged at
>48h in ingestion) still land in the model. An event later than the
lookback is the honest exception — it needs `--full-refresh`, and the
tests pin that behaviour down rather than hiding it.

## Architecture

```mermaid
flowchart LR
    G[Event generator<br/>seeded, synthetic] -->|raw stream:<br/>dupes, late, shuffled| I[Ingestion<br/>validate · dedupe · flag late]
    I --> E[(events fact table<br/>SQLite)]
    I --> U[(users dimension<br/>cohort week, variant)]
    E --> A[Analytics SQL<br/>cohorts · funnel · DAU/WAU/MAU · revenue]
    E --> M[(daily_activity model<br/>incremental: watermark + lookback)]
    U --> A
    A --> S[A/B statistics<br/>z-test · CI · power · peeking]
    A --> R[CLI markdown report]
    A --> F[FastAPI + dashboard]
    S --> R
    S --> F
```

Design choices that matter:

- **Idempotent ingestion.** `event_id` primary key + `INSERT OR IGNORE`:
  rerunning the pipeline inserts nothing twice. Bad rows are rejected with
  counted reasons, never silently dropped. Late events (>48h) are accepted
  and flagged — event time drives metrics, arrival time drives data quality.
- **Modeled, not just stored.** A `users` dimension (cohort week = Monday of
  signup week, experiment variant, activation time) is rebuilt from events
  after each ingest, so it cannot drift from the fact table.
- **Incremental where it pays.** `daily_activity` (per-day active users,
  sessions, purchases, revenue) is built dbt-style in `models.py`: a
  watermark records the latest modeled day and each run rebuilds only
  `watermark − 3 days` onward, which is exactly the window late events
  can still change. Inside that window an incremental run is proven
  equal to a full refresh in tests; outside it, only `--full-refresh`
  corrects the day — the standard incremental tradeoff, stated rather
  than smoothed over.
- **Metric definitions are explicit.** Retained = ≥1 session that week;
  unelapsed cohort weeks report `—`, not 0%; experiment denominators count
  everyone randomised, not just users who came back.
- **Statistics from scratch.** Two-proportion z-test (pooled SE for the
  test, unpooled for the CI), inverse normal CDF via rational approximation
  + Newton refinement, sample-size/power planning, a sequential-peeking
  warning, Lan-DeMets alpha-spending boundaries (O'Brien-Fleming and
  Pocock spending functions, solved by recursive numerical integration
  and pinned to the published five-look table), and CUPED variance
  reduction (pooled theta, pre-experiment covariate only), plus a chi-square sample-ratio-mismatch check on the assignment counts (chi-square survival function from scratch via the incomplete gamma function). Pinned against published calculator values and
  hand-computed fixtures in tests.
- **Zero-infrastructure core.** Generator, ingestion, analytics, and stats
  are Python stdlib + SQLite; FastAPI is only the serving layer. Every query
  is plain SQL that ports to Postgres/DuckDB.

## What this demonstrates (mapped to data-role job descriptions)

| JD ask | Where it lives here |
|---|---|
| SQL for product analytics | `analytics.py` — cohort matrix, day-anchored exact-day and rolling range retention with censoring, funnel, DAU/WAU/MAU, ARPU in plain SQL |
| Python data pipelines / ETL | `generator.py` → `ingestion.py` → modeled tables, idempotent reruns |
| Data modeling | Events fact table + users dimension, cohort-week derivation; incremental `daily_activity` model (watermark + lookback rebuild, full-refresh fallback) in `models.py` |
| Data quality | Schema validation with rejection reasons, dedupe, late-event flagging |
| Experimentation / A/B testing | `stats.py` — z-test, CIs, power/sample-size, peeking guardrails, Lan-DeMets alpha-spending sequential boundaries, CUPED variance reduction, delta-method ratio metrics, chi-square sample-ratio-mismatch (SRM) randomisation check; `analytics.segment_experiment` — per-cohort rates with a standardized-diff Simpson's-paradox check; `analytics.experiment_ratio` — purchases-per-session by variant; `analytics.experiment_srm` — SRM at `/metrics/experiment-srm` |
| Metrics & product sense | Retention vs. partial-week effects, stickiness, funnel drop-off |
| Dashboards / reporting | FastAPI endpoints, SVG dashboard, markdown report generator |
| Testing & CI | Hand-computed fixture tests, known-value stats tests, GitHub Actions |

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

Cohort/funnel/revenue numbers are asserted against a hand-computed fixture;
statistics against published values (e.g. 100/1000 vs 130/1000 → z=2.103,
p=0.0355; baseline 10% + 2-point MDE → 3,841 users/group at 80% power).

## Limitations (stated plainly)

- Demo data is synthetic with assumed behaviour parameters; the pipeline is
  the product, not the numbers.
- SQLite, single-node: right for a portfolio/demo, not a warehouse. The SQL
  is written to port, and `daily_activity` is modeled incrementally
  (watermark + lookback, above), but there is no partitioning or
  orchestration yet (dbt/Airflow would be the next step at scale), and an
  event arriving after its day leaves the lookback window is only
  corrected by a full refresh.
- Segment checks cover cohort week only — the users dimension has no
  platform or acquisition-channel field, and inventing one for the demo
  would be fabrication. The Simpson check standardizes onto the pooled
  cohort mix; it does not adjust for anything unmeasured.
- A/B module covers binary metrics, CUPED for continuous/binary
  outcomes, and ratio metrics via the delta method (`stats.ratio_ab_test`,
  applied to purchases per session at `/metrics/experiment-ratio`).
  The ratio population is users with at least one session — a user
  with no sessions has no defined purchases-per-session and is not
  silently counted as zero. CUPED (`stats.cuped_ab_test`) is library-level, not applied to
  the demo experiment: demo users are randomised at signup, so they have
  no pre-experiment covariate, and inventing one would be fabrication.
  Sequential monitoring is solved with Lan-DeMets alpha-spending
  boundaries (`stats.sequential_boundaries`, O'Brien-Fleming and
  Pocock spending), computed by recursive numerical integration on a
  0.02-step Brownian grid — boundaries are accurate to roughly ±0.02
  against published tables, not to machine precision. The plan is only
  valid when its looks and spending function are chosen independently
  of the results; the demo experiment was analysed once, so the plan
  in the report is shown as a plan, never applied retroactively.
- The SRM check (`stats.sample_ratio_mismatch`) tests only the
  assignment *counts* against the configured proportions — a pass is
  consistency with the configured split, never proof the randomisation
  is correct (a bug that swaps variants after assignment, for example,
  keeps the counts perfect). Expected counts under 5 are refused,
  because the chi-square approximation cannot support a p-value there.
- Week-0 retention reads low because late-week signups have a partial first
  week; two signup-anchored views complement it — exact-day
  (`/metrics/retention-anchored`, active on exactly day N) and rolling
  (`/metrics/retention-rolling`, active on any day in D0–DN). They answer
  different questions and must never be mixed in one chart: on the demo
  data D0–7 rolling reads 60.7% where exact-day D7 reads 20.4%.

## License

MIT
