# RetentionLab walkthrough — defend every choice

## The 60-second story

"RetentionLab is a product analytics pipeline. Raw events come in messy —
duplicates, late arrivals, out of order — ingestion validates, dedupes, and
models them into an events fact table and a users dimension. On top of that,
SQL computes weekly cohort retention, funnel conversion, DAU/WAU/MAU, and
revenue, and a from-scratch statistics module runs the A/B test: z-test,
confidence interval, power planning, and a warning about peeking. The demo
data is synthetic and labeled as such, with a planted experiment effect the
stats module has to detect."

## Why synthetic data, and why say so loudly

Real product data is private; pretending otherwise would be fabrication.
The generator states its assumptions (activation 62% vs 68% by variant,
daily return probability decaying as base·e^(−age/21), ~1% duplicate
redelivery, ~2% of events arriving 3–5 days late). Because the truth is
planted, the analytics can be *verified*: the A/B module must find the
+6-point activation effect, and it does (+7.5 observed, p≈7e-7). That is a
stronger correctness story than unverifiable real data.

## Ingestion decisions

- **Dedupe by event_id, idempotent reruns.** Pipelines rerun; a pipeline
  that double-counts on rerun is broken. `INSERT OR IGNORE` on the primary
  key makes ingest safe to repeat — tested by ingesting twice.
- **Reject with reasons, never silently.** Unknown event types, negative
  amounts, naive timestamps are counted by reason in the ingest report.
  Silent drops hide upstream bugs; silent accepts corrupt metrics.
- **Late ≠ dropped.** Events arriving >48h after occurring are flagged
  `is_late` but included: metrics use event time. Dropping them would
  understate retention for offline-heavy users — a real bias in mobile
  analytics.
- **Users dimension rebuilt from events.** Cohort week, variant, and
  activation are derived, never hand-maintained, so they cannot drift.

## Metric definitions (where analytics usually goes wrong)

- **Cohort week = Monday of signup week** (SQLite:
  `date(ts,'weekday 0','-6 days')`). Sunday signups belong to the week that
  started the previous Monday — pinned by a fixture test.
- **Unelapsed weeks are `—`, not 0%.** The newest cohort has no week-11
  retention yet; charting 0% manufactures a fake retention crash.
- **Week 0 reads low** (~45% vs ~58% week 1) because a Friday signup has a
  3-day first week. Naming this partial-week effect is the difference
  between reading a cohort chart and misreading it.
- **Experiment denominators = everyone randomised.** Counting only users
  who returned breaks randomisation and biases the result.
- **Stickiness = DAU/MAU** over trailing windows ending at the latest
  event date, so the report is reproducible regardless of when it runs.

## Statistics, from scratch

- Normal CDF from `math.erf`; inverse CDF from Acklam's rational
  approximation plus one Newton step against the exact CDF (near machine
  precision; round-trip tested).
- **Pooled SE for the test, unpooled for the CI.** Under the null there is
  one true rate (pool it); the CI makes no null assumption (don't pool).
  Mixing these up is a common interview trap.
- Known-value anchors: 100/1000 vs 130/1000 → z=2.103, p=0.0355;
  baseline 10%, MDE 2 points, 80% power → 3,841/group.
- **Peeking:** checking daily for 10 days at α=0.05 inflates false
  positives to ~40% (independence approximation; correlated looks make it
  somewhat less, still far above 5%). The module warns and gives the
  Bonferroni fix; proper alpha-spending is named as future work.

## What I would do next at scale

dbt models + Airflow scheduling, warehouse (DuckDB/Postgres) with
partitioned events, CUPED variance reduction and ratio-metric delta method
for experiments, day-0-anchored retention alongside calendar cohorts, and
segment breakdowns (platform, acquisition channel) with Simpson's-paradox
checks before trusting any aggregate lift.
