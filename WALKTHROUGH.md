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

## Day-anchored retention (added after the calendar cohorts)

- **Why a second view:** the calendar matrix anchors everyone to a Monday,
  so week 0 is 1–7 days long depending on signup day — that is why W0
  (~45%) reads below W1 (~58%). Anchoring to each user's own signup day
  removes the artefact: retained at day N = a session on exactly
  signup_date + N (classic exact-day retention, stated plainly — a range
  variant would answer a different question and read higher).
- **Censoring is per offset.** A user enters day N's denominator only
  once that day has fully elapsed (signup_date + N ≤ latest event date);
  unreached days are `—`, never 0%. In the demo this is visible: D60 has
  924 eligible users of 3,999, because only early cohorts have lived 60
  days. Using all 3,999 as every denominator would manufacture a fake
  late-retention crash — the same lie as unelapsed cohort weeks, one
  level down.
- **The demo's D1 (25.3%) beats D0 (9.7%)** and that is real signal, not
  a bug: activation takes hours (mean ~6h in the generator), so the
  first session often lands the day after signup. Reading that correctly
  is the point of having both views.

## CUPED variance reduction (added after the basic A/B module)

- **The idea (Deng, Xu, Kohavi & Walker, 2013):** if each user has a
  covariate X measured *before* randomisation that correlates with the
  outcome Y, analyse Y_adj = Y − θ(X − mean X) with θ = Cov(Y,X)/Var(X)
  instead of Y. The part of Y's noise that X explains is subtracted out,
  so the confidence interval narrows by roughly the squared correlation
  — the same effect is detectable with fewer users.
- **Why it stays unbiased:** randomisation makes E[X] equal in both
  groups, so E[Y_adj] still differs only by the treatment effect.
  Centring on the *pooled* mean preserves the overall outcome mean
  exactly (the adjustments sum to zero — pinned by a test).
- **θ is estimated once, pooled, never per group.** Per-group θs would
  re-centre each group on itself and shrink a real effect toward zero.
- **The validity condition is the interview answer:** X must be
  pre-experiment. A covariate measured after assignment can itself be
  changed by the treatment, and adjusting for it would absorb part of
  the effect and bias the estimate. The code cannot detect when X was
  measured, so the contract is stated in the docstring, not hidden.
- **Honest scope:** the demo experiment does *not* use CUPED — its users
  are randomised at signup and have no pre-period, so there is no real
  covariate to adjust with. CUPED is verified instead on hand-computed
  fixtures (Y = 2X → θ = 2; X = Y → variance falls 100% and the diff is
  exactly 0) and a seeded simulation (Y = 0.8X + noise, +0.5 effect:
  θ ≈ 0.8 recovered, effect recovered, pooled within-group variance
  cut by more than 40%, CI narrower than the raw test's).
- A constant covariate returns θ = 0 (no adjustment) instead of dividing
  by zero — a covariate with no variation explains nothing.

## What I would do next at scale

dbt models + Airflow scheduling, warehouse (DuckDB/Postgres) with
partitioned events, ratio-metric delta method for experiments, a
range/rolling retention variant alongside the two existing views, and
segment breakdowns (platform, acquisition channel) with
Simpson's-paradox checks before trusting any aggregate lift.
