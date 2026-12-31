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
  Bonferroni fix; proper alpha-spending is implemented below.

## Sequential boundaries — Lan-DeMets alpha-spending (added after the ratio metric)

- **The problem it solves:** a team that must watch an experiment while
  it runs cannot reuse the fixed-sample 1.96 line at every look — each
  reuse spends false-positive budget nobody accounted for. A spending
  function decides *in advance* how the total α=0.05 is rationed over
  information time (fraction of planned sample observed).
- **Two shapes, two philosophies:** O'Brien-Fleming spending
  (2·(1−Φ(z_{α/2}/√t))) spends almost nothing early — five equally
  spaced looks get boundaries 4.383, 3.099, 2.556, 2.258, 2.060, so an
  early stop needs overwhelming evidence and the final look barely
  pays for the peeks. Pocock spending (α·ln(1+(e−1)t)) spends steadily
  — boundaries stay near 2.41 at every look: easier to stop early,
  stricter at the end.
- **Why the boundaries need recursion, not a formula:** sequential
  z-statistics are correlated — look 3's statistic contains looks 1–2's
  data — so each boundary must be solved against the *joint*
  distribution. `sequential_boundaries` carries the surviving
  statistic's density through the Armitage-McPherson-Rowe recursion in
  Brownian-motion space (each look convolves the surviving density
  with the Gaussian increment) and bisects the boundary until the
  truncated tail mass equals that look's spending increment.
- **Verification, not vibes:** one look returns exactly the
  fixed-sample 1.96; five OBF looks reproduce the published Lan-DeMets
  table to ±0.03; Pocock looks come out near-constant, as they should.
  The grid (0.02 steps over [−5, 5]) caps accuracy at roughly ±0.02 —
  stated, not hidden.
- **The discipline is part of the feature:** boundaries protect α only
  if look times and the spending function are chosen independently of
  the results. The demo experiment was analysed once, at the end, so
  the report (`## Sequential monitoring plan`) and
  `GET /metrics/experiment-sequential` present the five-look plan as a
  plan — it is never back-applied to the demo's z=4.95 to claim an
  early stop that never happened. `sequential_decision` applies a
  plan to observed looks: a fixed-test-significant z=2.1 at half the
  information does *not* stop an OBF plan (boundary ≈2.77), and the
  tests pin exactly that restraint.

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

## Rolling (range) retention (added after the exact-day view)

- **A third definition, on purpose:** retained in window N = at least one
  session on any day from signup (D0) through signup + N, inclusive
  (`analytics.rolling_retention`, `GET /metrics/retention-rolling`).
  Exact-day asks "were they active on day 7 itself?"; rolling asks "did
  they come back at all in their first week?" — the question most
  onboarding discussions actually mean.
- **Two properties are test-pinned, not just expected:** rolling values
  are non-decreasing as the window widens (widening can only add users),
  and rolling at N is always >= exact-day at N on the same data. The
  hand-computed fixture pins the actual numbers (D0 50%, D0–1 75%,
  D0–7 75% on four users), including the window-30 censoring case.
- **Censoring is stricter than it looks:** a user enters window N's
  denominator only once the *whole* window has elapsed
  (signup + N ≤ latest event date) — the same rule as exact-day, so the
  eligible counts match across views window-for-window (demo: 3,999 /
  3,874 / 3,609 / 3,188 / 2,298 / 924). Counting a user in D0–30 before
  their day 30 exists would understate the rate by construction.
- **Demo gap is the lesson:** D0–7 rolling reads 60.7% vs exact-day
  D7 20.4% on identical data. Neither is "the retention number" —
  quoting one without naming the definition is how dashboards mislead.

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

## Segment breakdowns + Simpson's-paradox check (added after CUPED)

- **Why:** an aggregate lift can be a mix artefact. If variant B lands
  mostly in a hard cohort week and A mostly in an easy one, the pooled
  diff can point the opposite way from every single cohort — Simpson's
  paradox. "The experiment worked" is not a safe sentence until the
  segment view has been checked against the headline.
- **What `segment_experiment` does:** per cohort week it reports each
  variant's assigned/converted counts and activation rate, then two
  aggregate diffs — the crude pooled diff, and a *standardized* diff
  (direct standardization: each variant's per-cohort rates re-weighted
  by the pooled cohort mix, so both variants are scored on the same
  population). `reversal` is true only when both diffs are non-zero and
  disagree in sign.
- **The fixture that proves it:** easy cohort A 90/100, B 10/10; hard
  cohort A 0/10, B 10/100. B wins both cohorts by 10 points, yet pooled
  A (81.8%) crushes pooled B (18.2%) — crude diff −63.6 points.
  Standardized: A 45%, B 55%, diff +10 points. The check flags the
  reversal and names both cohorts as opposing segments.
- **Honest edges:** a segment where a variant has no users reports a
  `None` rate (never 0%) and is excluded from standardization, with its
  user count reported; segments under 30 users are shown but never
  flagged as opposing, because a handful of users can flip a sign by
  chance. Only cohort week is segmented — the users dimension has no
  platform/channel field, and inventing one would be fabrication.
- **On the demo data** (seed 42) the planted effect is uniform, and the
  check says so: crude +7.5%, standardized +7.4%, no reversal. A check
  that only ever fires is a check nobody trusts; reporting the quiet
  result is part of the evidence.

## Incremental modeling (`models.py`)

- **The pattern:** warehouses don't rebuild derived tables end to end on
  every run. `daily_activity` (per-day active users, sessions, purchases,
  revenue) keeps a **watermark** — the latest day fully modeled — in
  `model_state`, and an incremental run deletes and re-derives only the
  days from `watermark − lookback_days` (default 3) onward. This is the
  shape of dbt's incremental materialization with an insert-overwrite
  merge, implemented in plain SQL so the mechanics are visible.
- **Why the lookback exists:** ingestion accepts events up to and past
  48h late. A naive "only new days" incremental build would silently
  freeze those late events out of every already-modeled day. Three days
  of lookback covers the flagged-late horizon with a day to spare, at
  the cost of rebuilding 4 days per run instead of 1.
- **The proof:** a test builds a small fixture by hand, adds a new day
  plus a late event inside the lookback, runs incrementally, and asserts
  the table is identical to a from-scratch full refresh of the same
  facts. A second incremental run over unchanged data changes nothing
  (idempotent, like ingestion).
- **The honest failure mode, pinned by a test:** an event that arrives
  after its day has left the lookback window is *not* picked up
  incrementally — the modeled day stays stale until
  `build_daily_activity(full_refresh=True)` (CLI: `--full-refresh`).
  That bounded-staleness tradeoff is the real price of incremental
  models; the test documents it instead of the code pretending
  otherwise.
- **On the demo data** (seed 42): first build models 85 days
  (`mode=full … watermark=None -> 2026-11-30`); the next run rebuilds
  only 4 (`mode=incremental days_rebuilt=4`). Served at
  `GET /metrics/daily-activity` and built from the CLI with
  `python -m retentionlab build-daily --db <file>`.

## Sample ratio mismatch — the randomisation check (added after the sequential boundaries)

- **Why it gates everything else:** every A/B number in this project
  assumes users were randomised as configured (here, 50/50). If the
  observed split is far from the configured one, the randomisation —
  or the logging of it — is broken, and broken randomisation biases
  every downstream metric in a direction nobody can sign. Checking
  the split is therefore the first thing an experimentation platform
  does, before any effect is read.
- **The test:** chi-square goodness of fit over the assignment
  counts, chi2 = sum((O − E)^2 / E) with E from the *configured*
  proportions (never fitted from the observed counts — that would
  pass by construction), df = groups − 1. The p-value needs the
  chi-square survival function, implemented from scratch in
  `stats.chi_square_sf` as the regularized upper incomplete gamma
  (series below the crossover, continued fraction above it), pinned
  to published percentiles (df=1: 3.841 → 0.05; df=5: 11.070 → 0.05;
  df=2 is exactly exp(−x/2)).
- **Why alpha = 0.001, not 0.05:** SRM is a data-quality alarm, not
  an effect claim. Assignment counts are in the thousands, so a
  trivial, harmless imbalance clears 0.05 easily — the tests show a
  540/460 split flags at 0.05 but not at 0.001, while a genuinely
  broken 600/400 split (chi2 = 40) flags at either. A false alarm
  costs an investigation; a missed SRM costs a wrong ship decision,
  so the alarm is set strict.
- **Honest edges:** expected counts under 5 are refused (the
  chi-square approximation cannot support a p-value there), and a
  pass means only "counts consistent with the configuration" — a bug
  that swaps variant labels after assignment leaves the counts
  perfect and this check blind. It is one gate, not a proof.
- **On the demo data** (seed 42): A 1,986 / B 2,013 against 1,999.5
  expected each — chi2 = 0.18, p = 0.67, no mismatch. Served at
  `GET /metrics/experiment-srm`, in the CLI report ahead of the
  sequential plan, and on the dashboard.

## What I would do next at scale

dbt models + Airflow scheduling (the in-project incremental model above
is the pattern, hand-rolled), warehouse (DuckDB/Postgres) with
partitioned events, and more segment fields (platform, acquisition
channel) once the event schema honestly carries them. (Shipped since
this list was written: the ratio-metric delta method and the
range/rolling retention variant.)

## Ratio metrics with the delta method (added after the segment check)

- **Why a ratio is not a proportion:** purchases per session is a ratio
  of two random totals. Its variance depends on the variance of both
  counts *and* on how they move together per user — heavy users have
  more sessions and more purchases. Running the two-proportion z-test
  on it, or treating the aggregate ratio as a simple mean, gets the
  standard error wrong in a direction you cannot sign in advance.
- **The delta method, in one line:** for R = mean(Y)/mean(X), form the
  per-user linearized variable psi = Y − R·X; then
  Var(R) ≈ Var(psi) / (n · mean(X)²). `stats.ratio_ab_test` takes
  per-user (numerator, denominator) pairs — never just the two totals,
  because the totals have thrown away the joint variation the method
  needs. Users are the randomization unit, so per-user pairs are also
  the unit the experiment actually randomized.
- **The population choice is stated, not hidden:** purchases per
  session is undefined for a user with zero sessions, so
  `analytics.experiment_ratio` includes only users with ≥1 session
  (demo: A 1,166 of ~2,000 assigned, B 1,341) and reports those counts
  next to the result. Counting them as 0 would silently change the
  metric being tested.
- **Sanity anchor, pinned by a test:** when every denominator is 1,
  the ratio collapses to the ordinary per-user mean and psi collapses
  to Y − mean(Y) — the delta method must (and does) reproduce the
  familiar mean-difference case.
- **On the demo data the honest answer is "no effect found":**
  A 0.053 vs B 0.058 purchases/session, diff +0.004 (95% CI −0.003 to
  +0.011), p=0.22. Variant B's planted effect is on *activation*, and
  the ratio check correctly refuses to invent a downstream purchase
  effect from it — the same discipline as the Simpson check reporting
  "no reversal" on this data.
