"""A/B test statistics, implemented from scratch (stdlib math only).

Why from scratch: an analyst who cannot derive a z-test cannot defend one
in a review. Everything here is built on math.erf; the inverse normal CDF
uses the Acklam rational approximation (|error| < 1.2e-9). Tests pin the
results against published calculator values.

Covered: two-proportion z-test (pooled SE for the test, unpooled SE for the
confidence interval — the standard pairing), relative lift, sample-size /
power planning, a sequential-peeking warning, because checking a test
daily until it "turns significant" is how false positives ship, CUPED
variance reduction for experiments that have a pre-experiment covariate,
a delta-method test for ratio metrics (purchases per session and
friends), whose variance is not a proportion's variance, and
Lan-DeMets alpha-spending sequential boundaries (O'Brien-Fleming and
Pocock spending functions), so a test that must be monitored while it
runs can peek without inflating its false-positive rate, and a
chi-square sample-ratio-mismatch (SRM) check on the assignment counts
themselves, because a split that is not the split the experiment was
configured with invalidates every result downstream of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's approximation)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285984469534e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
              ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    # One Newton refinement against the exact erf-based CDF takes the
    # approximation to near machine precision.
    pdf = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return x - (norm_cdf(x) - p) / pdf


@dataclass
class ABResult:
    control_rate: float
    treatment_rate: float
    absolute_diff: float          # treatment - control, in proportion units
    relative_lift_pct: float | None
    z_statistic: float
    p_value: float                # two-sided
    ci_low: float                 # CI for absolute_diff
    ci_high: float
    alpha: float
    significant: bool

    def verdict(self) -> str:
        direction = "higher" if self.absolute_diff > 0 else "lower"
        if self.significant:
            return (f"Treatment is significantly {direction} "
                    f"(p={self.p_value:.4g} < alpha={self.alpha}).")
        return (f"No significant difference (p={self.p_value:.4g} >= "
                f"alpha={self.alpha}); the data is consistent with no effect.")


def two_proportion_ztest(control_converted: int, control_n: int,
                         treatment_converted: int, treatment_n: int,
                         alpha: float = 0.05) -> ABResult:
    if min(control_n, treatment_n) <= 0:
        raise ValueError("sample sizes must be positive")
    if not (0 <= control_converted <= control_n
            and 0 <= treatment_converted <= treatment_n):
        raise ValueError("converted must be between 0 and n")
    p_c = control_converted / control_n
    p_t = treatment_converted / treatment_n
    diff = p_t - p_c

    # Test statistic uses the pooled rate (null hypothesis: one true rate).
    pooled = (control_converted + treatment_converted) / (control_n + treatment_n)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    z = diff / se_pooled if se_pooled else 0.0
    p_value = 2 * (1 - norm_cdf(abs(z)))

    # Confidence interval uses the unpooled SE (no null assumption).
    se_unpooled = math.sqrt(p_c * (1 - p_c) / control_n
                            + p_t * (1 - p_t) / treatment_n)
    margin = norm_ppf(1 - alpha / 2) * se_unpooled

    return ABResult(
        control_rate=p_c, treatment_rate=p_t, absolute_diff=diff,
        relative_lift_pct=round(100 * diff / p_c, 2) if p_c else None,
        z_statistic=z, p_value=p_value,
        ci_low=diff - margin, ci_high=diff + margin,
        alpha=alpha, significant=p_value < alpha)


def sample_size_per_group(baseline_rate: float, minimum_detectable_effect: float,
                          alpha: float = 0.05, power: float = 0.80) -> int:
    """Users per group to detect an absolute MDE with the given power."""
    if not 0 < baseline_rate < 1 or minimum_detectable_effect <= 0:
        raise ValueError("baseline in (0,1), MDE positive")
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect
    if p2 >= 1:
        raise ValueError("baseline + MDE must be < 1")
    p_bar = (p1 + p2) / 2
    z_alpha = norm_ppf(1 - alpha / 2)
    z_beta = norm_ppf(power)
    numerator = (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
                 + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(numerator / minimum_detectable_effect ** 2)


def power_for_sample(baseline_rate: float, minimum_detectable_effect: float,
                     n_per_group: int, alpha: float = 0.05) -> float:
    """Achieved power for a given per-group sample size."""
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect
    p_bar = (p1 + p2) / 2
    z_alpha = norm_ppf(1 - alpha / 2)
    se_null = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_group)
    se_alt = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    z_beta = (minimum_detectable_effect - z_alpha * se_null) / se_alt
    return norm_cdf(z_beta)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _sample_variance(values: list[float], mean: float) -> float:
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def cuped_theta(outcomes: list[float], covariate: list[float]) -> float:
    """CUPED coefficient theta = Cov(Y, X) / Var(X), pooled over all users.

    The ddof cancels in the ratio, so sample vs population moments give
    the same theta. A constant covariate carries no information about the
    outcome, so theta is 0 (no adjustment) rather than a division by zero.
    """
    if len(outcomes) != len(covariate):
        raise ValueError("outcomes and covariate must have the same length")
    if len(outcomes) < 2:
        raise ValueError("need at least 2 observations")
    if not all(math.isfinite(v) for v in (*outcomes, *covariate)):
        raise ValueError("outcomes and covariate must be finite numbers")
    mean_y, mean_x = _mean(outcomes), _mean(covariate)
    var_x = sum((x - mean_x) ** 2 for x in covariate)
    if var_x == 0:
        return 0.0
    cov = sum((y - mean_y) * (x - mean_x)
              for y, x in zip(outcomes, covariate))
    return cov / var_x


def cuped_adjust(outcomes: list[float], covariate: list[float],
                 theta: float, covariate_mean: float) -> list[float]:
    """Y_adj = Y - theta * (X - mean(X)) for each user.

    Centring on the pooled covariate mean keeps the adjusted values on
    the outcome's original scale and preserves the overall mean exactly:
    the adjustments sum to zero over the pooled sample.
    """
    if len(outcomes) != len(covariate):
        raise ValueError("outcomes and covariate must have the same length")
    return [y - theta * (x - covariate_mean)
            for y, x in zip(outcomes, covariate)]


@dataclass
class CUPEDResult:
    theta: float
    covariate_mean: float
    control_rate: float           # adjusted control mean
    treatment_rate: float         # adjusted treatment mean
    absolute_diff: float          # adjusted treatment - control
    raw_absolute_diff: float      # unadjusted, for comparison
    z_statistic: float
    p_value: float                # two-sided
    ci_low: float                 # CI for the adjusted absolute_diff
    ci_high: float
    variance_reduction_pct: float  # pooled within-group variance, adj vs raw
    alpha: float
    significant: bool

    def verdict(self) -> str:
        direction = "higher" if self.absolute_diff > 0 else "lower"
        if self.significant:
            return (f"After CUPED adjustment, treatment is significantly "
                    f"{direction} (p={self.p_value:.4g} < alpha={self.alpha}).")
        return (f"After CUPED adjustment, no significant difference "
                f"(p={self.p_value:.4g} >= alpha={self.alpha}).")


def cuped_ab_test(control_outcomes: list[float], control_covariate: list[float],
                  treatment_outcomes: list[float],
                  treatment_covariate: list[float],
                  alpha: float = 0.05) -> CUPEDResult:
    """A/B test with CUPED (Controlled-experiment Using Pre-Experiment Data).

    Deng, Xu, Kohavi & Walker (2013): if each user has a covariate X
    measured *before* randomisation (so treatment cannot have affected
    it) that correlates with the outcome Y, subtracting
    theta * (X - mean(X)) from Y removes the part of Y's variance that X
    explains without biasing the treatment estimate — randomisation
    makes E[X] equal across groups, so E[Y_adj] still differs only by
    the treatment effect. The payoff is a narrower CI at the same sample
    size: variance falls by roughly the squared correlation.

    Validity conditions, stated plainly because violating them silently
    biases the result: X must be pre-experiment (a post-treatment X can
    absorb part of the effect), and theta is estimated once from the
    pooled sample, never per group (per-group thetas would re-centre
    each group on itself and shrink a real effect toward zero).

    The test on adjusted values is a two-sample z-test with unpooled
    (Welch-style) standard error, because adjusted outcomes are
    continuous rather than Bernoulli.
    """
    groups = (control_outcomes, control_covariate,
              treatment_outcomes, treatment_covariate)
    if any(len(g) < 2 for g in groups):
        raise ValueError("each group needs at least 2 observations")
    if len(control_outcomes) != len(control_covariate) \
            or len(treatment_outcomes) != len(treatment_covariate):
        raise ValueError("each group's outcomes and covariate must align")
    pooled_y = [*control_outcomes, *treatment_outcomes]
    pooled_x = [*control_covariate, *treatment_covariate]
    theta = cuped_theta(pooled_y, pooled_x)
    covariate_mean = _mean(pooled_x)

    adj_c = cuped_adjust(control_outcomes, control_covariate,
                         theta, covariate_mean)
    adj_t = cuped_adjust(treatment_outcomes, treatment_covariate,
                         theta, covariate_mean)
    mean_c, mean_t = _mean(adj_c), _mean(adj_t)
    diff = mean_t - mean_c
    raw_diff = _mean(treatment_outcomes) - _mean(control_outcomes)

    var_c = _sample_variance(adj_c, mean_c)
    var_t = _sample_variance(adj_t, mean_t)
    se = math.sqrt(var_c / len(adj_c) + var_t / len(adj_t))
    z = diff / se if se else 0.0
    p_value = 2 * (1 - norm_cdf(abs(z)))
    margin = norm_ppf(1 - alpha / 2) * se

    # Pooled within-group variance, adjusted vs raw: the honest measure
    # of what CUPED bought (between-group differences are the effect,
    # not noise, so they stay out of both sides).
    def pooled_var(groups_adj, groups_raw, adj: bool) -> float:
        num, den = 0.0, 0
        for values in (groups_adj if adj else groups_raw):
            num += (len(values) - 1) * _sample_variance(values, _mean(values))
            den += len(values) - 1
        return num / den

    raw_var = pooled_var(None, (control_outcomes, treatment_outcomes), False)
    adj_var = pooled_var((adj_c, adj_t), None, True)
    reduction = round(100 * (1 - adj_var / raw_var), 2) if raw_var else 0.0

    return CUPEDResult(
        theta=theta, covariate_mean=covariate_mean,
        control_rate=mean_c, treatment_rate=mean_t, absolute_diff=diff,
        raw_absolute_diff=raw_diff, z_statistic=z, p_value=p_value,
        ci_low=diff - margin, ci_high=diff + margin,
        variance_reduction_pct=reduction, alpha=alpha,
        significant=p_value < alpha)


@dataclass
class RatioResult:
    control_ratio: float
    treatment_ratio: float
    absolute_diff: float          # treatment - control, in ratio units
    relative_lift_pct: float | None
    z_statistic: float
    p_value: float                # two-sided
    ci_low: float                 # CI for absolute_diff
    ci_high: float
    alpha: float
    significant: bool

    def verdict(self) -> str:
        direction = "higher" if self.absolute_diff > 0 else "lower"
        if self.significant:
            return (f"Treatment ratio is significantly {direction} "
                    f"(p={self.p_value:.4g} < alpha={self.alpha}).")
        return (f"No significant difference in the ratio "
                f"(p={self.p_value:.4g} >= alpha={self.alpha}); the data "
                f"is consistent with no effect.")


def _ratio_and_se(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """Ratio mean(Y)/mean(X) and its delta-method standard error.

    Linearize each user as psi = Y - R*X. Then Var(R) is approximately
    Var(psi) / (n * mean(X)^2): the ratio is a smooth function of two
    means, and psi is its first-order (influence-function) form. This
    is the standard delta method for ratio metrics — it accounts for
    users who generate many denominator events also tending to generate
    many numerator events, which a naive 'treat the ratio as a mean'
    calculation misses.
    """
    n = len(pairs)
    mean_y = sum(y for y, _ in pairs) / n
    mean_x = sum(x for _, x in pairs) / n
    if mean_x == 0:
        raise ValueError("denominator mean must be non-zero")
    ratio = mean_y / mean_x
    psi = [y - ratio * x for y, x in pairs]
    var_psi = _sample_variance(psi, _mean(psi))
    return ratio, math.sqrt(var_psi / (n * mean_x ** 2))


def ratio_ab_test(control_pairs: list[tuple[float, float]],
                  treatment_pairs: list[tuple[float, float]],
                  alpha: float = 0.05) -> RatioResult:
    """A/B test for a ratio metric (e.g. purchases per session).

    Each observation is one user's (numerator, denominator) pair over
    the experiment — never an aggregate ratio, because the delta method
    needs the per-user joint variation. Users are the randomization
    unit, so per-user pairs keep the analysis at the unit the
    experiment actually randomized.

    The two groups are independent, so the SE of the difference is the
    root-sum-of-squares of the two delta-method SEs; the test and CI
    are the usual two-sided z pair on that SE.
    """
    for pairs in (control_pairs, treatment_pairs):
        if len(pairs) < 2:
            raise ValueError("each group needs at least 2 observations")
        for y, x in pairs:
            if not (math.isfinite(y) and math.isfinite(x)):
                raise ValueError("numerator and denominator must be finite")
            if y < 0 or x < 0:
                raise ValueError("numerator and denominator must be >= 0")
    ratio_c, se_c = _ratio_and_se(control_pairs)
    ratio_t, se_t = _ratio_and_se(treatment_pairs)
    diff = ratio_t - ratio_c
    se = math.sqrt(se_c ** 2 + se_t ** 2)
    z = diff / se if se else 0.0
    p_value = 2 * (1 - norm_cdf(abs(z)))
    margin = norm_ppf(1 - alpha / 2) * se
    return RatioResult(
        control_ratio=ratio_c, treatment_ratio=ratio_t, absolute_diff=diff,
        relative_lift_pct=round(100 * diff / ratio_c, 2) if ratio_c else None,
        z_statistic=z, p_value=p_value,
        ci_low=diff - margin, ci_high=diff + margin,
        alpha=alpha, significant=p_value < alpha)


def peeking_warning(looks: int, alpha: float = 0.05) -> dict:
    """Why 'check daily until significant' inflates false positives.

    Approximation: with k independent looks at level alpha, the chance of
    at least one false positive is 1 - (1-alpha)^k. Real sequential looks
    are correlated, so this overstates slightly — it is a warning, not an
    exact sequential boundary (use alpha-spending for that). Bonferroni
    per-look alpha is given as the simple conservative fix.
    """
    if looks < 1:
        raise ValueError("looks must be >= 1")
    return {
        "looks": looks,
        "nominal_alpha": alpha,
        "approx_false_positive_rate": round(1 - (1 - alpha) ** looks, 4),
        "bonferroni_alpha_per_look": round(alpha / looks, 5),
        "advice": ("Pre-register the sample size and analyse once, or use a "
                   "sequential method (alpha-spending) if you must peek."),
    }


_SPENDING_FUNCTIONS = ("obf", "pocock")


def alpha_spending(information_fraction: float, alpha: float = 0.05,
                   spending: str = "obf") -> float:
    """Cumulative type-I error spent by information fraction ``t``.

    Lan & DeMets (1983): instead of fixing the number of looks in
    advance, a *spending function* says how much of the total alpha may
    be used up by each fraction of the planned information (roughly,
    fraction of the planned sample observed so far). Two standard
    shapes:

    - ``"obf"`` (O'Brien-Fleming-like): alpha*(t) =
      2 * (1 - Phi(z_{alpha/2} / sqrt(t))) — spends almost nothing
      early, so early boundaries are extreme and the final boundary
      stays close to the fixed-sample one.
    - ``"pocock"`` (Pocock-like): alpha*(t) =
      alpha * ln(1 + (e - 1) * t) — spends steadily, so every look
      gets a similar, moderately strict boundary.

    Both spend exactly ``alpha`` at t = 1 and 0 at t = 0.
    """
    if not 0 < information_fraction <= 1:
        raise ValueError("information fraction must be in (0, 1]")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if spending == "obf":
        if information_fraction == 1:
            return alpha
        z = norm_ppf(1 - alpha / 2)
        return 2 * (1 - norm_cdf(z / math.sqrt(information_fraction)))
    if spending == "pocock":
        return alpha * math.log(1 + (math.e - 1) * information_fraction)
    raise ValueError(f"unknown spending function: {spending!r} "
                     f"(choose from {_SPENDING_FUNCTIONS})")


@dataclass
class SequentialBoundary:
    look: int                     # 1-based look number
    information_fraction: float
    cumulative_alpha_spent: float
    alpha_spent_this_look: float
    boundary_z: float             # reject the null if |z| >= boundary_z
    nominal_p: float              # two-sided p that boundary_z corresponds to


def _phi(x: float) -> float:
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def sequential_boundaries(information_fractions: list[float],
                          alpha: float = 0.05,
                          spending: str = "obf") -> list[SequentialBoundary]:
    """Two-sided sequential boundaries for the given look times.

    Each boundary is solved so the *cumulative* probability of having
    rejected a true null by that look equals the spending function's
    cumulative alpha at that information fraction. The sequential
    z-statistics are correlated (look k's statistic reuses looks
    1..k-1's data), so the boundaries cannot be read off the spending
    increments one look at a time: they are computed by recursive
    numerical integration (the Armitage-McPherson-Rowe recursion, as
    used by Lan-DeMets software) over the Brownian-motion form of the
    test statistic. The surviving statistic's density is carried on a
    uniform grid in Brownian space (step 0.02 over [-5, 5]); each
    look's density is the convolution of the surviving density with
    the Gaussian increment, and the boundary is bisected until the
    truncated tail mass matches the alpha increment for that look.
    Grid quantisation limits boundary accuracy to roughly ±0.02,
    which the tests allow for against published Lan-DeMets tables
    (five equally spaced looks, alpha 0.05, O'Brien-Fleming spending:
    4.383, 3.099, 2.556, 2.258, 2.060).

    The plan is only valid if the looks and the spending function are
    chosen before (or independently of) the results — picking look
    times after seeing a near-significant z spends alpha the function
    never budgeted for.
    """
    fractions = list(information_fractions)
    if not fractions:
        raise ValueError("need at least one look")
    if any(not 0 < t <= 1 for t in fractions) \
            or any(b <= a for a, b in zip(fractions, fractions[1:])):
        raise ValueError("information fractions must be strictly "
                         "increasing and in (0, 1]")
    if spending not in _SPENDING_FUNCTIONS:
        raise ValueError(f"unknown spending function: {spending!r} "
                         f"(choose from {_SPENDING_FUNCTIONS})")
    alpha_spending(fractions[0], alpha, spending)  # validates alpha

    grid_n, grid_r = 501, 5.0
    xs = [-grid_r + 2 * grid_r * i / (grid_n - 1) for i in range(grid_n)]
    dx = xs[1] - xs[0]
    surviving: list[float] | None = None  # density over Brownian value
    t_prev, spent_prev = 0.0, 0.0
    boundaries: list[SequentialBoundary] = []
    for look, t in enumerate(fractions, start=1):
        spent = alpha_spending(t, alpha, spending)
        target = spent - spent_prev
        dt = t - t_prev
        if surviving is None:
            sd = math.sqrt(t)
            density = [_phi(x / sd) / sd for x in xs]
        else:
            sd = math.sqrt(dt)
            kernel = [_phi(j * dx / sd) / sd
                      for j in range(-(grid_n - 1), grid_n)]
            density = []
            for i in range(grid_n):
                acc = 0.0
                for j, prev in enumerate(surviving):
                    if prev:
                        acc += prev * kernel[i - j + grid_n - 1]
                density.append(acc * dx)

        def tail_mass(bound: float) -> float:
            return sum(h * dx for x, h in zip(xs, density) if abs(x) > bound)

        lo, hi = 0.0, grid_r
        for _ in range(35):
            mid = (lo + hi) / 2
            if tail_mass(mid) > target:
                lo = mid
            else:
                hi = mid
        bound = (lo + hi) / 2
        boundary_z = bound / math.sqrt(t)
        surviving = [h if abs(x) <= bound else 0.0
                     for x, h in zip(xs, density)]
        boundaries.append(SequentialBoundary(
            look=look, information_fraction=t,
            cumulative_alpha_spent=spent,
            alpha_spent_this_look=spent - spent_prev,
            boundary_z=boundary_z,
            nominal_p=2 * (1 - norm_cdf(boundary_z))))
        t_prev, spent_prev = t, spent
    return boundaries


def chi_square_sf(x: float, df: int) -> float:
    """Survival function P(X > x) for a chi-square variable.

    This is the regularized upper incomplete gamma Q(df/2, x/2),
    computed from scratch: a series expansion for the lower function
    when x < df/2 + 1 (then Q = 1 - P), and a continued fraction for
    the upper function otherwise — the standard Numerical Recipes
    split, which keeps each expansion in the region where it
    converges quickly. ``math.lgamma`` supplies log Gamma(a).
    """
    if df < 1:
        raise ValueError("df must be >= 1")
    if x < 0:
        raise ValueError("x must be >= 0")
    if x == 0:
        return 1.0
    a, xx = df / 2, x / 2
    log_factor = -xx + a * math.log(xx) - math.lgamma(a)
    if xx < a + 1:
        # Series for P(a, xx); Q = 1 - P.
        term = total = 1.0 / a
        for n in range(1, 1000):
            term *= xx / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(log_factor)
    # Continued fraction (modified Lentz) for Q(a, xx) directly.
    tiny = 1e-300
    b = xx + 1 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(log_factor) * h


@dataclass
class SRMResult:
    observed: list[int]
    expected_proportions: list[float]
    expected_counts: list[float]
    chi_square: float
    degrees_of_freedom: int
    p_value: float
    alpha: float
    mismatch: bool                # p_value < alpha

    def verdict(self) -> str:
        if self.mismatch:
            return (f"Sample ratio mismatch: the assignment split differs "
                    f"from the configured split (chi2="
                    f"{self.chi_square:.2f}, df={self.degrees_of_freedom}, "
                    f"p={self.p_value:.4g} < alpha={self.alpha}). Do not "
                    f"trust this experiment's results until the "
                    f"randomisation is fixed.")
        return (f"No sample ratio mismatch: the assignment split is "
                f"consistent with the configured split (chi2="
                f"{self.chi_square:.2f}, df={self.degrees_of_freedom}, "
                f"p={self.p_value:.4g} >= alpha={self.alpha}).")


def sample_ratio_mismatch(observed: list[int],
                          expected_proportions: list[float] | None = None,
                          alpha: float = 0.001) -> SRMResult:
    """Chi-square sample-ratio-mismatch (SRM) check on assignment counts.

    An experiment configured for a 50/50 split that actually assigns
    55/45 is not a slightly uneven experiment — it is evidence the
    randomisation (or the logging of it) is broken, and broken
    randomisation biases every metric computed from the assignment.
    Experimentation platforms therefore check the observed counts
    against the configured proportions *before* reading any result:
    chi2 = sum((O - E)^2 / E) over the groups, with E = total *
    configured proportion and df = groups - 1, tested with
    ``chi_square_sf``.

    The default alpha is 0.001, deliberately far stricter than the
    0.05 used for effect tests: this is a data-quality alarm, not an
    effect claim, assignment counts are large (so trivial imbalances
    clear 0.05 easily), and the alarm gates every other result — a
    false alarm costs an investigation, a missed SRM costs a wrong
    ship decision. A non-flag is consistency with the configured
    split, never proof the randomisation is correct.

    Expected counts under 5 make the chi-square approximation
    unreliable, so they are refused rather than reported with a
    p-value the approximation cannot support.
    """
    if len(observed) < 2:
        raise ValueError("need at least 2 groups")
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 0
           for n in observed):
        raise ValueError("observed counts must be non-negative integers")
    total = sum(observed)
    if total == 0:
        raise ValueError("observed counts must not all be zero")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    proportions = (list(expected_proportions) if expected_proportions
                   is not None else [1.0 / len(observed)] * len(observed))
    if len(proportions) != len(observed):
        raise ValueError("expected proportions must match the group count")
    if any(p <= 0 for p in proportions) \
            or not math.isclose(sum(proportions), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("expected proportions must be positive and sum to 1")
    expected = [total * p for p in proportions]
    if any(e < 5 for e in expected):
        raise ValueError("expected counts under 5 make the chi-square "
                         "approximation unreliable")
    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    df = len(observed) - 1
    p_value = chi_square_sf(chi2, df)
    return SRMResult(observed=list(observed),
                     expected_proportions=proportions,
                     expected_counts=expected, chi_square=chi2,
                     degrees_of_freedom=df, p_value=p_value, alpha=alpha,
                     mismatch=p_value < alpha)


@dataclass
class SequentialDecision:
    stopped: bool                 # a boundary was crossed
    stop_look: int | None         # 1-based look of the crossing, if any
    completed: bool               # every planned look was observed
    verdict: str


def sequential_decision(z_statistics: list[float],
                        information_fractions: list[float],
                        alpha: float = 0.05,
                        spending: str = "obf") -> SequentialDecision:
    """Apply a sequential plan to the z-statistics seen so far.

    ``z_statistics[k]`` is the test statistic computed at look k+1
    using all data up to that look (not an increment). The experiment
    stops and rejects the null at the first look whose |z| reaches
    that look's boundary; surviving every planned look without a
    crossing is a completed non-rejection — never "proof of no
    effect", exactly as in a fixed-sample test.
    """
    if len(z_statistics) != len(information_fractions):
        raise ValueError("need one z-statistic per information fraction")
    if not z_statistics:
        raise ValueError("need at least one look")
    if not all(math.isfinite(z) for z in z_statistics):
        raise ValueError("z-statistics must be finite numbers")
    boundaries = sequential_boundaries(information_fractions, alpha, spending)
    for z, boundary in zip(z_statistics, boundaries):
        if abs(z) >= boundary.boundary_z:
            return SequentialDecision(
                stopped=True, stop_look=boundary.look, completed=True,
                verdict=(f"Boundary crossed at look {boundary.look} "
                         f"(|z|={abs(z):.3f} >= {boundary.boundary_z:.3f}); "
                         f"stop and reject the null. Total alpha spent: "
                         f"{boundary.cumulative_alpha_spent:.4f} of "
                         f"{alpha}."))
    completed = len(z_statistics) == len(information_fractions) \
        and information_fractions[-1] == 1
    if completed:
        verdict = ("All planned looks completed without crossing a "
                   "boundary; do not reject the null.")
    else:
        verdict = (f"No boundary crossed in the first "
                   f"{len(z_statistics)} look(s); continue to the next "
                   f"planned look.")
    return SequentialDecision(stopped=False, stop_look=None,
                              completed=completed, verdict=verdict)
