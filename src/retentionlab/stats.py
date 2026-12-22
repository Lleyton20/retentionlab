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
and a delta-method test for ratio metrics (purchases per session and
friends), whose variance is not a proportion's variance.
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
