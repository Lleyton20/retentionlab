"""A/B test statistics, implemented from scratch (stdlib math only).

Why from scratch: an analyst who cannot derive a z-test cannot defend one
in a review. Everything here is built on math.erf; the inverse normal CDF
uses the Acklam rational approximation (|error| < 1.2e-9). Tests pin the
results against published calculator values.

Covered: two-proportion z-test (pooled SE for the test, unpooled SE for the
confidence interval — the standard pairing), relative lift, sample-size /
power planning, and a sequential-peeking warning, because checking a test
daily until it "turns significant" is how false positives ship.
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
