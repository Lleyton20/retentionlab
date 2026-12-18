import math
import random

import pytest

from retentionlab.stats import (cuped_ab_test, cuped_adjust, cuped_theta,
                                norm_cdf, norm_ppf, peeking_warning,
                                power_for_sample, sample_size_per_group,
                                two_proportion_ztest)


def test_norm_cdf_known_values():
    assert norm_cdf(0) == pytest.approx(0.5)
    assert norm_cdf(1.959964) == pytest.approx(0.975, abs=1e-5)
    assert norm_cdf(-1) == pytest.approx(0.158655, abs=1e-5)


def test_norm_ppf_known_values_and_roundtrip():
    assert norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-4)
    assert norm_ppf(0.80) == pytest.approx(0.841621, abs=1e-4)
    for p in (0.01, 0.1, 0.5, 0.9, 0.99):
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, abs=1e-6)


def test_two_proportion_known_calculator_values():
    # 100/1000 vs 130/1000: standard calculators give z=2.103, p=0.0355.
    r = two_proportion_ztest(100, 1000, 130, 1000)
    assert r.z_statistic == pytest.approx(2.103, abs=0.001)
    assert r.p_value == pytest.approx(0.0355, abs=0.0005)
    assert r.absolute_diff == pytest.approx(0.03)
    assert r.relative_lift_pct == pytest.approx(30.0)
    assert r.ci_low == pytest.approx(0.0021, abs=0.0005)
    assert r.ci_high == pytest.approx(0.0579, abs=0.0005)
    assert r.significant


def test_no_difference_is_not_significant():
    r = two_proportion_ztest(500, 1000, 505, 1000)
    assert not r.significant
    assert r.ci_low < 0 < r.ci_high


def test_sample_size_known_value():
    # Baseline 10%, MDE 2 points, alpha .05, power .80 -> 3,841 per group
    # (matches standard power calculators).
    n = sample_size_per_group(0.10, 0.02)
    assert n == 3841
    assert power_for_sample(0.10, 0.02, n) == pytest.approx(0.80, abs=0.01)
    # Smaller effects need much larger samples.
    assert sample_size_per_group(0.10, 0.01) > 3.5 * n


def test_peeking_inflates_false_positives():
    assert peeking_warning(1)["approx_false_positive_rate"] == pytest.approx(0.05)
    assert peeking_warning(10)["approx_false_positive_rate"] == pytest.approx(0.4013, abs=0.001)
    assert peeking_warning(10)["bonferroni_alpha_per_look"] == pytest.approx(0.005)


def test_cuped_theta_hand_computed():
    # Y = 2X exactly, so Cov(Y,X)/Var(X) = 2 whatever the ddof convention.
    assert cuped_theta([2.0, 4.0, 6.0, 8.0],
                       [1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.0)
    # Constant covariate carries no information: theta 0, not a crash.
    assert cuped_theta([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == 0.0
    # Uncorrelated by construction: X symmetric, Y flat then flat.
    assert cuped_theta([1.0, 1.0, 0.0, 0.0],
                       [-2.0, 2.0, -2.0, 2.0]) == pytest.approx(0.0)


def test_cuped_adjust_preserves_pooled_mean():
    outcomes = [0.0, 1.0, 3.0, 2.0, 5.0]
    covariate = [1.0, 2.0, 0.0, 4.0, 3.0]
    theta = cuped_theta(outcomes, covariate)
    adjusted = cuped_adjust(outcomes, covariate, theta, sum(covariate) / 5)
    # Centring on the pooled mean makes adjustments sum to zero.
    assert sum(adjusted) == pytest.approx(sum(outcomes))
    assert sum(a - y for a, y in zip(adjusted, outcomes)) == pytest.approx(0.0)


def test_cuped_perfect_covariate_zeroes_variance():
    # X == Y in both groups: adjustment collapses every user to the
    # pooled mean, the diff is exactly 0 and nothing is significant.
    r = cuped_ab_test([0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0],
                      [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0])
    assert r.theta == pytest.approx(1.0)
    assert r.absolute_diff == pytest.approx(0.0)
    assert r.raw_absolute_diff == pytest.approx(0.25)
    assert r.variance_reduction_pct == pytest.approx(100.0)
    assert not r.significant
    assert r.p_value == pytest.approx(1.0)


def test_cuped_recovers_effect_and_cuts_variance():
    # Simulated (seeded, in-test only): Y = 0.8*X + noise, treatment adds
    # 0.5. CUPED must keep the estimate near 0.5 while removing most of
    # the X-driven variance, giving a narrower CI than the raw test.
    rng = random.Random(7)
    n = 400
    cx = [rng.gauss(0, 1) for _ in range(n)]
    tx = [rng.gauss(0, 1) for _ in range(n)]
    cy = [0.8 * x + rng.gauss(0, 0.6) for x in cx]
    ty = [0.8 * x + rng.gauss(0, 0.6) + 0.5 for x in tx]
    r = cuped_ab_test(cy, cx, ty, tx)
    assert r.theta == pytest.approx(0.8, abs=0.1)
    assert r.absolute_diff == pytest.approx(0.5, abs=0.15)
    assert r.raw_absolute_diff == pytest.approx(0.5, abs=0.2)
    assert r.variance_reduction_pct > 40
    assert r.significant
    raw_se = math.sqrt(
        sum((v - sum(cy) / n) ** 2 for v in cy) / (n - 1) / n
        + sum((v - sum(ty) / n) ** 2 for v in ty) / (n - 1) / n)
    assert (r.ci_high - r.ci_low) < 2 * 1.959964 * raw_se


def test_cuped_constant_covariate_matches_raw_diff():
    r = cuped_ab_test([0.0, 1.0, 1.0, 0.0], [3.0] * 4,
                      [1.0, 1.0, 1.0, 0.0], [3.0] * 4)
    assert r.theta == 0.0
    assert r.absolute_diff == pytest.approx(r.raw_absolute_diff)
    assert r.variance_reduction_pct == pytest.approx(0.0)


def test_cuped_invalid_inputs_raise():
    with pytest.raises(ValueError):
        cuped_ab_test([1.0], [1.0], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        cuped_ab_test([1.0, 2.0], [1.0], [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        cuped_theta([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        cuped_adjust([1.0], [1.0, 2.0], 1.0, 1.5)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 0, 1, 10)
    with pytest.raises(ValueError):
        two_proportion_ztest(11, 10, 1, 10)
    with pytest.raises(ValueError):
        norm_ppf(1.5)
    assert math.isfinite(two_proportion_ztest(0, 100, 0, 100).p_value)


def test_alpha_must_be_a_probability():
    # alpha=1.0 used to report every result significant with a zero-width CI
    # (norm_ppf(0.5) = 0); 0.0 and 1.5 escaped as "p must be in (0, 1)".
    for alpha in (0.0, 1.0, -0.1, 1.5, float("nan")):
        for call in (
                lambda: two_proportion_ztest(10, 100, 20, 100, alpha=alpha),
                lambda: sample_size_per_group(0.10, 0.02, alpha=alpha),
                lambda: power_for_sample(0.10, 0.02, 1000, alpha=alpha),
                lambda: peeking_warning(10, alpha=alpha),
                lambda: cuped_ab_test([0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0],
                                      [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0],
                                      alpha=alpha)):
            with pytest.raises(ValueError, match="alpha"):
                call()


def test_power_for_sample_validates_like_planning():
    # n=0 used to raise ZeroDivisionError, a negative MDE returned 0.007
    # "power", and baseline=1.0 blew up in math.sqrt.
    with pytest.raises(ValueError, match="n_per_group"):
        power_for_sample(0.10, 0.02, 0)
    with pytest.raises(ValueError, match="n_per_group"):
        power_for_sample(0.10, 0.02, True)
    with pytest.raises(ValueError, match="n_per_group"):
        power_for_sample(0.10, 0.02, 100.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="minimum_detectable_effect"):
        power_for_sample(0.10, -0.02, 100)
    with pytest.raises(ValueError, match="baseline_rate"):
        power_for_sample(1.0, 0.02, 100)
    with pytest.raises(ValueError, match="must be < 1"):
        power_for_sample(0.95, 0.10, 100)


def test_power_for_sample_is_consistent_with_sample_size():
    n = sample_size_per_group(0.10, 0.02, power=0.80)
    assert power_for_sample(0.10, 0.02, n) == pytest.approx(0.8000, abs=1e-3)
    assert power_for_sample(0.10, 0.02, n) >= 0.80
    assert power_for_sample(0.10, 0.02, n - 1) < 0.80


def test_peeking_warning_validates_looks():
    for looks in (0, -1, True, 2.5, "10"):
        with pytest.raises(ValueError, match="looks"):
            peeking_warning(looks)  # type: ignore[arg-type]


def test_two_proportion_rejects_non_integer_counts():
    for args in ((10.5, 100, 20, 100), (True, 100, 20, 100),
                 (10, 100.0, 20, 100), ("10", 100, 20, 100)):
        with pytest.raises(ValueError, match="must be an integer"):
            two_proportion_ztest(*args)  # type: ignore[arg-type]


def test_cuped_adjust_rejects_non_finite_inputs():
    with pytest.raises(ValueError):
        cuped_adjust([1.0, float("inf")], [1.0, 2.0], 1.0, 1.5)
    with pytest.raises(ValueError):
        cuped_adjust([1.0, 2.0], [1.0, 2.0], float("nan"), 1.5)
    with pytest.raises(ValueError):
        cuped_adjust([1.0, 2.0], [1.0, 2.0], 1.0, "x")  # type: ignore[arg-type]
