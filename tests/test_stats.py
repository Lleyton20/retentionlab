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
import math
import random

import pytest

from retentionlab.stats import ratio_ab_test


def _expected_se(pairs, ratio):
    n = len(pairs)
    psi = [y - ratio * x for y, x in pairs]
    mean_psi = sum(psi) / n
    var = sum((p - mean_psi) ** 2 for p in psi) / (n - 1)
    mean_x = sum(x for _, x in pairs) / n
    return math.sqrt(var / (n * mean_x ** 2))


def test_ratio_hand_computed():
    control = [(1.0, 1.0), (0.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
    treatment = [(2.0, 2.0), (1.0, 1.0), (2.0, 4.0), (1.0, 2.0)]
    r = ratio_ab_test(control, treatment)
    # Totals: control 2/6, treatment 6/9.
    assert r.control_ratio == pytest.approx(2 / 6)
    assert r.treatment_ratio == pytest.approx(6 / 9)
    assert r.absolute_diff == pytest.approx(6 / 9 - 2 / 6)
    se = math.sqrt(_expected_se(control, 2 / 6) ** 2
                   + _expected_se(treatment, 6 / 9) ** 2)
    assert r.z_statistic == pytest.approx(r.absolute_diff / se)
    assert r.ci_low == pytest.approx(r.absolute_diff - 1.959964 * se, abs=1e-4)
    assert r.relative_lift_pct == pytest.approx(100.0)


def test_ratio_denominator_one_equals_mean_difference():
    # Denominator 1 for everyone: the ratio is just the per-user mean,
    # and psi collapses to Y - mean(Y), the ordinary mean SE.
    control = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 1.0)]
    treatment = [(2.0, 1.0), (2.0, 1.0), (3.0, 1.0), (1.0, 1.0)]
    r = ratio_ab_test(control, treatment)
    assert r.control_ratio == pytest.approx(1.0)
    assert r.treatment_ratio == pytest.approx(2.0)


def test_ratio_identical_groups_no_effect():
    pairs = [(1.0, 2.0), (0.0, 1.0), (3.0, 4.0), (2.0, 3.0), (0.0, 2.0)]
    r = ratio_ab_test(pairs, list(pairs))
    assert r.absolute_diff == pytest.approx(0.0)
    assert r.z_statistic == pytest.approx(0.0)
    assert r.p_value == pytest.approx(1.0)
    assert not r.significant


def test_ratio_recovers_planted_effect():
    rng = random.Random(11)
    def group(lam_num):
        pairs = []
        for _ in range(600):
            sessions = 1 + rng.randrange(5)
            purchases = sum(1 for _ in range(sessions)
                            if rng.random() < lam_num)
            pairs.append((float(purchases), float(sessions)))
        return pairs
    r = ratio_ab_test(group(0.2), group(0.35))
    assert r.control_ratio == pytest.approx(0.2, abs=0.04)
    assert r.treatment_ratio == pytest.approx(0.35, abs=0.04)
    assert r.significant


def test_ratio_invalid_inputs_raise():
    good = [(1.0, 1.0), (0.0, 2.0)]
    with pytest.raises(ValueError):
        ratio_ab_test([(1.0, 1.0)], good)
    with pytest.raises(ValueError):
        ratio_ab_test([(0.0, 0.0), (0.0, 0.0)], good)  # zero denominator mean
    with pytest.raises(ValueError):
        ratio_ab_test([(-1.0, 1.0), (0.0, 1.0)], good)
    with pytest.raises(ValueError):
        ratio_ab_test([(float("inf"), 1.0), (0.0, 1.0)], good)
import pytest

from retentionlab.stats import (alpha_spending, sequential_boundaries,
                                sequential_decision)


def test_alpha_spending_endpoints_and_shapes():
    for spending in ("obf", "pocock"):
        assert alpha_spending(1.0, 0.05, spending) == pytest.approx(0.05)
    # O'Brien-Fleming spends almost nothing early.
    assert alpha_spending(0.2, 0.05, "obf") < 0.001
    # Pocock hand-computed: 0.05 * ln(1 + (e-1)*0.5) = 0.05 * ln(1.8591).
    import math
    assert alpha_spending(0.5, 0.05, "pocock") == pytest.approx(
        0.05 * math.log(1 + (math.e - 1) * 0.5))
    # Cumulative spending never decreases.
    ts = [0.1, 0.3, 0.5, 0.8, 1.0]
    for spending in ("obf", "pocock"):
        spent = [alpha_spending(t, 0.05, spending) for t in ts]
        assert spent == sorted(spent)


def test_sequential_single_look_is_fixed_sample():
    (b,) = sequential_boundaries([1.0])
    assert b.boundary_z == pytest.approx(1.959964, abs=0.02)
    assert b.nominal_p == pytest.approx(0.05, abs=0.002)
    assert b.cumulative_alpha_spent == pytest.approx(0.05)


def test_sequential_obf_matches_published_lan_demets_table():
    # Published Lan-DeMets O'Brien-Fleming boundaries, five equally
    # spaced looks, two-sided alpha 0.05 (grid tolerance +-0.03).
    bounds = sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], spending="obf")
    expected = [4.383, 3.099, 2.556, 2.258, 2.060]
    for b, want in zip(bounds, expected):
        assert b.boundary_z == pytest.approx(want, abs=0.03)
    zs = [b.boundary_z for b in bounds]
    assert zs == sorted(zs, reverse=True)  # OBF boundaries relax over time
    assert bounds[-1].boundary_z > 1.959964  # final look pays for the peeks
    assert bounds[-1].cumulative_alpha_spent == pytest.approx(0.05)
    assert sum(b.alpha_spent_this_look for b in bounds) == pytest.approx(0.05)


def test_sequential_pocock_boundaries_near_constant():
    bounds = sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0],
                                   spending="pocock")
    zs = [b.boundary_z for b in bounds]
    # Pocock spends steadily: every boundary sits near the published
    # ~2.41 and the spread across looks is small.
    assert max(zs) - min(zs) < 0.1
    for z in zs:
        assert z == pytest.approx(2.41, abs=0.06)
    assert bounds[-1].cumulative_alpha_spent == pytest.approx(0.05)


def test_sequential_decision_crossing_and_completion():
    fracs = [0.5, 1.0]
    # z=1.0 at look 1 is nowhere near the OBF first boundary (~2.77);
    # z=2.5 at the final look clears its ~2.0 boundary.
    d = sequential_decision([1.0, 2.5], fracs, spending="obf")
    assert d.stopped and d.stop_look == 2
    # A z that would be "significant" in a fixed test (2.1) at look 1
    # must NOT stop an OBF plan — that restraint is the whole point.
    early = sequential_decision([2.1], [0.5], spending="obf")
    assert not early.stopped and not early.completed
    done = sequential_decision([1.0, 1.5], fracs, spending="obf")
    assert not done.stopped and done.completed


from retentionlab.stats import chi_square_sf, sample_ratio_mismatch


def test_chi_square_sf_known_values():
    # df=2 is exponential: sf(x) = exp(-x/2) exactly.
    assert chi_square_sf(4.0, 2) == pytest.approx(math.exp(-2.0))
    assert chi_square_sf(0.0, 3) == 1.0
    # df=1: sf(x) = 2 * (1 - Phi(sqrt(x))); the 95th percentile is 3.841.
    assert chi_square_sf(3.841, 1) == pytest.approx(0.05, abs=0.001)
    # Published percentile: df=5, 95th percentile is 11.070.
    assert chi_square_sf(11.070, 5) == pytest.approx(0.05, abs=0.001)
    with pytest.raises(ValueError):
        chi_square_sf(-1.0, 2)
    with pytest.raises(ValueError):
        chi_square_sf(1.0, 0)


def test_srm_perfect_split_and_hand_computed():
    r = sample_ratio_mismatch([1000, 1000])
    assert r.chi_square == pytest.approx(0.0)
    assert r.p_value == pytest.approx(1.0)
    assert not r.mismatch
    # (90-100)^2/100 + (110-100)^2/100 = 2.0; df=1 p = 2*(1-Phi(sqrt 2)).
    r = sample_ratio_mismatch([90, 110])
    assert r.chi_square == pytest.approx(2.0)
    assert r.p_value == pytest.approx(2 * (1 - norm_cdf(math.sqrt(2))),
                                      abs=1e-9)
    assert r.expected_counts == pytest.approx([100.0, 100.0])
    assert not r.mismatch


def test_srm_detects_broken_split_and_respects_alpha():
    # 600/400 against a configured 50/50: chi2 = 40, p ~ 2.5e-10.
    r = sample_ratio_mismatch([600, 400])
    assert r.chi_square == pytest.approx(40.0)
    assert r.mismatch
    # A milder imbalance flags at 0.05 but not at the stricter SRM
    # default — the threshold choice is part of the check's meaning.
    mild = sample_ratio_mismatch([540, 460], alpha=0.05)
    assert mild.mismatch
    assert not sample_ratio_mismatch([540, 460]).mismatch


def test_srm_unequal_configured_split():
    # Configured 80/20, observed close to it: no mismatch, and the
    # expected counts follow the configuration, not the observation.
    r = sample_ratio_mismatch([810, 190], [0.8, 0.2])
    assert r.expected_counts == pytest.approx([800.0, 200.0])
    assert not r.mismatch
    # The same counts against a (wrong) 50/50 configuration must flag.
    assert sample_ratio_mismatch([810, 190]).mismatch


def test_srm_invalid_inputs_raise():
    with pytest.raises(ValueError):
        sample_ratio_mismatch([100])
    with pytest.raises(ValueError):
        sample_ratio_mismatch([0, 0])
    with pytest.raises(ValueError):
        sample_ratio_mismatch([-5, 105])
    with pytest.raises(ValueError):
        sample_ratio_mismatch([50, 50], [0.5, 0.4])  # does not sum to 1
    with pytest.raises(ValueError):
        sample_ratio_mismatch([50, 50], [1.0])  # wrong group count
    with pytest.raises(ValueError):
        sample_ratio_mismatch([2, 2])  # expected counts under 5
    with pytest.raises(ValueError):
        sample_ratio_mismatch([50, 50], alpha=1.0)


def test_sequential_invalid_inputs_raise():
    with pytest.raises(ValueError):
        alpha_spending(0.0)
    with pytest.raises(ValueError):
        alpha_spending(0.5, spending="bonferroni")
    with pytest.raises(ValueError):
        sequential_boundaries([])
    with pytest.raises(ValueError):
        sequential_boundaries([0.5, 0.5])
    with pytest.raises(ValueError):
        sequential_boundaries([0.5, 1.5])
    with pytest.raises(ValueError):
        sequential_boundaries([1.0], alpha=1.5)
    with pytest.raises(ValueError):
        sequential_decision([1.0], [0.5, 1.0])
    with pytest.raises(ValueError):
        sequential_decision([float("nan")], [1.0])
