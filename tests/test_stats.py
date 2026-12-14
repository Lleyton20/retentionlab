import math

import pytest

from retentionlab.stats import (norm_cdf, norm_ppf, peeking_warning,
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


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 0, 1, 10)
    with pytest.raises(ValueError):
        two_proportion_ztest(11, 10, 1, 10)
    with pytest.raises(ValueError):
        norm_ppf(1.5)
    assert math.isfinite(two_proportion_ztest(0, 100, 0, 100).p_value)
