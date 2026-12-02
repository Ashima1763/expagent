"""Tests for the two-proportion z-test, checked against scipy and a hand-worked example."""

import math

import numpy as np
import pytest
from scipy import stats

from expagent.stats import Alternative, TestKind, two_proportion_ztest


class TestHandWorkedExample:
    """Control converts 100 of 1,000 sessions, treatment 130 of 1,000."""

    def test_values(self):
        r = two_proportion_ztest(100, 1_000, 130, 1_000, metric="ride_requested")
        # pooled p = 230 / 2000 = 0.115; se0 = sqrt(0.115 * 0.885 * (2 / 1000)) = 0.0142671
        assert r.test is TestKind.TWO_PROPORTION_Z
        assert r.control_estimate == pytest.approx(0.10)
        assert r.treatment_estimate == pytest.approx(0.13)
        assert r.absolute_effect == pytest.approx(0.03)
        assert r.statistic == pytest.approx(0.03 / 0.0142671, rel=1e-5)
        assert r.statistic == pytest.approx(2.1027, abs=1e-4)
        assert r.p_value == pytest.approx(0.03549, abs=1e-5)
        assert r.df is None
        # Wald interval: se = sqrt(0.1 * 0.9 / 1000 + 0.13 * 0.87 / 1000) = 0.0142443
        se = math.sqrt(0.09 / 1000 + 0.1131 / 1000)
        assert r.standard_error == pytest.approx(se)
        assert r.ci_lower == pytest.approx(0.03 - 1.959964 * se, rel=1e-6)
        assert r.ci_upper == pytest.approx(0.03 + 1.959964 * se, rel=1e-6)
        assert r.relative_lift == pytest.approx(0.30)

    def test_relative_interval_agrees_with_test(self):
        # Regression for the log-scale choice (D-014): the linear delta-method interval
        # for this table is (-1.9%, +61.9%) and contradicts p = 0.035.
        r = two_proportion_ztest(100, 1_000, 130, 1_000)
        assert r.significant and r.relative_ci_lower > 0


class TestAgainstScipy:
    @pytest.mark.parametrize(
        "x_c, n_c, x_t, n_t",
        [(100, 1_000, 130, 1_000), (480, 5_000, 455, 4_900), (3, 40, 9, 35), (700, 7_000, 0, 10)],
    )
    def test_matches_pearson_chi_square(self, x_c, n_c, x_t, n_t):
        table = np.array([[x_c, n_c - x_c], [x_t, n_t - x_t]])
        chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
        r = two_proportion_ztest(x_c, n_c, x_t, n_t)
        assert r.statistic**2 == pytest.approx(chi2, rel=1e-9)
        assert r.p_value == pytest.approx(p, rel=1e-9)

    def test_matches_scipy_normal_for_one_sided(self):
        r_g = two_proportion_ztest(480, 5_000, 530, 5_000, alternative="greater")
        r_l = two_proportion_ztest(480, 5_000, 530, 5_000, alternative=Alternative.LESS)
        assert r_g.p_value == pytest.approx(stats.norm.sf(r_g.statistic))
        assert r_l.p_value == pytest.approx(stats.norm.cdf(r_l.statistic))
        assert r_g.ci_upper == math.inf and r_l.ci_lower == -math.inf
        assert r_l.relative_ci_lower == -1.0


class TestCoverageAndErrorRate:
    def test_interval_coverage(self):
        rng = np.random.default_rng(7)
        reps, n, p_c, p_t = 2_000, 4_000, 0.10, 0.11
        x_c = rng.binomial(n, p_c, reps)
        x_t = rng.binomial(n, p_t, reps)
        abs_hits = rel_hits = 0
        for a, b in zip(x_c, x_t, strict=True):
            r = two_proportion_ztest(int(a), n, int(b), n)
            abs_hits += r.ci_lower <= p_t - p_c <= r.ci_upper
            rel_hits += r.relative_ci_lower <= p_t / p_c - 1 <= r.relative_ci_upper
        assert 0.93 <= abs_hits / reps <= 0.97
        assert 0.93 <= rel_hits / reps <= 0.97

    def test_false_positive_rate_under_the_null(self):
        rng = np.random.default_rng(8)
        reps, n = 4_000, 2_000
        x_c = rng.binomial(n, 0.3, reps)
        x_t = rng.binomial(n, 0.3, reps)
        rejections = sum(
            two_proportion_ztest(int(a), n, int(b), n).significant
            for a, b in zip(x_c, x_t, strict=True)
        )
        assert 0.04 <= rejections / reps <= 0.06


class TestEdgeCasesAndValidation:
    def test_zero_control_rate_has_no_relative_lift(self):
        r = two_proportion_ztest(0, 500, 6, 500)
        assert r.relative_lift is None and r.relative_ci is None
        assert r.p_value < 0.05

    @pytest.mark.parametrize(
        "args",
        [
            (0, 0, 1, 10),  # empty arm
            (11, 10, 1, 10),  # more successes than trials
            (-1, 10, 1, 10),
            (1.5, 10, 1, 10),  # not an integer count
            (0, 10, 0, 10),  # nobody converts: no variation
            (10, 10, 10, 10),  # everybody converts: no variation
        ],
    )
    def test_invalid_inputs(self, args):
        with pytest.raises(ValueError):
            two_proportion_ztest(*args)

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            two_proportion_ztest(1, 10, 2, 10, alpha=0.0)
