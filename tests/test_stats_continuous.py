"""Tests for Welch's t-test, checked against scipy, a hand-worked example and simulation."""

import math

import numpy as np
import pytest
from scipy import stats

from expagent.stats import Alternative, TestKind, welch_df, welch_ttest, welch_ttest_from_stats

ALTERNATIVES = list(Alternative)


def samples(seed: int, n_c: int = 60, n_t: int = 45, shift: float = 0.4):
    rng = np.random.default_rng(seed)
    control = rng.normal(10.0, 2.0, n_c)
    treatment = rng.normal(10.0 + shift, 3.0, n_t)  # unequal variances and sizes
    return control, treatment


class TestAgainstScipy:
    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_statistic_df_p_value_and_ci(self, seed, alternative):
        control, treatment = samples(seed)
        ours = welch_ttest(control, treatment, alternative=alternative, alpha=0.1)
        ref = stats.ttest_ind(treatment, control, equal_var=False, alternative=alternative.value)
        assert ours.test is TestKind.WELCH_T
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-10)
        assert ours.df == pytest.approx(ref.df, rel=1e-10)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-9)
        ref_ci = ref.confidence_interval(confidence_level=0.9)
        assert ours.ci_lower == pytest.approx(ref_ci.low, rel=1e-9)
        assert ours.ci_upper == pytest.approx(ref_ci.high, rel=1e-9)

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_from_stats_matches_scipy(self, alternative):
        ours = welch_ttest_from_stats(
            12.0, 9.0, 40, 13.1, 16.0, 35, alternative=alternative, metric="wait_time"
        )
        ref = stats.ttest_ind_from_stats(
            13.1, 4.0, 35, 12.0, 3.0, 40, equal_var=False, alternative=alternative.value
        )
        assert ours.statistic == pytest.approx(ref.statistic, rel=1e-10)
        assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-9)
        assert ours.metric == "wait_time"

    def test_raw_and_summary_forms_agree(self):
        control, treatment = samples(11)
        raw = welch_ttest(control, treatment)
        summary = welch_ttest_from_stats(
            control.mean(),
            control.var(ddof=1),
            control.size,
            treatment.mean(),
            treatment.var(ddof=1),
            treatment.size,
        )
        assert raw == summary


class TestHandWorkedExample:
    """control = 1..5 (mean 3, s² = 2.5), treatment = 2, 4, ..., 12 (mean 7, s² = 14)."""

    def test_values(self):
        r = welch_ttest([1, 2, 3, 4, 5], [2, 4, 6, 8, 10, 12])
        se = math.sqrt(2.5 / 5 + 14 / 6)  # sqrt(0.5 + 2.3333) = 1.68325
        df = (0.5 + 14 / 6) ** 2 / (0.5**2 / 4 + (14 / 6) ** 2 / 5)  # 6.972
        assert r.absolute_effect == pytest.approx(4.0)
        assert r.standard_error == pytest.approx(se) and se == pytest.approx(1.68325, abs=1e-5)
        assert r.statistic == pytest.approx(2.37635, abs=1e-5)
        assert r.df == pytest.approx(df) and df == pytest.approx(6.9723, abs=1e-4)
        assert r.relative_lift == pytest.approx(4 / 3)

    def test_welch_df_bounds(self):
        # df lies between min(n) - 1 and n_c + n_t - 2; equal variances and sizes hit the top.
        assert welch_df(1.0, 20, 1.0, 20) == pytest.approx(38.0)
        assert 9 <= welch_df(1.0, 10, 50.0, 30) <= 38


class TestConventions:
    def test_effect_is_treatment_minus_control(self):
        r = welch_ttest([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        assert r.absolute_effect == pytest.approx(3.0) and r.statistic > 0
        assert r.control_estimate == pytest.approx(2.0)
        assert r.treatment_estimate == pytest.approx(5.0)

    @pytest.mark.parametrize("seed", range(40))
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_interval_excludes_zero_iff_significant(self, seed, alternative):
        control, treatment = samples(seed, shift=0.8)
        r = welch_ttest(control, treatment, alternative=alternative)
        assert (r.ci_lower > 0 or r.ci_upper < 0) == r.significant

    def test_one_sided_p_is_half_of_two_sided(self):
        control, treatment = samples(3, shift=1.0)
        two = welch_ttest(control, treatment)
        greater = welch_ttest(control, treatment, alternative="greater")
        less = welch_ttest(control, treatment, alternative="less")
        assert greater.p_value == pytest.approx(two.p_value / 2)
        assert less.p_value == pytest.approx(1 - two.p_value / 2)
        assert greater.ci_upper == math.inf and less.ci_lower == -math.inf

    def test_relative_lift_undefined_for_non_positive_control(self):
        r = welch_ttest([-1.0, 0.0, 1.0], [1.0, 2.0, 3.0])
        assert r.relative_lift is None and r.relative_ci is None

    def test_tiny_positive_control_gives_infinite_relative_upper_bound(self):
        """Regression (found on Day 5): a control mean barely above 0 made the log-scale
        standard error and ``math.expm1`` overflow instead of giving an unbounded interval."""
        r = welch_ttest([-1.0, 1.0, 1e-300], [-1.0, 1.0, 1.0])
        assert r.relative_ci is not None
        assert r.relative_ci_upper == math.inf
        assert r.relative_ci_lower >= -1.0
        assert r.p_value == pytest.approx(0.72503, abs=1e-5)  # scipy ttest_ind, Welch


class TestCoverage:
    """Monte Carlo checks that 95% intervals cover the truth about 95% of the time."""

    def test_absolute_and_relative_coverage_on_skewed_data(self):
        rng = np.random.default_rng(2026)
        reps, n = 1_500, 300
        true_diff, true_lift = 0.1, 0.1  # exponential means 1.0 vs 1.1
        abs_hits = rel_hits = 0
        for _ in range(reps):
            r = welch_ttest(rng.exponential(1.0, n), rng.exponential(1.1, n))
            abs_hits += r.ci_lower <= true_diff <= r.ci_upper
            rel_hits += r.relative_ci_lower <= true_lift <= r.relative_ci_upper
        assert 0.93 <= abs_hits / reps <= 0.97
        assert 0.93 <= rel_hits / reps <= 0.97


class TestValidation:
    @pytest.mark.parametrize(
        "control, treatment",
        [
            ([1.0], [1.0, 2.0]),  # too few observations
            ([1.0, float("nan")], [1.0, 2.0]),  # missing values must be handled upstream
            ([1.0, float("inf")], [1.0, 2.0]),
            ([[1.0, 2.0]], [1.0, 2.0]),  # not one-dimensional
            ([3.0, 3.0], [5.0, 5.0]),  # zero variance in both arms
        ],
    )
    def test_bad_samples(self, control, treatment):
        with pytest.raises(ValueError):
            welch_ttest(control, treatment)

    def test_bad_alpha_and_alternative(self):
        with pytest.raises(ValueError):
            welch_ttest([1.0, 2.0], [2.0, 3.0], alpha=1.5)
        with pytest.raises(ValueError):
            welch_ttest([1.0, 2.0], [2.0, 3.0], alternative="bigger")

    def test_bad_summary_stats(self):
        with pytest.raises(ValueError):
            welch_ttest_from_stats(1.0, -1.0, 10, 2.0, 1.0, 10)
        with pytest.raises(ValueError):
            welch_ttest_from_stats(1.0, 1.0, 1, 2.0, 1.0, 10)
        with pytest.raises(ValueError):
            welch_ttest_from_stats(float("nan"), 1.0, 10, 2.0, 1.0, 10)
