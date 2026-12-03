"""Tests for A/A false-positive-rate simulation.

A correct test should reject about ``alpha`` of the time in an A/A setting, and the
harness should be able to tell when a test doesn't.
"""

import numpy as np
import pytest
from scipy import stats

from expagent.simulator import ExperimentScenario, MarketplaceConfig, Metric, simulate
from expagent.stats import (
    AASimulationResult,
    delta_method_ratio_test,
    rerandomization_aa,
    simulate_aa,
    summarise_p_values,
    two_proportion_ztest,
    unit_totals,
    welch_ttest,
)


def clustered_arm(rng: np.random.Generator, n_units: int):
    """Units with heterogeneous session counts and conversion rates (mean rate 1/3)."""
    sessions = rng.poisson(rng.gamma(0.7, 3.0 / 0.7, n_units)) + 1
    conversions = rng.binomial(sessions, rng.beta(2.0, 4.0, n_units))
    return conversions.astype(float), sessions.astype(float)


class TestSummarisePValues:
    def test_exact_counts(self):
        p = np.r_[np.full(50, 0.01), np.full(950, 0.5)]
        r = summarise_p_values(p, alpha=0.05)
        assert (r.n_simulations, r.n_rejections) == (1_000, 50)
        assert r.false_positive_rate == 0.05
        ci = stats.binomtest(50, 1_000, 0.05).proportion_ci(0.95, method="exact")
        assert (r.fpr_ci_lower, r.fpr_ci_upper) == pytest.approx((ci.low, ci.high))
        assert r.binomial_p_value == pytest.approx(1.0)
        assert r.is_calibrated()

    def test_rejection_is_strictly_below_alpha(self):
        """Same rule as ``TestResult.significant``: p == alpha is not a rejection."""
        assert summarise_p_values([0.05, 0.049, 0.5], alpha=0.05).n_rejections == 1

    def test_uniform_p_values_are_calibrated(self):
        r = summarise_p_values(np.random.default_rng(0).uniform(size=5_000))
        assert r.is_calibrated()
        assert r.uniformity_p_value > 0.01
        assert r.fpr_ci_lower < 0.05 < r.fpr_ci_upper

    def test_anticonservative_p_values_are_flagged(self):
        r = summarise_p_values(np.random.default_rng(0).uniform(size=2_000) ** 1.5)
        assert not r.is_calibrated()
        assert r.uniformity_p_value < 1e-6
        assert "MISCALIBRATED" in r.summary()

    def test_validation(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            summarise_p_values([0.2, 1.5])
        with pytest.raises(ValueError, match="at least 1"):
            summarise_p_values([])
        with pytest.raises(ValueError, match="alpha"):
            summarise_p_values([0.2], alpha=1.0)


class TestSimulateAA:
    def test_welch_on_skewed_data_is_calibrated(self):
        def replicate(rng):
            return welch_ttest(rng.exponential(1.0, 200), rng.exponential(1.0, 300))

        r = simulate_aa(replicate, 2_000, seed=0)
        assert isinstance(r, AASimulationResult)
        assert r.is_calibrated()
        assert r.uniformity_p_value > 0.01

    @pytest.mark.parametrize("alternative", ["greater", "less"])
    def test_one_sided_tests_are_calibrated(self, alternative):
        def replicate(rng):
            return welch_ttest(rng.normal(size=50), rng.normal(size=50), alternative=alternative)

        r = simulate_aa(replicate, 2_000, seed=1)
        assert r.is_calibrated()
        assert r.uniformity_p_value > 0.01

    def test_two_proportion_test_is_calibrated(self):
        def replicate(rng):
            x_c, x_t = rng.binomial(2_000, 0.3, size=2)
            return two_proportion_ztest(x_c, 2_000, x_t, 2_000)

        assert simulate_aa(replicate, 2_000, seed=2).is_calibrated()

    def test_detects_a_test_that_ignores_clustering(self):
        """Treating correlated sessions as independent inflates false positives; the
        delta-method test on the same data does not."""

        def data(rng):
            return clustered_arm(rng, 400), clustered_arm(rng, 400)

        def naive(rng):
            (y_c, x_c), (y_t, x_t) = data(rng)
            counts = [int(v.sum()) for v in (y_c, x_c, y_t, x_t)]
            return two_proportion_ztest(*counts)  # one row per session

        def delta(rng):
            (y_c, x_c), (y_t, x_t) = data(rng)
            return delta_method_ratio_test(y_c, x_c, y_t, x_t)

        bad = simulate_aa(naive, 1_000, seed=3)
        good = simulate_aa(delta, 1_000, seed=3)
        assert bad.false_positive_rate > 0.10
        assert not bad.is_calibrated()
        assert good.is_calibrated()

    def test_detects_peeking(self):
        """Stopping at the first of 5 looks with p < 0.05 inflates the error rate (this
        is what group-sequential boundaries will fix on Day 7)."""

        def peek(rng):
            c, t = rng.normal(size=500), rng.normal(size=500)
            return min(welch_ttest(c[:k], t[:k]).p_value for k in (100, 200, 300, 400, 500))

        r = simulate_aa(peek, 1_000, seed=4)
        assert r.false_positive_rate > 0.10
        assert not r.is_calibrated()

    def test_accepts_plain_p_values_and_is_reproducible(self):
        def replicate(rng):
            return float(rng.uniform())

        a = simulate_aa(replicate, 300, seed=7)
        assert a == simulate_aa(replicate, 300, seed=7)
        assert a != simulate_aa(replicate, 300, seed=8)

    def test_validation(self):
        with pytest.raises(ValueError, match="n_simulations"):
            simulate_aa(lambda rng: 0.5, 0)
        with pytest.raises(ValueError, match="alpha"):
            simulate_aa(lambda rng: 0.5, 10, alpha=0.0)


class TestRerandomizationAA:
    def test_unit_values(self):
        values = np.random.default_rng(0).lognormal(size=1_000)
        r = rerandomization_aa(values, n_simulations=1_000, seed=0)
        assert r.is_calibrated()
        assert r.fpr_ci_lower < 0.05 < r.fpr_ci_upper

    def test_unequal_split(self):
        values = np.random.default_rng(1).normal(size=600)
        assert rerandomization_aa(values, treatment_share=0.2, n_simulations=500).is_calibrated()

    def test_delta_method_on_simulator_output(self):
        """Pre-period-style check: re-split riders from a no-effect simulation."""
        scenario = ExperimentScenario(
            name="aa_pre_period",
            hypothesis="No change.",
            primary_metric=Metric.RIDE_COMPLETED,
            marketplace=MarketplaceConfig(n_riders=4_000, n_drivers=400, n_cities=3, n_days=7),
            seed=5,
        )
        totals = unit_totals(simulate(scenario).sessions, "ride_completed")
        r = rerandomization_aa(
            totals["numerator"], totals["denominator"], n_simulations=1_000, seed=5
        )
        assert r.is_calibrated()
        assert r.fpr_ci_lower < 0.05 < r.fpr_ci_upper

    def test_validation(self):
        with pytest.raises(ValueError, match="differ in length"):
            rerandomization_aa(np.ones(10), np.ones(9))
        with pytest.raises(ValueError, match="< 2 units"):
            rerandomization_aa(np.arange(10.0), treatment_share=0.05)
        with pytest.raises(ValueError, match="treatment_share"):
            rerandomization_aa(np.arange(10.0), treatment_share=1.0)
        with pytest.raises(ValueError, match="NaN"):
            rerandomization_aa([1.0, 2.0, np.nan, 4.0])
