"""Tests for delta-method ratio metrics.

The key property: with a session-level metric in a unit-randomized test, sessions from the
same unit are correlated. The delta method at the unit level gets the variance right,
while treating sessions as independent understates it and inflates false positives.
"""

import numpy as np
import pytest

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    TreatmentEffect,
    Unit,
    simulate,
)
from expagent.stats import (
    TestKind,
    delta_method_ratio_test,
    ratio_estimate,
    ratio_test_from_sessions,
    two_proportion_ztest,
    unit_totals,
    welch_ttest,
)


def clustered_arm(rng: np.random.Generator, n_units: int, rate_scale: float = 1.0):
    """Units with heterogeneous session counts and conversion rates (mean rate 1/3)."""
    sessions = rng.poisson(rng.gamma(0.7, 3.0 / 0.7, n_units)) + 1
    rates = np.clip(rng.beta(2.0, 4.0, n_units) * rate_scale, 0.0, 1.0)
    conversions = rng.binomial(sessions, rates)
    return conversions.astype(float), sessions.astype(float)


class TestRatioEstimate:
    def test_hand_computed(self):
        y = np.array([1.0, 0.0, 3.0, 2.0])
        x = np.array([2.0, 1.0, 4.0, 3.0])
        est = ratio_estimate(y, x)
        ratio = 6.0 / 10.0
        # Linearisation: Var(R) = Var(Y - R X) / (n X̄²) with ddof = 1.
        resid = y - ratio * x
        expected_var = resid.var(ddof=1) / (4 * 2.5**2)
        assert est.ratio == pytest.approx(ratio)
        assert est.standard_error == pytest.approx(np.sqrt(expected_var))
        assert est.n_units == 4

    def test_reduces_to_mean_when_denominators_are_one(self):
        y = np.random.default_rng(0).normal(5.0, 2.0, 200)
        est = ratio_estimate(y, np.ones_like(y))
        assert est.ratio == pytest.approx(y.mean())
        assert est.standard_error == pytest.approx(y.std(ddof=1) / np.sqrt(y.size))

    def test_units_with_zero_denominator_are_allowed(self):
        est = ratio_estimate([0.0, 1.0, 2.0], [0.0, 2.0, 2.0])
        assert est.ratio == pytest.approx(0.75)

    @pytest.mark.parametrize(
        "y, x",
        [
            ([1.0, 2.0], [1.0]),  # length mismatch
            ([1.0], [1.0]),  # fewer than two units
            ([1.0, 2.0], [0.0, 0.0]),  # zero denominator
            ([1.0, 2.0], [-1.0, 3.0]),  # negative denominator
            ([1.0, float("nan")], [1.0, 1.0]),
        ],
    )
    def test_validation(self, y, x):
        with pytest.raises(ValueError):
            ratio_estimate(y, x)


class TestDeltaMethodTest:
    def test_matches_welch_z_when_denominators_are_one(self):
        rng = np.random.default_rng(1)
        c, t = rng.normal(3.0, 1.0, 300), rng.normal(3.2, 1.5, 250)
        ratio = delta_method_ratio_test(c, np.ones_like(c), t, np.ones_like(t))
        welch = welch_ttest(c, t)
        assert ratio.test is TestKind.DELTA_METHOD_RATIO_Z and ratio.df is None
        assert ratio.statistic == pytest.approx(welch.statistic)
        assert ratio.standard_error == pytest.approx(welch.standard_error)
        assert ratio.absolute_effect == pytest.approx(welch.absolute_effect)

    @pytest.mark.parametrize("seed", range(30))
    def test_interval_excludes_zero_iff_significant(self, seed):
        rng = np.random.default_rng(seed)
        y_c, x_c = clustered_arm(rng, 300)
        y_t, x_t = clustered_arm(rng, 300, rate_scale=1.08)
        for alternative in ("two-sided", "greater", "less"):
            r = delta_method_ratio_test(y_c, x_c, y_t, x_t, alternative=alternative)
            assert (r.ci_lower > 0 or r.ci_upper < 0) == r.significant

    def test_standard_error_matches_monte_carlo_spread(self):
        rng = np.random.default_rng(2)
        ratios, ses = [], []
        covered = 0
        for _ in range(1_000):
            est = ratio_estimate(*clustered_arm(rng, 500))
            ratios.append(est.ratio)
            ses.append(est.standard_error)
            covered += abs(est.ratio - 1.0 / 3.0) <= 1.959964 * est.standard_error
        assert np.mean(ses) / np.std(ratios) == pytest.approx(1.0, abs=0.08)
        assert 0.93 <= covered / 1_000 <= 0.97

    def test_aa_false_positive_rate_vs_naive_session_level_test(self):
        """Treating correlated sessions as independent inflates false positives; delta doesn't."""
        rng = np.random.default_rng(3)
        reps = 1_000
        delta_fp = naive_fp = 0
        for _ in range(reps):
            y_c, x_c = clustered_arm(rng, 500)
            y_t, x_t = clustered_arm(rng, 500)
            delta_fp += delta_method_ratio_test(y_c, x_c, y_t, x_t).significant
            naive = two_proportion_ztest(
                int(y_c.sum()), int(x_c.sum()), int(y_t.sum()), int(x_t.sum())
            )
            naive_fp += naive.significant
        assert 0.03 <= delta_fp / reps <= 0.075
        assert naive_fp / reps > 0.12

    def test_relative_lift_coverage(self):
        rng = np.random.default_rng(4)
        reps, hits = 1_000, 0
        for _ in range(reps):
            y_c, x_c = clustered_arm(rng, 500)
            y_t, x_t = clustered_arm(rng, 500, rate_scale=1.1)
            r = delta_method_ratio_test(y_c, x_c, y_t, x_t)
            # Clipping at 1 is negligible for Beta(2, 4) * 1.1, so the true lift is 10%.
            hits += r.relative_ci_lower <= 0.10 <= r.relative_ci_upper
        assert 0.93 <= hits / reps <= 0.97

    def test_zero_variance_raises(self):
        ones = np.ones(5)
        with pytest.raises(ValueError):
            delta_method_ratio_test(ones, 2 * ones, ones, 2 * ones)


def scenario(seed: int, unit: Unit = Unit.RIDER) -> ExperimentScenario:
    return ExperimentScenario(
        name="ratio_test",
        hypothesis="The treatment lifts completed rides per session.",
        primary_metric=Metric.RIDE_COMPLETED,
        effects=[TreatmentEffect(metric=Metric.RIDE_COMPLETED, relative_lift=0.06)],
        unit=unit,
        marketplace=MarketplaceConfig(n_riders=4_000, n_drivers=400, n_cities=3, n_days=7),
        seed=seed,
    )


class TestOnSimulatorOutput:
    def test_unit_totals(self):
        sessions = simulate(scenario(0)).sessions
        totals = unit_totals(sessions, "fare", "ride_completed")
        assert list(totals.columns) == ["unit_id", "variant", "numerator", "denominator"]
        assert totals["unit_id"].is_unique
        assert totals["numerator"].sum() == pytest.approx(sessions["fare"].sum())
        assert totals["denominator"].sum() == sessions["ride_completed"].sum()
        per_session = unit_totals(sessions, "ride_requested")
        assert per_session["denominator"].sum() == len(sessions)
        assert set(per_session["variant"]) == {"control", "treatment"}

    def test_unit_totals_validation(self):
        sessions = simulate(scenario(0)).sessions
        with pytest.raises(ValueError, match="missing"):
            unit_totals(sessions, "revenue")
        mixed = sessions.head(2).assign(unit_id=7, variant=["control", "treatment"])
        with pytest.raises(ValueError, match="both arms"):
            unit_totals(mixed, "ride_requested")
        with pytest.raises(ValueError, match="no units"):
            ratio_test_from_sessions(sessions, "ride_requested", treatment_label="variant_b")

    def test_intervals_cover_ground_truth_across_seeds(self):
        """Rider-randomized, per-session metric: the CI should cover the true lift ~95%."""
        hits, log_errors = 0, []
        for seed in range(40):
            result = simulate(scenario(seed))
            truth = result.ground_truth[Metric.RIDE_COMPLETED]
            r = ratio_test_from_sessions(result.sessions, "ride_completed")
            hits += r.relative_ci_lower <= truth <= r.relative_ci_upper
            log_errors.append(np.log((1 + r.relative_lift) / (1 + truth)))
        assert hits >= 35  # P(X >= 35 | Binomial(40, 0.95)) ≈ 0.95
        assert r.metric == "ride_completed per session"
        assert abs(np.mean(log_errors)) < 0.02  # the estimate is centred on the truth

    def test_switchback_units_are_city_days(self):
        result = simulate(scenario(1, unit=Unit.CITY_DAY))
        r = ratio_test_from_sessions(result.sessions, "ride_completed")
        m = result.scenario.marketplace
        assert r.n_control + r.n_treatment == m.n_cities * m.n_days
