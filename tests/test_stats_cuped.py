"""Tests for CUPED variance reduction.

Checks against closed forms (θ is the OLS slope, θ = 0 is the plain Welch test, the
ANCOVA slope reproduces the regression coefficient), against theory by Monte Carlo
(variance falls by ρ², the estimate stays unbiased, intervals keep their coverage, A/A
stays calibrated, power matches the Day 5 calculator) and on simulator output.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    TreatmentEffect,
    load_scenario,
    simulate,
    simulate_pre_period,
)
from expagent.stats import (
    Alternative,
    CUPEDResult,
    TestKind,
    cuped_adjust,
    cuped_from_sessions,
    cuped_planning_sd,
    cuped_theta,
    cuped_ttest,
    power_means,
    sample_size_means,
    simulate_aa,
    welch_ttest,
)


def correlated(rng: np.random.Generator, n: int, rho: float, effect: float = 0.0):
    """Standard-normal covariate and outcome with correlation ``rho``, outcome + effect."""
    x = rng.standard_normal(n)
    y = rho * x + math.sqrt(1.0 - rho**2) * rng.standard_normal(n) + effect
    return y, x


def count_units(rng: np.random.Generator, n: int, lift: float = 0.0):
    """Skewed per-unit counts like the simulator's: a persistent gamma rate per unit,
    observed once before (covariate) and once during the test (outcome)."""
    rate = rng.gamma(2.0, 1.0, n)
    return rng.poisson(rate * (1.0 + lift)).astype(float), rng.poisson(rate).astype(float)


# --- closed forms ---------------------------------------------------------------------


class TestTheta:
    def test_matches_the_ols_slope(self):
        y, x = correlated(np.random.default_rng(0), 500, 0.6)
        assert cuped_theta(y, x) == pytest.approx(stats.linregress(x, y).slope, rel=1e-12)
        assert cuped_theta(2.0 * y + 5.0, x) == pytest.approx(2.0 * cuped_theta(y, x))

    def test_validation(self):
        with pytest.raises(ValueError, match="constant"):
            cuped_theta([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])
        with pytest.raises(ValueError, match="differ in length"):
            cuped_theta([1.0, 2.0, 3.0], [1.0, 2.0])
        with pytest.raises(ValueError, match="NaN"):
            cuped_theta([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])


class TestAdjust:
    def test_formula(self):
        adjusted = cuped_adjust([10.0, 20.0], [1.0, 3.0], theta=2.0, covariate_mean=2.0)
        np.testing.assert_allclose(adjusted, [12.0, 18.0])

    def test_validation(self):
        with pytest.raises(ValueError, match="finite"):
            cuped_adjust([1.0], [1.0], theta=np.nan, covariate_mean=0.0)
        with pytest.raises(ValueError, match="differ in length"):
            cuped_adjust([1.0, 2.0], [1.0], theta=1.0, covariate_mean=0.0)


class TestCupedTtest:
    def setup_method(self):
        rng = np.random.default_rng(1)
        self.yc, self.xc = correlated(rng, 400, 0.7)
        self.yt, self.xt = correlated(rng, 450, 0.7, effect=0.15)

    def test_theta_zero_is_the_plain_welch_test(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt, theta=0.0, metric="m")
        plain = welch_ttest(self.yc, self.yt, metric="m")
        assert r.result.test is TestKind.CUPED_WELCH_T
        assert r.result.model_dump(exclude={"test"}) == plain.model_dump(exclude={"test"})
        assert r.unadjusted == plain
        assert r.variance_reduction == pytest.approx(0.0, abs=1e-12)

    def test_default_theta_is_estimated_from_both_arms(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt)
        pooled = cuped_theta(np.r_[self.yc, self.yt], np.r_[self.xc, self.xt])
        assert r.theta == pytest.approx(pooled)
        rho = stats.pearsonr(np.r_[self.yc, self.yt], np.r_[self.xc, self.xt]).statistic
        assert r.correlation == pytest.approx(rho, rel=1e-10)

    def test_adjusted_means_and_effect(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt)
        x_bar = np.r_[self.xc, self.xt].mean()
        assert r.result.control_estimate == pytest.approx(
            self.yc.mean() - r.theta * (self.xc.mean() - x_bar)
        )
        assert r.result.treatment_estimate == pytest.approx(
            self.yt.mean() - r.theta * (self.xt.mean() - x_bar)
        )
        expected = (self.yt.mean() - self.yc.mean()) - r.theta * (self.xt.mean() - self.xc.mean())
        assert r.result.absolute_effect == pytest.approx(expected)

    def test_ancova_slope_reproduces_the_regression_coefficient(self):
        """With θ = the within-arm slope, CUPED's effect is OLS's coefficient on T in
        ``Y ~ 1 + T + X`` (the textbook ANCOVA estimator)."""
        y = np.r_[self.yc, self.yt]
        x = np.r_[self.xc, self.xt]
        t = np.r_[np.zeros(self.yc.size), np.ones(self.yt.size)]
        design = np.column_stack([np.ones_like(y), t, x])
        (_, beta_t, beta_x), *_ = np.linalg.lstsq(design, y, rcond=None)
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt, theta=beta_x)
        assert r.result.absolute_effect == pytest.approx(beta_t, rel=1e-10)

    def test_variance_reduction_matches_rho_squared(self):
        rng = np.random.default_rng(2)
        yc, xc = correlated(rng, 50_000, 0.6)
        yt, xt = correlated(rng, 50_000, 0.6, effect=0.05)
        r = cuped_ttest(yc, xc, yt, xt)
        assert r.correlation == pytest.approx(0.6, abs=0.01)
        assert r.variance_reduction == pytest.approx(0.36, abs=0.01)
        assert r.effective_sample_multiplier == pytest.approx(1.0 / 0.64, rel=0.03)
        assert r.result.standard_error < r.unadjusted.standard_error

    def test_useless_covariate_changes_little(self):
        rng = np.random.default_rng(3)
        yc, yt = rng.standard_normal(5_000), rng.standard_normal(5_000)
        xc, xt = rng.standard_normal(5_000), rng.standard_normal(5_000)
        r = cuped_ttest(yc, xc, yt, xt)
        assert abs(r.variance_reduction) < 0.005
        assert r.result.absolute_effect == pytest.approx(r.unadjusted.absolute_effect, abs=0.01)

    def test_a_bad_supplied_theta_can_increase_variance(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt, theta=-2.0)
        assert r.variance_reduction < 0
        assert r.effective_sample_multiplier < 1

    @pytest.mark.parametrize("alternative", ["greater", "less"])
    def test_one_sided_alternatives(self, alternative):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt, alternative=alternative)
        assert r.result.alternative is Alternative(alternative)
        assert r.unadjusted.alternative is Alternative(alternative)
        two = cuped_ttest(self.yc, self.xc, self.yt, self.xt)
        expected = two.result.p_value / 2
        if alternative == "less":
            expected = 1 - expected
        assert r.result.p_value == pytest.approx(expected, rel=1e-6)

    def test_validation(self):
        with pytest.raises(ValueError, match="control outcome and covariate differ"):
            cuped_ttest([1.0, 2.0, 3.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0])
        with pytest.raises(ValueError, match="treatment outcome needs at least 2"):
            cuped_ttest([1.0, 2.0], [1.0, 2.0], [1.0], [1.0])
        with pytest.raises(ValueError, match="constant"):
            cuped_ttest([1.0, 2.0], [1.0, 1.0], [3.0, 4.0], [1.0, 1.0])

    def test_result_serialises_and_summarises(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt, metric="rides", alternative="greater")
        again = CUPEDResult.model_validate_json(r.model_dump_json())
        assert again == r
        text = r.summary()
        assert text.startswith("rides:") and "cuped_welch_t" in text and "CUPED: variance -" in text
        with pytest.raises(ValueError, match="extra"):
            CUPEDResult(**r.model_dump(), extra=1)

    def test_effective_sample_multiplier_is_infinite_without_remaining_variance(self):
        r = cuped_ttest(self.yc, self.xc, self.yt, self.xt)
        assert r.model_copy(update={"variance_reduction": 1.0}).effective_sample_multiplier == (
            math.inf
        )


# --- Monte Carlo: unbiased, lower variance, calibrated --------------------------------


def test_monte_carlo_unbiased_with_lower_variance_and_correct_coverage():
    rng = np.random.default_rng(4)
    rho, effect, n, reps = 0.7, 0.1, 300, 3_000
    raw, adj, covered = np.empty(reps), np.empty(reps), 0
    for i in range(reps):
        yc, xc = correlated(rng, n, rho)
        yt, xt = correlated(rng, n, rho, effect=effect)
        r = cuped_ttest(yc, xc, yt, xt)
        raw[i], adj[i] = r.unadjusted.absolute_effect, r.result.absolute_effect
        covered += r.result.ci_lower <= effect <= r.result.ci_upper
    # Unbiased: the mean estimate is within 3 Monte Carlo SEs of the truth.
    assert abs(adj.mean() - effect) < 3 * adj.std() / math.sqrt(reps)
    # Variance falls by rho^2 (0.49), i.e. the SD by sqrt(1 - rho^2).
    assert adj.var() / raw.var() == pytest.approx(1 - rho**2, abs=0.04)
    # The reported SE matches the actual spread, so 95% intervals cover ~95%.
    assert 0.935 <= covered / reps <= 0.965


def test_cuped_removes_the_bias_from_chance_imbalance():
    """When treatment happens to get heavier users (x̄_t > x̄_c), the raw estimate is too
    high and CUPED corrects it: raw errors track the imbalance, CUPED errors don't."""
    rng = np.random.default_rng(5)
    rho, reps = 0.8, 2_000
    imbalance, raw_err, adj_err = np.empty(reps), np.empty(reps), np.empty(reps)
    for i in range(reps):
        yc, xc = correlated(rng, 200, rho)
        yt, xt = correlated(rng, 200, rho)
        r = cuped_ttest(yc, xc, yt, xt)
        imbalance[i] = xt.mean() - xc.mean()
        raw_err[i], adj_err[i] = r.unadjusted.absolute_effect, r.result.absolute_effect
    assert stats.linregress(imbalance, raw_err).slope == pytest.approx(rho, abs=0.05)
    assert abs(stats.linregress(imbalance, adj_err).slope) < 0.05


def test_aa_false_positive_rate_on_skewed_counts():
    def replicate(rng):
        yc, xc = count_units(rng, 250)
        yt, xt = count_units(rng, 250)
        return cuped_ttest(yc, xc, yt, xt).result

    r = simulate_aa(replicate, 2_000, seed=6)
    assert r.is_calibrated()
    assert 0.035 <= r.false_positive_rate <= 0.065


def test_power_matches_the_calculator_with_the_planning_sd():
    """Plan with ``cuped_planning_sd`` and the Day 5 calculator: CUPED reaches the target
    power with the smaller sample, while the raw test on the same data falls short."""
    rho, sd, effect = 0.6, 1.0, 0.2
    plan = sample_size_means(cuped_planning_sd(sd, rho), mde=effect)
    raw_plan = sample_size_means(sd, mde=effect)
    assert plan.n_control < raw_plan.n_control
    assert plan.n_control == pytest.approx(raw_plan.n_control * (1 - rho**2), rel=0.02)

    rng = np.random.default_rng(7)
    reps, hits_cuped, hits_raw = 2_000, 0, 0
    for _ in range(reps):
        yc, xc = correlated(rng, plan.n_control, rho)
        yt, xt = correlated(rng, plan.n_treatment, rho, effect=effect)
        r = cuped_ttest(yc, xc, yt, xt)
        hits_cuped += r.result.significant
        hits_raw += r.unadjusted.significant
    se = math.sqrt(0.8 * 0.2 / reps)
    assert hits_cuped / reps == pytest.approx(0.8, abs=3.5 * se)
    raw_power = power_means(effect, sd, plan.n_control, plan.n_treatment)
    assert hits_raw / reps == pytest.approx(raw_power, abs=3.5 * se)
    assert raw_power < 0.65


class TestPlanningSd:
    def test_values(self):
        assert cuped_planning_sd(2.0, 0.0) == 2.0
        assert cuped_planning_sd(2.0, 0.6) == pytest.approx(1.6)
        assert cuped_planning_sd(2.0, -0.6) == pytest.approx(1.6)
        assert cuped_planning_sd(2.0, 1.0) == 0.0

    @pytest.mark.parametrize(("sd", "rho"), [(-1.0, 0.5), (np.nan, 0.5), (1.0, 1.5)])
    def test_validation(self, sd, rho):
        with pytest.raises(ValueError):
            cuped_planning_sd(sd, rho)


# --- from sessions --------------------------------------------------------------------


def toy_sessions():
    sessions = pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 3, 3, 3, 4, 5],
            "variant": ["control"] * 3 + ["treatment"] * 3 + ["control", "treatment"],
            "ride_completed": [1, 0, 1, 1, 1, 0, 0, 1],
            "fare": [100.0, np.nan, 80.0, 90.0, 110.0, np.nan, np.nan, 70.0],
        }
    )
    pre = pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 3, 9],  # unit 4 and 5 have no pre-period; 9 not in test
            "ride_completed": [1, 1, 0, 1, 1],
            "ride_requested": [1, 1, 1, 1, 1],
        }
    )
    return sessions, pre


class TestFromSessions:
    def test_matches_manual_aggregation(self):
        sessions, pre = toy_sessions()
        r = cuped_from_sessions(sessions, pre, "ride_completed")
        # Control units 1, 2, 4: outcomes 1, 1, 0 and pre totals 2, 0, 0 (4 had none).
        # Treatment units 3, 5: outcomes 2, 1 and pre totals 1, 0 (5 had none).
        manual = cuped_ttest([1, 1, 0], [2, 0, 0], [2, 1], [1, 0], metric="ride_completed per unit")
        assert r == manual

    def test_nan_counts_as_zero_and_other_covariate_columns(self):
        sessions, pre = toy_sessions()
        r = cuped_from_sessions(sessions, pre, "fare", covariate_column="ride_requested")
        manual = cuped_ttest([100, 80, 0], [2, 1, 0], [200, 70], [1, 0], metric="fare per unit")
        assert r == manual

    def test_validation(self):
        sessions, pre = toy_sessions()
        with pytest.raises(ValueError, match="sessions is missing"):
            cuped_from_sessions(sessions, pre, "wait_time")
        with pytest.raises(ValueError, match="pre_sessions is missing"):
            cuped_from_sessions(sessions, pre.drop(columns="unit_id"), "ride_completed")
        mixed = sessions.assign(variant=["control"] * 4 + ["treatment"] * 4)
        with pytest.raises(ValueError, match="both arms"):
            cuped_from_sessions(mixed, pre, "ride_completed")
        with pytest.raises(ValueError, match="no units in the 'treatment' arm"):
            cuped_from_sessions(sessions.assign(variant="control"), pre, "ride_completed")


# --- simulator ------------------------------------------------------------------------


SIM_MARKET = MarketplaceConfig(n_riders=6_000, n_drivers=600, n_cities=3, n_days=14)


def scenario(seed: int) -> ExperimentScenario:
    return ExperimentScenario(
        name="cuped_sim",
        hypothesis="A cheaper fare option raises ride requests.",
        primary_metric=Metric.RIDE_COMPLETED,
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.05),),
        marketplace=SIM_MARKET,
        seed=seed,
    )


def test_on_simulator_output_unbiased_and_tighter():
    """Over 40 seeds: completed rides per rider, with the pre-period total as covariate.
    CUPED's relative lift is centred on the ground truth and spreads less than the raw
    estimate, and every run removes roughly ρ² (about 30%) of the variance."""
    truth = scenario(0).true_lift(Metric.RIDE_COMPLETED)
    raw, adj, reductions, covered = [], [], [], 0
    for seed in range(40):
        s = scenario(seed)
        r = cuped_from_sessions(simulate(s).sessions, simulate_pre_period(s), "ride_completed")
        raw.append(r.unadjusted.relative_lift)
        adj.append(r.result.relative_lift)
        reductions.append(r.variance_reduction)
        lo, hi = r.result.relative_ci
        covered += lo <= truth <= hi
        assert r.variance_reduction == pytest.approx(r.correlation**2, abs=0.03)
    raw, adj = np.array(raw), np.array(adj)
    assert abs(adj.mean() - truth) < 4 * adj.std(ddof=1) / math.sqrt(adj.size)
    assert adj.std(ddof=1) < raw.std(ddof=1)
    assert 0.2 < np.mean(reductions) < 0.45
    assert covered >= 35  # 95% intervals: expect 38 of 40


def test_example_scenario_cuped_vs_raw():
    """The clean example scenario: CUPED removes about a third of the variance."""
    path = Path(__file__).parents[1] / "scenarios" / "examples" / "referral_reward_clean.yaml"
    s = load_scenario(path)
    r = cuped_from_sessions(simulate(s).sessions, simulate_pre_period(s), "ride_completed")
    assert 0.25 < r.variance_reduction < 0.4
    assert r.result.standard_error < r.unadjusted.standard_error
