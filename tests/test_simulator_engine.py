"""Tests for simulator v1: populations, assignment, sessions and ground-truth lifts."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expagent.simulator import (
    SESSION_COLUMNS,
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    Pathologies,
    SRMConfig,
    TreatmentEffect,
    Unit,
    Variant,
    load_scenario,
    realised_lifts,
    simulate,
    variant_summary,
)
from expagent.simulator.assignment import bernoulli_assignment, complete_assignment

EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios" / "examples"

SMALL = MarketplaceConfig(n_riders=3_000, n_drivers=300, n_cities=3, n_days=7)

LIFTS = {
    Metric.RIDE_REQUESTED: 0.05,
    Metric.RIDE_COMPLETED: 0.08,
    Metric.FARE: -0.04,
    Metric.WAIT_TIME: 0.10,
}


def make(**overrides) -> ExperimentScenario:
    base = dict(
        name="sim_test",
        hypothesis="Treatment changes rider behaviour.",
        primary_metric=Metric.RIDE_REQUESTED,
        marketplace=SMALL,
    )
    base.update(overrides)
    return ExperimentScenario(**base)


def with_lifts(lifts: dict[Metric, float], **overrides) -> ExperimentScenario:
    effects = [TreatmentEffect(metric=m, relative_lift=v) for m, v in lifts.items()]
    return make(effects=effects, **overrides)


# --- shape and invariants -------------------------------------------------------------


def test_sessions_schema_and_types():
    s = simulate(make()).sessions
    assert tuple(s.columns) == SESSION_COLUMNS
    assert isinstance(s["variant"].dtype, pd.CategoricalDtype)
    assert list(s["variant"].cat.categories) == [Variant.CONTROL, Variant.TREATMENT]
    assert s["ride_requested"].dtype == bool and s["ride_completed"].dtype == bool
    assert s["session_id"].is_unique
    assert s["day"].is_monotonic_increasing


def test_session_invariants():
    r = simulate(make())
    s = r.sessions
    assert not (s["ride_completed"] & ~s["ride_requested"]).any(), "completed implies requested"
    assert s["fare"].notna().equals(s["ride_completed"])
    assert s["wait_time"].notna().equals(s["ride_completed"])
    assert (s["fare"].dropna() > 0).all() and (s["wait_time"].dropna() > 0).all()
    assert s["weekday"].equals(s["day"] % 7)
    assert s["day"].between(0, SMALL.n_days - 1).all()
    # Each session's driver is from the rider's city.
    driver_city = r.drivers.set_index("driver_id")["city"]
    assert (driver_city.loc[s["driver_id"]].to_numpy() == s["city"].to_numpy()).all()
    rider_city = r.riders.set_index("rider_id")["city"]
    assert (rider_city.loc[s["rider_id"]].to_numpy() == s["city"].to_numpy()).all()


def test_populations():
    r = simulate(make())
    assert len(r.riders) == SMALL.n_riders and len(r.drivers) == SMALL.n_drivers
    assert set(r.drivers["city"]) == set(range(SMALL.n_cities)), "every city has drivers"
    h = SMALL.rider_heterogeneity
    assert r.riders["request_propensity"].between(1 - h, 1 + h).all()
    assert r.riders["activity"].mean() == pytest.approx(1.0, abs=0.05)
    # Speed factors are normalised to mean exactly 1 within each city.
    city_means = r.drivers.groupby("city")["speed_factor"].mean()
    np.testing.assert_allclose(city_means.to_numpy(), 1.0)


def test_baseline_rates_match_config():
    m = MarketplaceConfig(n_riders=20_000, n_days=7)
    s = simulate(make(marketplace=m)).sessions
    expected_sessions = m.n_riders * m.n_days * m.sessions_per_rider_per_day
    assert len(s) == pytest.approx(expected_sessions, rel=0.03)
    assert s["ride_requested"].mean() == pytest.approx(m.base_request_rate, rel=0.03)
    completion = s.loc[s["ride_requested"], "ride_completed"].mean()
    assert completion == pytest.approx(m.base_completion_rate, rel=0.02)
    assert s["fare"].mean() == pytest.approx(m.fare_mean, rel=0.03)
    assert s["wait_time"].mean() == pytest.approx(m.wait_time_mean_min, rel=0.03)


def test_same_seed_is_deterministic_and_seeds_differ():
    a, b = simulate(make(seed=7)), simulate(make(seed=7))
    pd.testing.assert_frame_equal(a.sessions, b.sessions)
    pd.testing.assert_frame_equal(a.assignments, b.assignments)
    c = simulate(make(seed=8))
    assert not a.sessions["ride_requested"].equals(c.sessions["ride_requested"])


def test_assignment_does_not_depend_on_effects():
    """Population and assignment streams are independent of the outcome model."""
    a = simulate(make(seed=3))
    b = simulate(with_lifts(LIFTS, seed=3))
    pd.testing.assert_frame_equal(a.assignments, b.assignments)
    pd.testing.assert_frame_equal(
        a.sessions[["day", "rider_id", "driver_id", "variant"]],
        b.sessions[["day", "rider_id", "driver_id", "variant"]],
    )


# --- assignment ------------------------------------------------------------------------


def test_rider_assignment_is_consistent_and_binomial():
    scenario = make(treatment_share=0.3)
    r = simulate(scenario)
    per_rider = r.sessions.groupby("rider_id")["variant"].nunique()
    assert (per_rider == 1).all(), "a rider never switches arms"
    assert (r.sessions["unit_id"] == r.sessions["rider_id"]).all()
    n_treated = int((r.assignments["variant"] == Variant.TREATMENT).sum())
    # The realised split is Binomial(n, share): it should not look like an SRM.
    assert stats.binomtest(n_treated, len(r.assignments), 0.3).pvalue > 1e-3


def test_driver_assignment_sets_session_arm():
    r = simulate(make(unit=Unit.DRIVER))
    s = r.sessions
    assert (s["unit_id"] == s["driver_id"]).all()
    arm = r.assignments.set_index("unit_id")["variant"]
    assert (arm.loc[s["driver_id"]].to_numpy() == s["variant"].to_numpy()).all()
    assert len(r.assignments) == SMALL.n_drivers


def test_city_day_assignment_is_a_balanced_cluster_design():
    r = simulate(make(unit=Unit.CITY_DAY))
    s = r.sessions
    assert (s.groupby(["city", "day"])["variant"].nunique() == 1).all()
    assert (s["unit_id"] == s["city"] * SMALL.n_days + s["day"]).all()
    n_clusters = SMALL.n_cities * SMALL.n_days
    assert len(r.assignments) == n_clusters
    assert (r.assignments["variant"] == Variant.TREATMENT).sum() == round(0.5 * n_clusters)


def test_bernoulli_assignment_share():
    rng = np.random.default_rng(0)
    treated = bernoulli_assignment(100_000, 0.2, rng)
    assert treated.mean() == pytest.approx(0.2, abs=0.005)


@pytest.mark.parametrize("n_units, share, expected", [(10, 0.5, 5), (10, 0.01, 1), (3, 0.99, 2)])
def test_complete_assignment_keeps_both_arms(n_units, share, expected):
    treated = complete_assignment(n_units, share, np.random.default_rng(1))
    assert treated.sum() == expected


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_assignment_rejects_degenerate_share(share):
    with pytest.raises(ValueError):
        bernoulli_assignment(10, share, np.random.default_rng(0))
    with pytest.raises(ValueError):
        complete_assignment(10, share, np.random.default_rng(0))


def test_complete_assignment_needs_two_units():
    with pytest.raises(ValueError, match="two units"):
        complete_assignment(1, 0.5, np.random.default_rng(0))


# --- ground truth ----------------------------------------------------------------------


def _mean_realised_lifts(scenario: ExperimentScenario, n_reps: int) -> pd.DataFrame:
    rows = [
        realised_lifts(simulate(scenario.model_copy(update={"seed": seed})).sessions)
        for seed in range(n_reps)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("unit", list(Unit))
def test_realised_lift_matches_ground_truth(unit):
    """Across replications, the mean realised lift is within sampling error of the truth.

    For each metric we check |mean - truth| < 4 standard errors of the mean, where the
    standard error is estimated from the spread of the replications. The ratio-of-means
    estimator has O(1/n) bias, which is negligible at these sample sizes.
    """
    scenario = with_lifts(LIFTS, unit=unit)
    reps = _mean_realised_lifts(scenario, n_reps=50)
    truth = scenario.ground_truth()
    for metric in Metric:
        est = reps[metric]
        se = est.std(ddof=1) / np.sqrt(len(est))
        assert abs(est.mean() - truth[metric]) < 4 * se + 1e-3, (unit, metric)


def test_aa_scenario_has_zero_lift():
    reps = _mean_realised_lifts(make(), n_reps=50)
    for metric in Metric:
        se = reps[metric].std(ddof=1) / np.sqrt(len(reps))
        assert abs(reps[metric].mean()) < 4 * se + 1e-3, metric


def test_single_large_run_recovers_lift():
    m = MarketplaceConfig(n_riders=40_000, n_days=14)
    scenario = with_lifts({Metric.RIDE_REQUESTED: 0.10}, marketplace=m, seed=5)
    lifts = realised_lifts(simulate(scenario).sessions)
    assert lifts[Metric.RIDE_REQUESTED] == pytest.approx(0.10, abs=0.02)
    # Completion rate is unchanged, so completed rides inherit the request lift.
    assert lifts[Metric.RIDE_COMPLETED] == pytest.approx(0.10, abs=0.025)


def test_completed_lift_inherits_request_lift_unless_configured():
    only_request = with_lifts({Metric.RIDE_REQUESTED: 0.04})
    assert only_request.true_lift(Metric.RIDE_COMPLETED) == pytest.approx(0.04)
    both = with_lifts({Metric.RIDE_REQUESTED: 0.04, Metric.RIDE_COMPLETED: -0.01})
    assert both.true_lift(Metric.RIDE_COMPLETED) == pytest.approx(-0.01)
    only_completed = with_lifts({Metric.RIDE_COMPLETED: 0.02})
    assert only_completed.true_lift(Metric.RIDE_REQUESTED) == 0.0
    assert only_completed.ground_truth()[Metric.RIDE_COMPLETED] == pytest.approx(0.02)


def test_result_exposes_ground_truth():
    r = simulate(with_lifts(LIFTS))
    assert r.ground_truth == LIFTS


# --- validation and warnings -----------------------------------------------------------


def test_infeasible_request_lift_rejected():
    with pytest.raises(ValueError, match="request probability"):
        simulate(with_lifts({Metric.RIDE_REQUESTED: 0.9}))


def test_infeasible_completion_lift_rejected():
    with pytest.raises(ValueError, match="complete"):
        simulate(with_lifts({Metric.RIDE_COMPLETED: 0.3}))


def test_too_few_drivers_rejected():
    m = MarketplaceConfig(n_riders=100, n_drivers=2, n_cities=3, n_days=2)
    with pytest.raises(ValueError, match="driver per city"):
        simulate(make(marketplace=m))


def test_pathologies_are_injected_without_warnings():
    """Simulator v1 warned that pathologies were ignored; since Day 3 they are injected."""
    scenario = make(
        pathologies=Pathologies(srm=SRMConfig(enabled=True, actual_treatment_share=0.55))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulate(scenario)


def test_variant_summary_columns():
    summary = variant_summary(simulate(make()).sessions)
    assert list(summary.index) == [Variant.CONTROL, Variant.TREATMENT]
    assert list(summary.columns) == ["n_sessions", "n_completed", *[m.value for m in Metric]]
    assert summary["n_sessions"].sum() == len(simulate(make()).sessions)


def test_realised_lifts_needs_both_arms():
    s = simulate(make()).sessions
    with pytest.raises(ValueError, match="no sessions"):
        realised_lifts(s[s["variant"] == Variant.CONTROL])


def test_example_clean_scenario_simulates():
    scenario = load_scenario(EXAMPLES / "referral_reward_clean.yaml")
    lifts = realised_lifts(simulate(scenario).sessions)
    assert lifts[Metric.RIDE_REQUESTED] == pytest.approx(0.04, abs=0.03)
