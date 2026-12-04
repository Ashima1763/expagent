"""Tests for the pre-period simulation that CUPED uses as a covariate."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from expagent.simulator import (
    SESSION_COLUMNS,
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    NoveltyConfig,
    Pathologies,
    SeasonalityConfig,
    SRMConfig,
    TreatmentEffect,
    Unit,
    simulate,
    simulate_pre_period,
)
from expagent.stats import welch_ttest

SMALL = MarketplaceConfig(n_riders=4_000, n_drivers=400, n_cities=3, n_days=14)


def make(**overrides) -> ExperimentScenario:
    base = dict(
        name="pre_period_test",
        hypothesis="Treatment changes rider behaviour.",
        primary_metric=Metric.RIDE_COMPLETED,
        marketplace=SMALL,
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.10),),
        seed=3,
    )
    base.update(overrides)
    return ExperimentScenario(**base)


def per_rider(sessions: pd.DataFrame, n_riders: int, column: str = "ride_completed"):
    """Per-rider totals, with 0 for riders who had no sessions."""
    totals = sessions.groupby("rider_id")[column].sum()
    return totals.reindex(np.arange(n_riders), fill_value=0).to_numpy(dtype=float)


def test_schema_and_calendar():
    pre = simulate_pre_period(make())
    assert list(pre.columns) == [c for c in SESSION_COLUMNS if c != "variant"]
    assert pre["day"].min() == -14 and pre["day"].max() == -1
    assert (pre["weekday"] == pre["day"] % 7).all()
    assert pre["weekday"].between(0, 6).all()
    assert pre["session_id"].is_unique
    assert pre["day"].is_monotonic_increasing
    # Day -7 is a Monday, like day 0.
    assert set(pre.loc[pre["day"] == -7, "weekday"]) == {0}
    # Fares and waits exist exactly for completed rides; completion needs a request.
    assert (pre["fare"].notna() == pre["ride_completed"]).all()
    assert (pre["wait_time"].notna() == pre["ride_completed"]).all()
    assert not (pre["ride_completed"] & ~pre["ride_requested"]).any()


@pytest.mark.parametrize("n_days", [1, 7, 30])
def test_custom_length(n_days):
    pre = simulate_pre_period(make(), n_days=n_days)
    assert sorted(pre["day"].unique()) == list(range(-n_days, 0))


@pytest.mark.parametrize(
    ("unit", "id_column"), [(Unit.RIDER, "rider_id"), (Unit.DRIVER, "driver_id")]
)
def test_unit_id_matches_the_experiment_unit(unit, id_column):
    pre = simulate_pre_period(make(unit=unit))
    assert (pre["unit_id"] == pre[id_column]).all()


def test_same_population_as_the_experiment():
    scenario = make()
    result = simulate(scenario)
    pre = simulate_pre_period(scenario)
    rider_city = result.riders.set_index("rider_id")["city"]
    driver_city = result.drivers.set_index("driver_id")["city"]
    assert (pre["city"].to_numpy() == rider_city.loc[pre["rider_id"]].to_numpy()).all()
    assert (pre["city"].to_numpy() == driver_city.loc[pre["driver_id"]].to_numpy()).all()


def test_deterministic_and_independent_of_the_experiment_period():
    a = simulate_pre_period(make())
    pd.testing.assert_frame_equal(a, simulate_pre_period(make()))
    assert not a.equals(simulate_pre_period(make(seed=4)))
    # The pre-period draws its own shocks, sessions and outcomes: none of the
    # treatment settings change it.
    other = make(
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=-0.3),),
        pathologies=Pathologies(
            srm=SRMConfig(enabled=True, actual_treatment_share=0.6),
            novelty=NoveltyConfig(enabled=True),
        ),
    )
    pd.testing.assert_frame_equal(a, simulate_pre_period(other))


def test_baseline_rates_match_the_marketplace():
    m = SMALL.model_copy(update={"n_riders": 20_000, "n_drivers": 2_000})
    pre = simulate_pre_period(make(marketplace=m))
    sessions_per_rider_day = len(pre) / (m.n_riders * m.n_days)
    assert sessions_per_rider_day == pytest.approx(m.sessions_per_rider_per_day, rel=0.03)
    assert pre["ride_requested"].mean() == pytest.approx(m.base_request_rate, rel=0.03)
    completion = pre.loc[pre["ride_requested"], "ride_completed"].mean()
    assert completion == pytest.approx(m.base_completion_rate, rel=0.02)
    assert pre["fare"].mean() == pytest.approx(m.fare_mean, rel=0.02)


def test_no_treatment_effect_in_the_pre_period():
    """Riders later assigned to treatment look exactly like control riders beforehand."""
    scenario = make(
        effects=(TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.25),),
        marketplace=SMALL.model_copy(update={"n_riders": 20_000, "n_drivers": 2_000}),
    )
    result = simulate(scenario)
    pre_totals = per_rider(simulate_pre_period(scenario), scenario.marketplace.n_riders)
    exp_totals = per_rider(result.sessions, scenario.marketplace.n_riders)
    treated = (result.assignments.sort_values("unit_id")["variant"] == "treatment").to_numpy()

    during = welch_ttest(exp_totals[~treated], exp_totals[treated])
    before = welch_ttest(pre_totals[~treated], pre_totals[treated])
    assert during.p_value < 1e-10
    assert before.p_value > 0.01
    assert abs(before.relative_lift) < 0.03


def test_pre_period_predicts_the_experiment_period():
    """Persistent rider heterogeneity makes the pre-period a useful CUPED covariate."""
    scenario = make()
    n = scenario.marketplace.n_riders
    exp_totals = per_rider(simulate(scenario).sessions, n)
    pre_totals = per_rider(simulate_pre_period(scenario), n)
    rho = stats.pearsonr(pre_totals, exp_totals).statistic
    assert 0.45 < rho < 0.7


def test_seasonality_continues_backwards():
    scenario = make(
        pathologies=Pathologies(
            seasonality=SeasonalityConfig(enabled=True, weekly_amplitude=0.3, peak_weekday=5)
        )
    )
    counts = simulate_pre_period(scenario)["weekday"].value_counts()
    assert counts.idxmax() == 5
    assert counts.idxmin() in (1, 2)


def test_rejects_city_day_units_and_bad_lengths():
    with pytest.raises(ValueError, match="city-day"):
        simulate_pre_period(make(unit=Unit.CITY_DAY))
    with pytest.raises(ValueError, match="n_days"):
        simulate_pre_period(make(), n_days=0)
