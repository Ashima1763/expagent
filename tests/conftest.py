"""Shared fixtures for the warehouse tests: small simulated experiments, loaded once."""

from collections.abc import Iterator

import pytest

from expagent.simulator import (
    ExperimentScenario,
    MarketplaceConfig,
    Metric,
    TreatmentEffect,
    Unit,
    simulate,
    simulate_pre_period,
)
from expagent.warehouse import Warehouse

SMALL_MARKET = MarketplaceConfig(n_riders=3_000, n_drivers=300, n_cities=3, n_days=14)


def small_scenario(unit: Unit = Unit.RIDER, seed: int = 5, **overrides) -> ExperimentScenario:
    """A small experiment with lifts on requests, fares and wait times."""
    base = dict(
        name=f"wh_{unit}_{seed}".replace("_", "-"),
        hypothesis="A new pickup flow increases requests.",
        unit=unit,
        primary_metric=Metric.RIDE_COMPLETED,
        guardrail_metrics=(Metric.WAIT_TIME, Metric.FARE),
        effects=(
            TreatmentEffect(metric=Metric.RIDE_REQUESTED, relative_lift=0.05),
            TreatmentEffect(metric=Metric.FARE, relative_lift=-0.02),
            TreatmentEffect(metric=Metric.WAIT_TIME, relative_lift=0.03),
        ),
        marketplace=SMALL_MARKET,
        seed=seed,
    )
    base.update(overrides)
    return ExperimentScenario(**base)


@pytest.fixture
def make_scenario():
    """The :func:`small_scenario` factory, for tests that build their own experiments."""
    return small_scenario


@pytest.fixture(scope="module")
def loaded() -> Iterator[tuple[Warehouse, dict]]:
    """One in-memory warehouse holding a rider, a driver and a city-day experiment.

    Yields the warehouse and ``{unit: (SimulationResult, pre_period or None)}``.
    """
    results = {}
    with Warehouse() as wh:
        for unit in Unit:
            scenario = small_scenario(unit)
            result = simulate(scenario)
            pre = None if unit is Unit.CITY_DAY else simulate_pre_period(scenario, 7)
            wh.load(result, pre_period=pre)
            results[unit] = (result, pre)
        yield wh, results
