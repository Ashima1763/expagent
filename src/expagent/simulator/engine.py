"""Simulator v1: sessions and outcomes for one experiment scenario.

The generative model, per rider ``i``, city ``c`` and day ``d``:

* sessions:      ``N_id ~ Poisson(sessions_per_rider_per_day * activity_i)``
* request:       ``P(request) = base_request_rate * propensity_i * shock_cd * (1 + L_req)``
* completion:    ``P(complete | request) = base_completion_rate * (1 + L_cond)``
* fare:          lognormal with mean ``fare_mean * (1 + L_fare)``
* wait time:     gamma with mean ``wait_time_mean_min * speed_driver * (1 + L_wait)``

where the ``L`` terms apply only to treated sessions. Every heterogeneity multiplier has
mean 1 and is independent of assignment, and every lift is multiplicative, so the
population-level relative lift of each metric equals ``scenario.true_lift(metric)``
exactly. ``L_cond`` is backed out of the per-session completion lift, so that
``(1 + L_req) * (1 + L_cond) = 1 + true_lift(ride_completed)``.

Each session is matched to a random driver from the rider's city when it starts. Under
driver randomization, that driver's arm decides the session's arm.

Pathologies (SRM, novelty, spillover, seasonality) are not injected yet. They arrive in
simulator v2, and until then a scenario that enables one triggers a warning.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from expagent.simulator.assignment import (
    VARIANTS,
    bernoulli_assignment,
    complete_assignment,
)
from expagent.simulator.config import ExperimentScenario, Metric, Unit
from expagent.simulator.population import city_weights, generate_drivers, generate_riders

#: Gamma shape of wait times around their mean (shape 2: right-skewed, like real waits).
WAIT_GAMMA_SHAPE = 2.0

SESSION_COLUMNS: tuple[str, ...] = (
    "session_id",
    "day",
    "weekday",
    "city",
    "rider_id",
    "driver_id",
    "unit_id",
    "variant",
    "ride_requested",
    "ride_completed",
    "fare",
    "wait_time",
)


@dataclass(frozen=True)
class SimulationResult:
    """Everything one simulation run produces.

    Attributes:
        scenario: The scenario that was simulated.
        riders: One row per rider (``rider_id``, ``city``, ``activity``,
            ``request_propensity``).
        drivers: One row per driver (``driver_id``, ``city``, ``speed_factor``).
        assignments: One row per randomization unit (``unit_id``, ``variant``; city-day
            designs also carry ``city`` and ``day``).
        sessions: One row per app session, with the columns in :data:`SESSION_COLUMNS`.
            ``fare`` and ``wait_time`` are NaN unless the ride was completed.
    """

    scenario: ExperimentScenario
    riders: pd.DataFrame
    drivers: pd.DataFrame
    assignments: pd.DataFrame
    sessions: pd.DataFrame

    @property
    def ground_truth(self) -> dict[Metric, float]:
        """True relative lift of every metric, as configured in the scenario."""
        return self.scenario.ground_truth()


def _conditional_completion_lift(scenario: ExperimentScenario) -> float:
    """Lift on P(complete | request) implied by the per-session lifts."""
    request = scenario.true_lift(Metric.RIDE_REQUESTED)
    completed = scenario.true_lift(Metric.RIDE_COMPLETED)
    return (1.0 + completed) / (1.0 + request) - 1.0


def _check_feasible(scenario: ExperimentScenario) -> None:
    """Raise if the configured lifts would push a probability above 1."""
    m = scenario.marketplace
    request_lift = scenario.true_lift(Metric.RIDE_REQUESTED)
    max_request = (
        m.base_request_rate
        * (1.0 + m.rider_heterogeneity)
        * (1.0 + m.city_day_noise)
        * max(1.0, 1.0 + request_lift)
    )
    if max_request > 1.0:
        raise ValueError(
            f"infeasible scenario '{scenario.name}': the most active rider's request "
            f"probability would be {max_request:.3f} > 1. Lower base_request_rate, "
            "rider_heterogeneity, city_day_noise or the ride_requested lift."
        )
    max_completion = m.base_completion_rate * max(
        1.0, 1.0 + _conditional_completion_lift(scenario)
    )
    if max_completion > 1.0:
        raise ValueError(
            f"infeasible scenario '{scenario.name}': P(complete | request) would be "
            f"{max_completion:.3f} > 1. Lower base_completion_rate or the "
            "ride_completed lift relative to the ride_requested lift."
        )


def _match_drivers(
    session_city: np.ndarray, driver_city: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Pick a uniformly random driver from each session's city (vectorised)."""
    order = np.argsort(driver_city, kind="stable")
    sizes = np.bincount(driver_city, minlength=int(session_city.max(initial=0)) + 1)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pick = np.floor(rng.random(session_city.size) * sizes[session_city]).astype(np.int64)
    return order[offsets[session_city] + pick]


def simulate(scenario: ExperimentScenario) -> SimulationResult:
    """Simulate one experiment and return tidy DataFrames.

    The run is fully determined by ``scenario.seed``. Population, assignment, sessions and
    outcomes draw from independent random streams, so changing how outcomes are generated
    never changes who was assigned to which arm.
    """
    if scenario.pathologies.active:
        warnings.warn(
            f"scenario '{scenario.name}' enables {scenario.pathologies.active}, but simulator "
            "v1 does not inject pathologies yet; the data will look clean",
            UserWarning,
            stacklevel=2,
        )
    _check_feasible(scenario)

    m = scenario.marketplace
    pop_rng, assign_rng, session_rng, outcome_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(scenario.seed).spawn(4)
    )

    # Populations.
    weights = city_weights(m, pop_rng)
    riders = generate_riders(m, weights, pop_rng)
    drivers = generate_drivers(m, weights, pop_rng)
    shock = pop_rng.uniform(
        1.0 - m.city_day_noise, 1.0 + m.city_day_noise, size=(m.n_cities, m.n_days)
    )

    # Sessions, ordered by day and then rider.
    rate = m.sessions_per_rider_per_day * riders["activity"].to_numpy()
    counts = session_rng.poisson(np.broadcast_to(rate[None, :], (m.n_days, m.n_riders)))
    flat = counts.ravel()
    day = np.repeat(np.repeat(np.arange(m.n_days), m.n_riders), flat)
    rider = np.repeat(np.tile(np.arange(m.n_riders), m.n_days), flat)
    city = riders["city"].to_numpy()[rider]
    driver = _match_drivers(city, drivers["city"].to_numpy(), session_rng)

    # Assignment.
    if scenario.unit is Unit.RIDER:
        unit_treated = bernoulli_assignment(m.n_riders, scenario.treatment_share, assign_rng)
        unit_id = rider
        assignments = pd.DataFrame({"unit_id": riders["rider_id"]})
    elif scenario.unit is Unit.DRIVER:
        unit_treated = bernoulli_assignment(m.n_drivers, scenario.treatment_share, assign_rng)
        unit_id = driver
        assignments = pd.DataFrame({"unit_id": drivers["driver_id"]})
    else:  # Unit.CITY_DAY: a switchback-style cluster design.
        n_clusters = m.n_cities * m.n_days
        unit_treated = complete_assignment(n_clusters, scenario.treatment_share, assign_rng)
        unit_id = city * m.n_days + day
        cluster = np.arange(n_clusters, dtype=np.int64)
        assignments = pd.DataFrame(
            {"unit_id": cluster, "city": cluster // m.n_days, "day": cluster % m.n_days}
        )
    assignments["variant"] = pd.Categorical.from_codes(
        unit_treated.astype(np.int8), categories=list(VARIANTS)
    )
    treated = unit_treated[unit_id]

    # Outcomes.
    lift = scenario.ground_truth()
    n = day.size
    p_request = (
        m.base_request_rate
        * riders["request_propensity"].to_numpy()[rider]
        * shock[city, day]
        * np.where(treated, 1.0 + lift[Metric.RIDE_REQUESTED], 1.0)
    )
    requested = outcome_rng.random(n) < p_request
    p_complete = m.base_completion_rate * np.where(
        treated, 1.0 + _conditional_completion_lift(scenario), 1.0
    )
    completed = requested & (outcome_rng.random(n) < p_complete)

    fare = np.full(n, np.nan)
    wait = np.full(n, np.nan)
    done = completed.nonzero()[0]
    fare_mean = m.fare_mean * np.where(treated[done], 1.0 + lift[Metric.FARE], 1.0)
    fare[done] = outcome_rng.lognormal(np.log(fare_mean) - m.fare_sigma**2 / 2, m.fare_sigma)
    wait_mean = (
        m.wait_time_mean_min
        * drivers["speed_factor"].to_numpy()[driver[done]]
        * np.where(treated[done], 1.0 + lift[Metric.WAIT_TIME], 1.0)
    )
    wait[done] = outcome_rng.gamma(WAIT_GAMMA_SHAPE, wait_mean / WAIT_GAMMA_SHAPE)

    sessions = pd.DataFrame(
        {
            "session_id": np.arange(n, dtype=np.int64),
            "day": day.astype(np.int64),
            "weekday": (day % 7).astype(np.int64),  # day 0 is a Monday
            "city": city,
            "rider_id": rider.astype(np.int64),
            "driver_id": driver.astype(np.int64),
            "unit_id": unit_id.astype(np.int64),
            "variant": pd.Categorical.from_codes(treated.astype(np.int8), list(VARIANTS)),
            "ride_requested": requested,
            "ride_completed": completed,
            "fare": fare,
            "wait_time": wait,
        }
    )
    return SimulationResult(
        scenario=scenario,
        riders=riders,
        drivers=drivers,
        assignments=assignments,
        sessions=sessions,
    )


__all__ = ["SESSION_COLUMNS", "SimulationResult", "simulate"]
