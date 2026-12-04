"""Simulator: sessions and outcomes for one experiment scenario.

The clean generative model, per rider ``i``, city ``c`` and day ``d``:

* sessions:      ``N_id ~ Poisson(sessions_per_rider_per_day * activity_i * season_d)``
* request:       ``P(request) = base_request_rate * propensity_i * shock_cd * F_req``
* completion:    ``P(complete | request) = base_completion_rate * F_completed / F_req``
* fare:          lognormal with mean ``fare_mean * F_fare``
* wait time:     gamma with mean ``wait_time_mean_min * speed_driver * F_wait``

``F_m`` is the treatment factor of metric ``m``: ``1 + L_m`` for treated sessions and 1
for control sessions, where ``L_m = scenario.true_lift(m)``. Every heterogeneity
multiplier has mean 1 and is independent of assignment, and every lift is multiplicative,
so without pathologies the population-level relative lift of each metric equals
``scenario.true_lift(m)`` exactly.

Each session is matched to a random driver from the rider's city when it starts. Under
driver randomization, that driver's arm decides the session's arm.

Pathologies (see :mod:`expagent.simulator.pathologies`) plug into this model:

* **seasonality** sets ``season_d``, a weekly cycle with mean 1 (both arms alike);
* **SRM** moves units between arms after the correct assignment is drawn;
* **novelty** replaces ``L_m`` on day ``d`` with ``L_m * nov_d``, where ``nov_d`` decays
  from ``initial_multiplier`` towards 1;
* **spillover** sets the control factor to ``1 - c * τ_cd * L_m * nov_d``, where ``τ_cd``
  is the treated share of sessions in the control session's city-day.

The configured lifts remain the ground truth: the long-run effect of shipping the
treatment to everyone.

:func:`simulate_pre_period` runs the same model for the same riders and drivers over the
days *before* the experiment, with nothing treated. That is the covariate CUPED needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from expagent.simulator.assignment import (
    VARIANTS,
    bernoulli_assignment,
    complete_assignment,
)
from expagent.simulator.config import ExperimentScenario, MarketplaceConfig, Metric, Unit
from expagent.simulator.pathologies import (
    misassign,
    novelty_multiplier,
    seasonality_multiplier,
    spillover_factor,
    treated_share_by_cell,
)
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


def _lift_scales(scenario: ExperimentScenario) -> list[float]:
    """Extreme values of the novelty factor that multiplies every lift."""
    novelty = scenario.pathologies.novelty
    return [1.0, novelty.initial_multiplier] if novelty.enabled else [1.0]


def _reachable_factors(lift: float, scenario: ExperimentScenario) -> list[float]:
    """Every extreme treatment factor a session can get for a metric with this lift.

    Factors are monotone in the novelty factor and in the spillover exposure, so checking
    the endpoints (novelty 1 or ``initial_multiplier``; exposure 0 or 1) covers all days
    and all city-days.
    """
    scales = _lift_scales(scenario)
    factors = [1.0] + [1.0 + lift * k for k in scales]
    spill = scenario.pathologies.spillover
    if spill.enabled:
        factors += [1.0 - spill.control_contamination * lift * k for k in scales]
    return factors


def _reachable_completion_factors(scenario: ExperimentScenario) -> list[float]:
    """Extreme factors on P(complete | request), i.e. ``F_completed / F_requested``."""
    req = scenario.true_lift(Metric.RIDE_REQUESTED)
    comp = scenario.true_lift(Metric.RIDE_COMPLETED)
    scales = _lift_scales(scenario)
    factors = [1.0] + [(1.0 + comp * k) / (1.0 + req * k) for k in scales]
    spill = scenario.pathologies.spillover
    if spill.enabled:
        for k in scales:
            x = spill.control_contamination * k
            factors.append((1.0 - comp * x) / (1.0 - req * x))
    return factors


def _check_feasible(scenario: ExperimentScenario) -> None:
    """Raise if any session could get a non-positive factor or a probability above 1."""
    m = scenario.marketplace
    for metric in Metric:
        lowest = min(_reachable_factors(scenario.true_lift(metric), scenario))
        if lowest <= 0.0:
            raise ValueError(
                f"infeasible scenario '{scenario.name}': {metric.value} would be scaled by "
                f"a non-positive factor ({lowest:.3f}) once novelty and spillover are applied"
            )
    request_factor = max(_reachable_factors(scenario.true_lift(Metric.RIDE_REQUESTED), scenario))
    max_request = (
        m.base_request_rate
        * (1.0 + m.rider_heterogeneity)
        * (1.0 + m.city_day_noise)
        * request_factor
    )
    if max_request > 1.0:
        raise ValueError(
            f"infeasible scenario '{scenario.name}': the most active rider's request "
            f"probability would be {max_request:.3f} > 1. Lower base_request_rate, "
            "rider_heterogeneity, city_day_noise, the ride_requested lift or the novelty "
            "multiplier."
        )
    max_completion = m.base_completion_rate * max(_reachable_completion_factors(scenario))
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


@dataclass(frozen=True)
class _Outcomes:
    """Per-session outcomes drawn by :func:`_draw_outcomes`."""

    requested: np.ndarray
    completed: np.ndarray
    fare: np.ndarray
    wait_time: np.ndarray


def _streams(seed: int, n: int) -> list[np.random.Generator]:
    """The first ``n`` independent random streams of a scenario seed.

    ``SeedSequence.spawn(k)``'s first children equal ``spawn(j)``'s for ``j < k``, so a
    stream added later never changes the streams before it.
    """
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def _draw_population(
    m: MarketplaceConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Riders and drivers, drawn from the population stream in a fixed order."""
    weights = city_weights(m, rng)
    riders = generate_riders(m, weights, rng)
    drivers = generate_drivers(m, weights, rng)
    return riders, drivers


def _draw_sessions(
    m: MarketplaceConfig,
    season: np.ndarray,
    riders: pd.DataFrame,
    drivers: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sessions over ``len(season)`` days, ordered by day and then rider.

    Returns ``(day_index, rider, city, driver)`` with ``day_index`` counted from 0.
    """
    n_days = season.size
    activity = riders["activity"].to_numpy()
    rate = m.sessions_per_rider_per_day * season[:, None] * activity[None, :]
    flat = rng.poisson(rate).ravel()
    day = np.repeat(np.repeat(np.arange(n_days), m.n_riders), flat)
    rider = np.repeat(np.tile(np.arange(m.n_riders), n_days), flat)
    city = riders["city"].to_numpy()[rider]
    driver = _match_drivers(city, drivers["city"].to_numpy(), rng)
    return day, rider, city, driver


def _draw_outcomes(
    m: MarketplaceConfig,
    riders: pd.DataFrame,
    drivers: pd.DataFrame,
    rider: np.ndarray,
    driver: np.ndarray,
    shock: np.ndarray,
    factors: dict[Metric, np.ndarray],
    rng: np.random.Generator,
) -> _Outcomes:
    """Draw every session's outcomes given its treatment factors (see the module docstring).

    Args:
        shock: The city-day demand shock of each session.
        factors: Treatment factor ``F_m`` of each session for every metric (all ones when
            nothing is treated).
    """
    n = rider.size
    f_request = factors[Metric.RIDE_REQUESTED]
    p_request = (
        m.base_request_rate * riders["request_propensity"].to_numpy()[rider] * shock * f_request
    )
    requested = rng.random(n) < p_request
    p_complete = m.base_completion_rate * factors[Metric.RIDE_COMPLETED] / f_request
    completed = requested & (rng.random(n) < p_complete)

    fare = np.full(n, np.nan)
    wait = np.full(n, np.nan)
    done = completed.nonzero()[0]
    fare_mean = m.fare_mean * factors[Metric.FARE][done]
    fare[done] = rng.lognormal(np.log(fare_mean) - m.fare_sigma**2 / 2, m.fare_sigma)
    wait_mean = (
        m.wait_time_mean_min
        * drivers["speed_factor"].to_numpy()[driver[done]]
        * factors[Metric.WAIT_TIME][done]
    )
    wait[done] = rng.gamma(WAIT_GAMMA_SHAPE, wait_mean / WAIT_GAMMA_SHAPE)
    return _Outcomes(requested=requested, completed=completed, fare=fare, wait_time=wait)


def simulate(scenario: ExperimentScenario) -> SimulationResult:
    """Simulate one experiment, including any enabled pathologies, as tidy DataFrames.

    The run is fully determined by ``scenario.seed``. Population, assignment, sessions,
    outcomes and the SRM bug draw from independent random streams, so changing how
    outcomes are generated never changes who was assigned to which arm, and a scenario
    with a pathology stays paired with its clean twin (same seed).

    Raises:
        ValueError: If the lifts, together with novelty and spillover, could push a
            probability above 1 or scale a metric by a non-positive factor.
    """
    _check_feasible(scenario)

    m = scenario.marketplace
    patho = scenario.pathologies
    pop_rng, assign_rng, session_rng, outcome_rng, srm_rng = _streams(scenario.seed, 5)

    # Populations, then the city-day demand shocks of the experiment period.
    riders, drivers = _draw_population(m, pop_rng)
    shock = pop_rng.uniform(
        1.0 - m.city_day_noise, 1.0 + m.city_day_noise, size=(m.n_cities, m.n_days)
    )

    # Sessions, ordered by day and then rider. Day 0 is a Monday.
    season = seasonality_multiplier(np.arange(m.n_days) % 7, patho.seasonality)
    day, rider, city, driver = _draw_sessions(m, season, riders, drivers, session_rng)

    # Assignment, then the (optional) SRM bug on top of it.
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
    unit_treated = misassign(
        unit_treated,
        scenario.treatment_share,
        patho.srm,
        srm_rng,
        exact=scenario.unit is Unit.CITY_DAY,
    )
    assignments["variant"] = pd.Categorical.from_codes(
        unit_treated.astype(np.int8), categories=list(VARIANTS)
    )
    treated = unit_treated[unit_id]

    # Treatment factors F_m per session, with novelty and spillover applied.
    novelty = novelty_multiplier(day, patho.novelty)
    exposure = (
        treated_share_by_cell(city * m.n_days + day, treated, m.n_cities * m.n_days)
        if patho.spillover.enabled
        else np.zeros(day.size)
    )

    def factor(metric: Metric) -> np.ndarray:
        lift = scenario.true_lift(metric) * novelty
        return np.where(
            treated, 1.0 + lift, spillover_factor(lift, exposure, treated, patho.spillover)
        )

    factors = {metric: factor(metric) for metric in Metric}
    out = _draw_outcomes(m, riders, drivers, rider, driver, shock[city, day], factors, outcome_rng)

    sessions = pd.DataFrame(
        {
            "session_id": np.arange(day.size, dtype=np.int64),
            "day": day.astype(np.int64),
            "weekday": (day % 7).astype(np.int64),  # day 0 is a Monday
            "city": city,
            "rider_id": rider.astype(np.int64),
            "driver_id": driver.astype(np.int64),
            "unit_id": unit_id.astype(np.int64),
            "variant": pd.Categorical.from_codes(treated.astype(np.int8), list(VARIANTS)),
            "ride_requested": out.requested,
            "ride_completed": out.completed,
            "fare": out.fare,
            "wait_time": out.wait_time,
        }
    )
    return SimulationResult(
        scenario=scenario,
        riders=riders,
        drivers=drivers,
        assignments=assignments,
        sessions=sessions,
    )


def simulate_pre_period(scenario: ExperimentScenario, n_days: int | None = None) -> pd.DataFrame:
    """Simulate the ``n_days`` before the experiment for the same riders and drivers.

    This is the pre-period data that CUPED uses as a covariate. Nobody is treated, so
    every treatment factor is 1 and SRM, novelty and spillover don't apply; the weekly
    seasonality cycle continues backwards. The population is identical to
    :func:`simulate`'s for the same scenario, while sessions, city-day shocks and
    outcomes come from a sixth random stream, so adding a pre-period never changes the
    experiment itself.

    Args:
        scenario: The experiment scenario (its seed and marketplace).
        n_days: Length of the pre-period, by default the experiment's ``n_days``.

    Returns:
        Session rows with the experiment's columns except ``variant``. ``day`` runs from
        ``-n_days`` to ``-1`` (so ``weekday = day % 7`` still has day 0 as a Monday), and
        ``unit_id`` is the rider or driver id, matching the experiment's units.

    Raises:
        ValueError: if ``n_days < 1``, or for city-day designs, whose units (city-days)
            don't exist before the experiment starts.
    """
    m = scenario.marketplace
    n_days = m.n_days if n_days is None else n_days
    if n_days < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    if scenario.unit is Unit.CITY_DAY:
        raise ValueError(
            "city-day units don't exist before the experiment, so there is no per-unit "
            "pre-period; use a rider- or driver-randomized scenario"
        )

    # Stream 0 rebuilds the experiment's population; stream 5 is the pre-period's own.
    seeds = np.random.SeedSequence(scenario.seed).spawn(6)
    pop_rng = np.random.default_rng(seeds[0])
    shock_rng, session_rng, outcome_rng = (np.random.default_rng(s) for s in seeds[5].spawn(3))
    riders, drivers = _draw_population(m, pop_rng)
    shock = shock_rng.uniform(
        1.0 - m.city_day_noise, 1.0 + m.city_day_noise, size=(m.n_cities, n_days)
    )
    calendar_day = np.arange(n_days) - n_days
    season = seasonality_multiplier(calendar_day % 7, scenario.pathologies.seasonality)
    day_index, rider, city, driver = _draw_sessions(m, season, riders, drivers, session_rng)

    ones = np.ones(day_index.size)
    out = _draw_outcomes(
        m,
        riders,
        drivers,
        rider,
        driver,
        shock[city, day_index],
        dict.fromkeys(Metric, ones),
        outcome_rng,
    )
    day = calendar_day[day_index]
    unit_id = rider if scenario.unit is Unit.RIDER else driver
    return pd.DataFrame(
        {
            "session_id": np.arange(day.size, dtype=np.int64),
            "day": day.astype(np.int64),
            "weekday": (day % 7).astype(np.int64),
            "city": city,
            "rider_id": rider.astype(np.int64),
            "driver_id": driver.astype(np.int64),
            "unit_id": unit_id.astype(np.int64),
            "ride_requested": out.requested,
            "ride_completed": out.completed,
            "fare": out.fare,
            "wait_time": out.wait_time,
        }
    )


__all__ = ["SESSION_COLUMNS", "SimulationResult", "simulate", "simulate_pre_period"]
