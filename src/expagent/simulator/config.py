"""Typed configuration for the marketplace simulator and experiment scenarios.

An :class:`ExperimentScenario` fully describes one synthetic A/B test: the marketplace
it runs in, how units are randomized, the *true* treatment effects, and any injected
pathologies (SRM, novelty, spillover, seasonality). Because the effects are set here,
every scenario has an exact ground truth to evaluate the agents against.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Unit(StrEnum):
    """Unit of randomization."""

    RIDER = "rider"
    DRIVER = "driver"
    CITY_DAY = "city_day"  # switchback-style cluster randomization


class Metric(StrEnum):
    """Outcome metrics the simulator produces per session."""

    RIDE_REQUESTED = "ride_requested"  # binary: session -> request
    RIDE_COMPLETED = "ride_completed"  # binary: session -> completed ride
    FARE = "fare"  # continuous, INR, completed rides only
    WAIT_TIME = "wait_time"  # continuous, minutes, completed rides only


class Decision(StrEnum):
    """Ground-truth decision a careful analyst should reach."""

    SHIP = "ship"
    DONT_SHIP = "dont_ship"
    ITERATE = "iterate"


class MarketplaceConfig(_Frozen):
    """Baseline behaviour of the marketplace before any treatment."""

    n_riders: int = Field(20_000, gt=0)
    n_drivers: int = Field(2_000, gt=0)
    n_cities: int = Field(3, ge=1)
    n_days: int = Field(14, ge=1, le=120)
    sessions_per_rider_per_day: float = Field(0.6, gt=0, le=10)
    base_request_rate: float = Field(0.35, gt=0, lt=1, description="P(request | session)")
    base_completion_rate: float = Field(
        0.80, gt=0, lt=1, description="P(completed | requested)"
    )
    fare_mean: float = Field(120.0, gt=0, description="Mean fare in INR")
    fare_sigma: float = Field(0.45, gt=0, le=2, description="Lognormal sigma of fares")
    wait_time_mean_min: float = Field(6.0, gt=0, description="Mean wait time in minutes")
    rider_heterogeneity: float = Field(
        0.5,
        ge=0,
        lt=1,
        description="Half-width h of each rider's request-propensity multiplier on [1-h, 1+h]",
    )
    city_day_noise: float = Field(
        0.1,
        ge=0,
        lt=1,
        description="Half-width of the uniform demand shock shared by a city on one day",
    )


class TreatmentEffect(_Frozen):
    """True relative lift of the treatment on one metric (0.05 means +5%)."""

    metric: Metric
    relative_lift: float = Field(ge=-0.9, le=2.0)


class SRMConfig(_Frozen):
    """Sample ratio mismatch: a buggy assignment sends a different share to treatment.

    The correct assignment is drawn first, then units are moved one way between arms until
    the expected treatment share is ``actual_treatment_share``. The moved units are picked
    at random, so the lift estimate stays unbiased; what breaks is the guarantee that the
    arms are comparable, which is why an SRM result can't be trusted.
    """

    enabled: bool = False
    actual_treatment_share: float = Field(0.5, gt=0, lt=1)


class NoveltyConfig(_Frozen):
    """Novelty effect: the lift starts inflated and decays to its true value.

    On day ``d`` every configured lift is multiplied by
    ``1 + (initial_multiplier - 1) * 2 ** (-d / half_life_days)``.
    """

    enabled: bool = False
    initial_multiplier: float = Field(3.0, ge=1.0, description="Lift multiplier on day 0")
    half_life_days: float = Field(2.0, gt=0)


class SpilloverConfig(_Frozen):
    """Interference through shared driver supply.

    ``control_contamination`` is the fraction of the treatment effect that appears with the
    opposite sign in control when the control session's whole city-day is treated; it
    scales with the treated share ``τ`` of that city-day (factor ``1 - c * τ * lift``).
    For example, treated riders take drivers away from control riders. Cluster
    (city-day) randomization removes it, because control city-days have ``τ = 0``.
    """

    enabled: bool = False
    control_contamination: float = Field(0.3, ge=0, le=1)


class SeasonalityConfig(_Frozen):
    """Weekly demand cycle applied to the session rate.

    Sessions on weekday ``w`` are scaled by ``1 + weekly_amplitude * cos(2π (w - peak) / 7)``,
    which averages 1 over a full week. Day 0 of every simulation is a Monday.
    """

    enabled: bool = False
    weekly_amplitude: float = Field(0.25, ge=0, lt=1)
    peak_weekday: int = Field(4, ge=0, le=6, description="0=Mon ... 6=Sun")


class Pathologies(_Frozen):
    srm: SRMConfig = SRMConfig()
    novelty: NoveltyConfig = NoveltyConfig()
    spillover: SpilloverConfig = SpilloverConfig()
    seasonality: SeasonalityConfig = SeasonalityConfig()

    @property
    def active(self) -> list[str]:
        """Names of the pathologies that are switched on."""
        return [name for name in type(self).model_fields if getattr(self, name).enabled]


class ExperimentScenario(_Frozen):
    """One synthetic experiment with a known ground truth."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    hypothesis: str = Field(min_length=1)
    description: str = ""
    unit: Unit = Unit.RIDER
    treatment_share: float = Field(0.5, gt=0, lt=1)
    primary_metric: Metric
    guardrail_metrics: tuple[Metric, ...] = ()
    effects: tuple[TreatmentEffect, ...] = ()
    pathologies: Pathologies = Pathologies()
    marketplace: MarketplaceConfig = MarketplaceConfig()
    seed: int = 0
    expected_decision: Decision | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> ExperimentScenario:
        metrics = [e.metric for e in self.effects]
        if len(metrics) != len(set(metrics)):
            raise ValueError("each metric may have at most one TreatmentEffect")
        if self.primary_metric in self.guardrail_metrics:
            raise ValueError("primary_metric cannot also be a guardrail metric")
        if len(set(self.guardrail_metrics)) != len(self.guardrail_metrics):
            raise ValueError("guardrail_metrics contains duplicates")
        srm = self.pathologies.srm
        if srm.enabled and abs(srm.actual_treatment_share - self.treatment_share) < 1e-9:
            raise ValueError(
                "SRM is enabled but actual_treatment_share equals the planned treatment_share"
            )
        return self

    def true_lift(self, metric: Metric) -> float:
        """Ground-truth relative lift for ``metric``.

        Configured effects are returned as-is. Metrics without a configured effect have a
        true lift of 0.0, with one exception that follows the funnel: ``ride_completed`` is
        a per-session rate (request x completion), so when it has no effect of its own it
        inherits the ``ride_requested`` lift. A treatment that brings 4% more requests and
        leaves the completion rate unchanged also brings 4% more completed rides.
        """
        configured = {e.metric: e.relative_lift for e in self.effects}
        if metric in configured:
            return configured[metric]
        if metric is Metric.RIDE_COMPLETED:
            return configured.get(Metric.RIDE_REQUESTED, 0.0)
        return 0.0

    def ground_truth(self) -> dict[Metric, float]:
        """True relative lift for every metric the simulator produces."""
        return {metric: self.true_lift(metric) for metric in Metric}


def load_scenario(path: str | Path) -> ExperimentScenario:
    """Load and validate a scenario from a YAML file."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return ExperimentScenario.model_validate(data)
