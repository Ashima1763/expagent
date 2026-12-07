"""Power planning for a catalog metric from warehouse data.

The Planner sizes a test the way D-016 prescribes: a ratio metric is planned as a mean,
with the per-unit standard deviation of its linearised value (the delta method) taken
from data that the test's outcome can't influence. That is the pre-period when one is
loaded. City-day (switchback) units don't exist before the test, so for them the plan
falls back to the experiment's control arm and says so (D-032).
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from expagent.stats import mde_means, ratio_estimate_from_moments, sample_size_means
from expagent.warehouse.catalog import MetricDefinition
from expagent.warehouse.queries import fetch_arm_moments, fetch_pooled_moments
from expagent.warehouse.sql_tool import ReadOnlySQLTool


class VarianceSource(StrEnum):
    """Where the planning standard deviation came from."""

    PRE_PERIOD = "pre_period"
    CONTROL_ARM = "control_arm"


class PowerPlan(BaseModel):
    """Units needed to detect a relative lift in a metric, and units available.

    Attributes:
        metric: Catalog metric name.
        baseline: Baseline value of the metric (a ratio).
        unit_sd: Per-unit SD of the linearised metric.
        variance_source: Where ``baseline`` and ``unit_sd`` were estimated.
        relative_mde: Smallest relative lift the test should detect.
        alpha: Two-sided significance level.
        power: Target power.
        required_control: Units needed in control.
        required_treatment: Units needed in treatment.
        available_control: Units assigned to control.
        available_treatment: Units assigned to treatment.
        achievable_mde: Relative lift detectable with ``power`` at the available sizes.
    """

    model_config = ConfigDict(frozen=True)

    metric: str
    baseline: float = Field(gt=0)
    unit_sd: float = Field(gt=0)
    variance_source: VarianceSource
    relative_mde: float = Field(gt=0, lt=1)
    alpha: float = Field(gt=0, lt=1)
    power: float = Field(gt=0, lt=1)
    required_control: int = Field(ge=2)
    required_treatment: int = Field(ge=2)
    available_control: int = Field(ge=0)
    available_treatment: int = Field(ge=0)
    achievable_mde: float | None = None

    @property
    def adequately_powered(self) -> bool:
        """True if both arms have at least the required number of units."""
        return (
            self.available_control >= self.required_control
            and self.available_treatment >= self.required_treatment
        )

    def summary(self) -> str:
        """One line for an agent's context or a memo."""
        verdict = "Adequately powered" if self.adequately_powered else "UNDERPOWERED"
        achievable = "n/a" if self.achievable_mde is None else f"{self.achievable_mde:.2%}"
        return (
            f"{verdict}: {self.metric} needs {self.required_control:,} + "
            f"{self.required_treatment:,} units for a {self.relative_mde:.1%} lift "
            f"(alpha {self.alpha:g}, power {self.power:.0%}); {self.available_control:,} + "
            f"{self.available_treatment:,} assigned, which detect {achievable} "
            f"(baseline {self.baseline:.4g}, SD from {self.variance_source})"
        )


def _assigned(tool: ReadOnlySQLTool, experiment_id: str) -> dict[str, int]:
    rows = tool.run(
        "SELECT variant, COUNT(*) FROM assignments WHERE experiment_id = ? GROUP BY variant",
        (experiment_id,),
    ).rows
    return {str(v): int(n) for v, n in rows}


def plan_power(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    *,
    relative_mde: float = 0.02,
    alpha: float = 0.05,
    power: float = 0.8,
    treatment_share: float = 0.5,
) -> PowerPlan:
    """Size a two-sided test of ``metric`` for a ``relative_mde`` lift.

    Raises:
        ValueError: if the baseline is not positive or ``relative_mde`` is outside (0, 1).
    """
    if not 0 < relative_mde < 1:
        raise ValueError(f"relative_mde must be in (0, 1), got {relative_mde}")
    moments = fetch_pooled_moments(tool, metric, experiment_id)
    source = VarianceSource.PRE_PERIOD
    if moments is None:
        moments = fetch_arm_moments(tool, metric, experiment_id)["control"]
        source = VarianceSource.CONTROL_ARM
    estimate = ratio_estimate_from_moments(moments)
    if estimate.ratio <= 0:
        raise ValueError(f"{metric.name}: the baseline is not positive, can't plan a lift")
    sd = estimate.unit_standard_deviation
    needed = sample_size_means(
        sd,
        relative_mde=relative_mde,
        baseline_mean=estimate.ratio,
        alpha=alpha,
        power=power,
        treatment_share=treatment_share,
    )
    assigned = _assigned(tool, experiment_id)
    n_c, n_t = assigned.get("control", 0), assigned.get("treatment", 0)
    achievable = None
    if n_c >= 2 and n_t >= 2:
        achievable = mde_means(
            sd, n_c, n_t, baseline_mean=estimate.ratio, alpha=alpha, power=power
        ).relative_mde
    return PowerPlan(
        metric=metric.name,
        baseline=estimate.ratio,
        unit_sd=sd,
        variance_source=source,
        relative_mde=relative_mde,
        alpha=alpha,
        power=power,
        required_control=needed.n_control,
        required_treatment=needed.n_treatment,
        available_control=n_c,
        available_treatment=n_t,
        achievable_mde=achievable,
    )


__all__ = ["PowerPlan", "VarianceSource", "plan_power"]
