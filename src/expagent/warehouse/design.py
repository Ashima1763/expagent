"""The registered design of an experiment, read back from the warehouse.

Agents start from what was registered before launch (hypothesis, unit, planned split,
primary and guardrail metrics, planned length) rather than from anything the simulator
knows. :func:`fetch_design` also reports how many days of data exist, which is how an
agent tells a final read from an interim one.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from expagent.warehouse.sql_tool import ReadOnlySQLTool


class UnknownExperimentError(ValueError):
    """No experiment with that id is loaded."""


class RegisteredDesign(BaseModel):
    """An experiment's registered design plus how much data has arrived.

    Attributes:
        experiment_id: Experiment id.
        hypothesis: The hypothesis as registered.
        unit: Unit of randomization (``rider``, ``driver`` or ``city_day``).
        treatment_share: Planned share of units in treatment.
        primary_metric: Primary metric (a catalog name).
        guardrail_metrics: Guardrail metrics (catalog names).
        n_days: Planned length in days.
        n_cities: Number of cities in the test.
        days_observed: Days with session data (days ``0 .. days_observed - 1``).
    """

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    hypothesis: str
    unit: str
    treatment_share: float = Field(gt=0, lt=1)
    primary_metric: str
    guardrail_metrics: tuple[str, ...]
    n_days: int = Field(gt=0)
    n_cities: int = Field(gt=0)
    days_observed: int = Field(ge=0)

    @property
    def complete(self) -> bool:
        """True once data covers the planned length."""
        return self.days_observed >= self.n_days

    def summary(self) -> str:
        """One line for an agent's context."""
        guardrails = ", ".join(self.guardrail_metrics) or "none"
        return (
            f"{self.experiment_id}: {self.unit}-randomized, {self.treatment_share:.0%} "
            f"treatment, primary {self.primary_metric}, guardrails {guardrails}; "
            f"{self.days_observed} of {self.n_days} planned days observed"
        )


def fetch_design(tool: ReadOnlySQLTool, experiment_id: str) -> RegisteredDesign:
    """Read ``experiment_id``'s registered design and the days observed so far.

    Raises:
        UnknownExperimentError: if the experiment isn't loaded; the message lists the
            ones that are.
    """
    rows = tool.run(
        "SELECT experiment_id, hypothesis, unit, treatment_share, primary_metric, "
        "guardrail_metrics, n_days, n_cities FROM experiments WHERE experiment_id = ?",
        (experiment_id,),
    ).rows
    if not rows:
        known = [r[0] for r in tool.run("SELECT experiment_id FROM experiments").rows]
        raise UnknownExperimentError(
            f"no experiment {experiment_id!r}; loaded experiments: {known}"
        )
    exp_id, hypothesis, unit, share, primary, guardrails, n_days, n_cities = rows[0]
    observed = tool.run(
        "SELECT COALESCE(MAX(day) + 1, 0) FROM sessions WHERE experiment_id = ?",
        (experiment_id,),
    ).rows[0][0]
    return RegisteredDesign(
        experiment_id=exp_id,
        hypothesis=hypothesis,
        unit=unit,
        treatment_share=share,
        primary_metric=primary,
        guardrail_metrics=tuple(json.loads(guardrails)),
        n_days=n_days,
        n_cities=n_cities,
        days_observed=observed,
    )


__all__ = ["RegisteredDesign", "UnknownExperimentError", "fetch_design"]
