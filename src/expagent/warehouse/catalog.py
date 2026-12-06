"""The metric catalog: one typed definition per business metric, loaded from YAML.

A metric is a ratio of two session sums over a randomization unit (D-024):
``SUM(numerator) / SUM(denominator)``, where the denominator is either a session column
or the number of sessions. That one shape covers every metric in the catalog (per-session
rates, per-ride averages, revenue per session) and maps directly onto the delta-method
ratio test in :mod:`expagent.stats.ratio`.

The catalog also records who owns each metric, which way is good, and whether it is a
default guardrail with a maximum tolerated relative degradation. The Planner reads it to
pick metrics, and the Data agent turns definitions into SQL with
:mod:`expagent.warehouse.queries`.
"""

from __future__ import annotations

import difflib
from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from expagent.warehouse.schema import METRIC_COLUMNS

#: Denominator value meaning "count sessions".
SESSIONS = "sessions"

_DEFAULT_CATALOG = "metrics.yaml"


class MetricDefinition(BaseModel):
    """Definition of one metric in the catalog.

    Attributes:
        name: Identifier used everywhere else (scenarios, plans, SQL aliases).
        label: Human-readable name for memos.
        description: What the metric measures and why it matters.
        numerator: Session column summed into the numerator (NULL counts as 0).
        denominator: Session column summed into the denominator, or ``"sessions"``.
        unit: Unit of the metric's value, for display (e.g. ``"INR / ride"``).
        higher_is_better: Direction of improvement.
        guardrail: True if every experiment should check this metric for harm.
        max_relative_degradation: For guardrails, the largest relative change in the bad
            direction that is still acceptable (0.02 means 2%).
        owner: Team that owns the definition.
        tags: Free-form labels for search.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    numerator: str
    denominator: str = SESSIONS
    unit: str = ""
    higher_is_better: bool = True
    guardrail: bool = False
    max_relative_degradation: float | None = Field(default=None, gt=0, lt=1)
    owner: str = Field(min_length=1)
    tags: tuple[str, ...] = ()

    @field_validator("numerator")
    @classmethod
    def _numerator_is_a_column(cls, value: str) -> str:
        if value not in METRIC_COLUMNS:
            raise ValueError(f"numerator must be one of {sorted(METRIC_COLUMNS)}, got {value!r}")
        return value

    @field_validator("denominator")
    @classmethod
    def _denominator_is_a_column(cls, value: str) -> str:
        allowed = METRIC_COLUMNS | {SESSIONS}
        if value not in allowed:
            raise ValueError(f"denominator must be one of {sorted(allowed)}, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> MetricDefinition:
        if self.numerator == self.denominator:
            raise ValueError(f"metric {self.name!r}: numerator and denominator are the same")
        if self.guardrail and self.max_relative_degradation is None:
            raise ValueError(f"guardrail metric {self.name!r} needs a max_relative_degradation")
        if not self.guardrail and self.max_relative_degradation is not None:
            raise ValueError(
                f"metric {self.name!r} sets max_relative_degradation but isn't a guardrail"
            )
        return self

    @property
    def counts_sessions(self) -> bool:
        """True if the denominator is the number of sessions."""
        return self.denominator == SESSIONS

    def is_degraded(self, relative_change: float) -> bool:
        """Whether a relative change breaches this guardrail's tolerance.

        Args:
            relative_change: Treatment vs control, ``t / c - 1``.

        Raises:
            ValueError: if the metric isn't a guardrail.
        """
        if self.max_relative_degradation is None:
            raise ValueError(f"metric {self.name!r} is not a guardrail")
        harm = -relative_change if self.higher_is_better else relative_change
        return harm > self.max_relative_degradation

    def describe(self) -> str:
        """One line for an agent's prompt."""
        denominator = "session" if self.counts_sessions else self.denominator
        direction = "higher is better" if self.higher_is_better else "lower is better"
        text = f"{self.name}: {self.label} = SUM({self.numerator}) per {denominator}; {direction}"
        if self.guardrail:
            text += f"; guardrail (max {self.max_relative_degradation:.0%} degradation)"
        return f"{text}. Owner: {self.owner}."


class MetricCatalog(BaseModel):
    """A versioned set of metric definitions with unique names."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(1, ge=1)
    metrics: tuple[MetricDefinition, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self) -> MetricCatalog:
        names = [m.name for m in self.metrics]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate metric names: {duplicates}")
        return self

    @property
    def names(self) -> list[str]:
        """Metric names in catalog order."""
        return [m.name for m in self.metrics]

    @property
    def guardrails(self) -> list[MetricDefinition]:
        """The default guardrail metrics."""
        return [m for m in self.metrics if m.guardrail]

    def get(self, name: str) -> MetricDefinition:
        """The metric called ``name``.

        Raises:
            KeyError: with the closest names, if there is no such metric.
        """
        for metric in self.metrics:
            if metric.name == name:
                return metric
        close = difflib.get_close_matches(name, self.names, n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise KeyError(f"no metric {name!r} in the catalog{hint}")

    def __contains__(self, name: object) -> bool:
        return any(m.name == name for m in self.metrics)

    def __len__(self) -> int:
        return len(self.metrics)

    def by_owner(self, owner: str) -> list[MetricDefinition]:
        """Metrics owned by ``owner``."""
        return [m for m in self.metrics if m.owner == owner]

    def describe(self) -> str:
        """The whole catalog, one line per metric, for an agent's prompt."""
        return "\n".join(m.describe() for m in self.metrics)


def load_catalog(path: str | Path) -> MetricCatalog:
    """Load and validate a metric catalog from a YAML file."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return MetricCatalog.model_validate(data)


def default_catalog() -> MetricCatalog:
    """The catalog shipped with the package (``expagent/warehouse/metrics.yaml``)."""
    text = resources.files("expagent.warehouse").joinpath(_DEFAULT_CATALOG).read_text("utf-8")
    data = yaml.safe_load(text)
    return MetricCatalog.model_validate(data)


__all__ = [
    "SESSIONS",
    "MetricCatalog",
    "MetricDefinition",
    "default_catalog",
    "load_catalog",
]
