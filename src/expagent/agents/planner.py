"""The Planner agent: from a question to a design spec.

Given a :class:`~expagent.agents.handoff.Question`, the Planner finds the experiment,
reads its registered design (unit, split, primary and guardrail metrics, planned
length), decides the smallest lift worth detecting, and sizes the test with a power
plan. The result is a :class:`DesignSpec`, the contract the Data agent, Analyst and
Critic all work from.

As with the Analyst, the model makes the choices (which experiment, which MDE) and the
numbers come from tools. Two judgements are made in code rather than by the model,
because they are rules the whole team should apply the same way: whether the design is
an interim read, and whether it is exposed to interference through shared supply
(D-033).
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.analyst import AnalysisRequest
from expagent.agents.handoff import AgentName, Question
from expagent.agents.llm import LLMClient
from expagent.agents.loop import run_tool_loop
from expagent.agents.messages import Message, Usage
from expagent.agents.structured import StructuredOutputError, parse_model, schema_instructions
from expagent.agents.toolkit import warehouse_toolkit
from expagent.agents.tools import ToolOutcome, last_value
from expagent.agents.trace import Trace
from expagent.warehouse import (
    MetricCatalog,
    PowerPlan,
    ReadOnlySQLTool,
    RegisteredDesign,
    default_catalog,
    fetch_design,
    plan_power,
)

DEFAULT_MDE = 0.03
"""Relative lift the Planner sizes for when the question names none."""

SHARED_SUPPLY_TAG = "shared-supply"
"""Catalog tag of metrics that depend on the driver pool both arms share."""

PLANNER_TOOLS = ("describe_experiment", "list_metrics", "run_sql", "power_plan")


class PlannerError(RuntimeError):
    """The Planner couldn't produce a usable design spec."""


class PlannerVerdict(BaseModel):
    """The model's choices: which experiment and what lift to size for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(min_length=1, description="The experiment the question is about.")
    relative_mde: float = Field(
        default=DEFAULT_MDE, gt=0, lt=1, description="Smallest relative lift worth detecting."
    )
    notes: str = Field(default="", description="Anything the analysts should know.")


class DesignSpec(BaseModel):
    """The plan every later agent works from.

    Attributes:
        question: The question asked.
        design: The registered design and the days observed.
        relative_mde: Smallest relative lift worth detecting.
        alpha: Significance level.
        power_plan: Sizing of the primary metric.
        interference_risk: Why the design is exposed to interference, or ``None``.
        notes: The Planner's notes.
        filled_in: Steps the agent ran itself because the model didn't.
        usage: Tokens used.
    """

    model_config = ConfigDict(frozen=True)

    question: Question
    design: RegisteredDesign
    relative_mde: float = Field(gt=0, lt=1)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    power_plan: PowerPlan
    interference_risk: str | None = None
    notes: str = ""
    filled_in: tuple[str, ...] = ()
    usage: Usage = Field(default_factory=Usage)

    @property
    def experiment_id(self) -> str:
        """The experiment's id."""
        return self.design.experiment_id

    @property
    def interim(self) -> bool:
        """True if the data doesn't cover the planned length yet."""
        return not self.design.complete

    @property
    def through_day(self) -> int | None:
        """Last observed day for an interim read, else ``None``."""
        return None if self.design.complete else max(self.design.days_observed - 1, 0)

    def analysis_request(self, catalog: MetricCatalog | None = None) -> AnalysisRequest:
        """The Analyst's request for this design."""
        return AnalysisRequest.from_design(
            self.design, catalog, question=self.question.text, alpha=self.alpha
        )

    def summary(self) -> str:
        """A few lines for another agent's context or a memo."""
        lines = [self.design.summary(), self.power_plan.summary()]
        if self.interference_risk:
            lines.append(f"Interference risk: {self.interference_risk}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)


def interference_risk(design: RegisteredDesign, catalog: MetricCatalog) -> str | None:
    """Why a design is exposed to rider-driver interference, or ``None`` (D-033).

    A rider- or driver-randomized test whose primary metric depends on the shared driver
    pool can change control outcomes through that pool, so its estimate is not the
    effect of shipping to everyone. City-day (switchback) designs avoid this.
    """
    if design.unit == "city_day":
        return None
    metric = catalog.get(design.primary_metric)
    if SHARED_SUPPLY_TAG not in metric.tags:
        return None
    return (
        f"{design.unit}-randomized test with a shared-supply primary metric "
        f"({metric.name}): treated and control {design.unit}s draw on the same drivers, so "
        "a treatment that moves it also moves control. A city-day switchback measures the "
        "global effect."
    )


SYSTEM_PROMPT = """\
You are the Planner in an experimentation team for a ride-hailing marketplace. Given a
question, find the experiment it is about, read its registered design, choose the
smallest relative lift worth detecting (3% unless the question says otherwise), and
check whether the test has enough units for it with power_plan on the primary metric.
Use only tool output for facts and numbers.
"""


def _prompt(question: Question) -> str:
    body = json.dumps(question.model_dump(mode="json"), indent=2)
    return (
        f"Plan the analysis for this question.\n\nQuestion:\n```json\n{body}\n```\n\n"
        "When you are done, reply with the JSON only.\n\n"
        f"{schema_instructions(PlannerVerdict)}"
    )


class PlannerAgent:
    """Runs the Planner with an LLM and the warehouse tools."""

    name = AgentName.PLANNER

    def __init__(
        self,
        llm: LLMClient,
        sql: ReadOnlySQLTool,
        catalog: MetricCatalog | None = None,
        *,
        alpha: float = 0.05,
        max_steps: int = 8,
        max_format_retries: int = 2,
        trace: Trace | None = None,
    ) -> None:
        self.llm = llm
        self.sql = sql
        self.catalog = catalog if catalog is not None else default_catalog()
        self.alpha = alpha
        self.max_steps = max_steps
        self.max_format_retries = max_format_retries
        self.trace = trace
        self.registry = warehouse_toolkit(sql, self.catalog).subset(PLANNER_TOOLS)

    def run(self, question: Question) -> DesignSpec:
        """Plan the analysis of ``question``.

        Raises:
            PlannerError: if no usable verdict arrives, or it names an unknown experiment.
        """
        messages = [Message.user(_prompt(question))]
        outcomes: list[ToolOutcome] = []
        usage = Usage()
        verdict: PlannerVerdict | None = None
        error = ""
        for _ in range(self.max_format_retries + 1):
            loop = run_tool_loop(
                self.llm,
                messages,
                registry=self.registry,
                system=SYSTEM_PROMPT,
                max_steps=self.max_steps,
                trace=self.trace,
                agent=str(self.name),
            )
            outcomes += loop.outcomes
            usage += loop.usage
            try:
                verdict = parse_model(loop.final_text, PlannerVerdict)
                break
            except StructuredOutputError as exc:
                error = str(exc)
                messages = [
                    *loop.messages,
                    Message.user(f"Your answer couldn't be used: {exc}. Reply with JSON only."),
                ]
        if verdict is None:
            raise PlannerError(f"no usable plan: {error}")
        if question.experiment_id is not None and verdict.experiment_id != question.experiment_id:
            raise PlannerError(
                f"the question is about {question.experiment_id!r} but the plan names "
                f"{verdict.experiment_id!r}"
            )
        return self._assemble(question, verdict, outcomes, usage)

    def _assemble(
        self,
        question: Question,
        verdict: PlannerVerdict,
        outcomes: list[ToolOutcome],
        usage: Usage,
    ) -> DesignSpec:
        filled: list[str] = []
        try:
            design = fetch_design(self.sql, verdict.experiment_id)  # always the current state
        except ValueError as exc:
            raise PlannerError(str(exc)) from exc
        plan = last_value(
            outcomes,
            "power_plan",
            PowerPlan,
            experiment_id=design.experiment_id,
            metric=design.primary_metric,
        )
        if (
            plan is None
            or abs(plan.relative_mde - verdict.relative_mde) > 1e-12
            or abs(plan.alpha - self.alpha) > 1e-12
        ):
            filled.append("power_plan")
            plan = plan_power(
                self.sql,
                self.catalog.get(design.primary_metric),
                design.experiment_id,
                relative_mde=verdict.relative_mde,
                alpha=self.alpha,
                treatment_share=design.treatment_share,
            )
        return DesignSpec(
            question=question,
            design=design,
            relative_mde=verdict.relative_mde,
            alpha=self.alpha,
            power_plan=plan,
            interference_risk=interference_risk(design, self.catalog),
            notes=verdict.notes,
            filled_in=tuple(filled),
            usage=usage,
        )


__all__ = [
    "DEFAULT_MDE",
    "PLANNER_TOOLS",
    "SHARED_SUPPLY_TAG",
    "SYSTEM_PROMPT",
    "DesignSpec",
    "PlannerAgent",
    "PlannerError",
    "PlannerVerdict",
    "interference_risk",
]
