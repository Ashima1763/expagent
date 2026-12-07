"""The Analyst agent: from an analysis request to a typed, tool-backed analysis.

The Analyst is given an :class:`AnalysisRequest` (which experiment, which metrics, a
final or interim read, and any feedback from the Critic). It decides which tools to run
(the SRM check, metric tests, the daily-lift test, the interim boundary check, ad-hoc
SQL) and ends with a JSON verdict: a recommendation and its rationale.

The model chooses *what* to run and *what to recommend*; every number in the resulting
:class:`Analysis` comes from a tool's raw return value, never from the model's text
(D-002, D-027). If the model never tested the primary metric or a guardrail, the agent
runs those tests itself so the analysis is complete, and records that it did (D-030).

Used on its own, :func:`run_analyst_baseline` is the single-agent baseline: the Analyst
reads the registered design and answers, with no Planner, Data agent or Critic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.handoff import AgentName
from expagent.agents.llm import LLMClient
from expagent.agents.loop import run_tool_loop
from expagent.agents.messages import Message, Usage
from expagent.agents.structured import StructuredOutputError, parse_model, schema_instructions
from expagent.agents.toolkit import warehouse_toolkit
from expagent.agents.tools import ToolOutcome
from expagent.agents.trace import Trace
from expagent.simulator import Decision
from expagent.stats import LiftTrend, SequentialDecision, SRMResult, TestResult
from expagent.warehouse import (
    MetricCatalog,
    ReadOnlySQLTool,
    RegisteredDesign,
    default_catalog,
    fetch_design,
    metric_test,
)

ValueT = TypeVar("ValueT")

DEFAULT_GUARDRAIL_TOLERANCE = 0.02
"""Tolerated relative degradation for a guardrail the catalog gives no tolerance for."""

ANALYST_TOOLS = (
    "describe_experiment",
    "list_metrics",
    "srm_check",
    "metric_test",
    "daily_lift",
    "interim_check",
    "run_sql",
)


class AnalystError(RuntimeError):
    """The Analyst couldn't produce a usable verdict."""


class AnalysisRequest(BaseModel):
    """What the Analyst is asked to analyse.

    Attributes:
        experiment_id: Experiment to analyse.
        question: The question in plain language.
        primary_metric: The pre-registered decision metric.
        guardrail_metrics: Metrics that must not degrade.
        higher_is_better: Direction of improvement for each metric above.
        guardrail_tolerances: Largest tolerated relative degradation per guardrail.
        alpha: Significance level.
        n_days_planned: Planned length of the experiment.
        through_day: Last day of data to use for an interim read; ``None`` for a final
            read on all the data.
        feedback: Issues raised by the Critic on an earlier attempt, as ``"CODE: text"``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(min_length=1)
    question: str = ""
    primary_metric: str = Field(min_length=1)
    guardrail_metrics: tuple[str, ...] = ()
    higher_is_better: dict[str, bool] = Field(default_factory=dict)
    guardrail_tolerances: dict[str, float] = Field(default_factory=dict)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    n_days_planned: int | None = Field(default=None, gt=0)
    through_day: int | None = Field(default=None, ge=0)
    feedback: tuple[str, ...] = ()

    @property
    def interim(self) -> bool:
        """True if this is a read before the planned end."""
        return self.through_day is not None

    @classmethod
    def from_design(
        cls,
        design: RegisteredDesign,
        catalog: MetricCatalog | None = None,
        *,
        question: str = "",
        alpha: float = 0.05,
    ) -> AnalysisRequest:
        """A request for the registered metrics, interim if the data is incomplete."""
        catalog = catalog if catalog is not None else default_catalog()
        metrics = (design.primary_metric, *design.guardrail_metrics)
        tolerances = {}
        for name in design.guardrail_metrics:
            tolerance = catalog.get(name).max_relative_degradation
            tolerances[name] = tolerance if tolerance is not None else DEFAULT_GUARDRAIL_TOLERANCE
        return cls(
            experiment_id=design.experiment_id,
            question=question or design.hypothesis,
            primary_metric=design.primary_metric,
            guardrail_metrics=design.guardrail_metrics,
            higher_is_better={m: catalog.get(m).higher_is_better for m in metrics},
            guardrail_tolerances=tolerances,
            alpha=alpha,
            n_days_planned=design.n_days,
            through_day=None if design.complete else max(design.days_observed - 1, 0),
        )

    def with_feedback(self, feedback: Sequence[str]) -> AnalysisRequest:
        """The same request with the Critic's feedback attached."""
        return self.model_copy(update={"feedback": tuple(feedback)})


class GuardrailReading(BaseModel):
    """A guardrail metric's test and whether it breached its tolerance.

    A guardrail is breached when the change is significant at the request's alpha *and*
    the point estimate degrades the metric by more than the tolerance (D-030).
    """

    model_config = ConfigDict(frozen=True)

    metric: str
    result: TestResult
    tolerance: float = Field(gt=0, lt=1)
    higher_is_better: bool
    breached: bool


def assess_guardrail(
    metric: str, result: TestResult, *, tolerance: float, higher_is_better: bool
) -> GuardrailReading:
    """Apply the breach rule to one guardrail's test result."""
    lift = result.relative_lift
    harm = 0.0 if lift is None else (-lift if higher_is_better else lift)
    return GuardrailReading(
        metric=metric,
        result=result,
        tolerance=tolerance,
        higher_is_better=higher_is_better,
        breached=result.significant and harm > tolerance,
    )


class AnalystVerdict(BaseModel):
    """The model's conclusion, the only part of the analysis it writes itself."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recommendation: Decision = Field(
        description="ship, dont_ship, or iterate (fix or extend the test before deciding)."
    )
    rationale: str = Field(min_length=1, description="Two to four sentences, citing tools.")
    evidence_metrics: tuple[str, ...] = Field(
        default=(), description="Metrics the recommendation rests on."
    )


class Analysis(BaseModel):
    """The Analyst's output: tool results plus its verdict.

    Attributes:
        request: What was asked.
        primary: Test of the primary metric (on the requested days).
        guardrails: Guardrail readings.
        srm: The SRM check, if the Analyst ran it.
        trend: The daily-lift test of the primary metric, if run.
        interim: The interim boundary check of the primary metric, if run.
        verdict: The model's recommendation and rationale.
        tools_used: Tools the model called, in order.
        filled_in: Tests the agent ran itself because the model didn't.
        steps: Model calls made.
        usage: Tokens used.
    """

    model_config = ConfigDict(frozen=True)

    request: AnalysisRequest
    primary: TestResult
    guardrails: tuple[GuardrailReading, ...] = ()
    srm: SRMResult | None = None
    trend: LiftTrend | None = None
    interim: SequentialDecision | None = None
    verdict: AnalystVerdict
    tools_used: tuple[str, ...] = ()
    filled_in: tuple[str, ...] = ()
    steps: int = 0
    usage: Usage = Field(default_factory=Usage)

    @property
    def recommendation(self) -> Decision:
        """The recommended decision."""
        return self.verdict.recommendation

    @property
    def breached_guardrails(self) -> tuple[str, ...]:
        """Guardrails that breached their tolerance."""
        return tuple(g.metric for g in self.guardrails if g.breached)

    def summary(self) -> str:
        """A few lines for a memo or another agent's context."""
        lines = [f"Recommendation: {self.recommendation} ({self.request.experiment_id})"]
        lines.append(f"Primary: {self.primary.summary()}")
        lines += [
            f"Guardrail {g.metric}: {g.result.summary()}"
            + (" BREACHED" if g.breached else "")
            for g in self.guardrails
        ]
        for extra in (self.srm, self.trend, self.interim):
            if extra is not None:
                lines.append(extra.summary())
        lines.append(f"Rationale: {self.verdict.rationale}")
        return "\n".join(lines)


SYSTEM_PROMPT = """\
You are the Analyst in an experimentation team for a ride-hailing marketplace. You
analyse one A/B test with the tools provided and recommend ship, dont_ship or iterate.

Rules:
- Every number you rely on must come from a tool. Never compute statistics yourself.
- The decision rests on the pre-registered primary metric. Guardrails must not degrade
  beyond their tolerance.
- Check that the assignment is healthy (srm_check) before trusting any effect.
- If through_day is set, this is an interim read: test with through_day and judge it with
  interim_check, not with the nominal p-value.
- Look at daily_lift for the primary metric: a fading lift means the pooled estimate
  overstates the long-run effect.
- "iterate" means the test can't support a decision yet (broken assignment, interim
  data, novelty, interference, too little power): fix or extend it first.
- If the request contains feedback from the Critic, address every point.
"""


def _request_prompt(request: AnalysisRequest) -> str:
    body = json.dumps(request.model_dump(mode="json"), indent=2)
    return (
        f"Analyse this experiment.\n\nRequest:\n```json\n{body}\n```\n\n"
        "When you are done, reply with the verdict JSON only.\n\n"
        f"{schema_instructions(AnalystVerdict)}"
    )


def _matches(outcome: ToolOutcome, name: str, **arguments: object) -> bool:
    if outcome.is_error or outcome.call.name != name:
        return False
    return all(outcome.call.arguments.get(k) == v for k, v in arguments.items())


def _last(
    outcomes: Sequence[ToolOutcome], name: str, kind: type[ValueT], **arguments: object
) -> ValueT | None:
    """The value of the most recent successful call of ``name`` with these arguments."""
    for outcome in reversed(outcomes):
        if _matches(outcome, name, **arguments) and isinstance(outcome.value, kind):
            return outcome.value
    return None


class AnalystAgent:
    """Runs the Analyst on a request with an LLM and the warehouse tools.

    Args:
        llm: Model client.
        sql: Read-only SQL tool on the warehouse.
        catalog: Metric catalog; the packaged default if omitted.
        max_steps: Most model calls per attempt.
        max_format_retries: Extra attempts when the verdict JSON doesn't parse.
        trace: Where to record the run.
    """

    name = AgentName.ANALYST

    def __init__(
        self,
        llm: LLMClient,
        sql: ReadOnlySQLTool,
        catalog: MetricCatalog | None = None,
        *,
        max_steps: int = 12,
        max_format_retries: int = 2,
        trace: Trace | None = None,
    ) -> None:
        self.llm = llm
        self.sql = sql
        self.catalog = catalog if catalog is not None else default_catalog()
        self.max_steps = max_steps
        self.max_format_retries = max_format_retries
        self.trace = trace
        self.registry = warehouse_toolkit(sql, self.catalog).subset(ANALYST_TOOLS)

    def run(self, request: AnalysisRequest) -> Analysis:
        """Analyse ``request``.

        Raises:
            AnalystError: if no parseable verdict arrives within the retries.
        """
        messages: list[Message] = [Message.user(_request_prompt(request))]
        outcomes: list[ToolOutcome] = []
        usage = Usage()
        steps = 0
        verdict: AnalystVerdict | None = None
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
            steps += loop.steps
            try:
                verdict = parse_model(loop.final_text, AnalystVerdict)
                break
            except StructuredOutputError as exc:
                error = str(exc)
                messages = [
                    *loop.messages,
                    Message.user(f"Your answer couldn't be used: {exc}. Reply with JSON only."),
                ]
        if verdict is None:
            raise AnalystError(f"no usable verdict after {steps} model calls: {error}")
        return self._assemble(request, verdict, outcomes, steps, usage)

    def _test(self, request: AnalysisRequest, metric: str) -> TestResult:
        return metric_test(
            self.sql,
            self.catalog.get(metric),
            request.experiment_id,
            alpha=request.alpha,
            max_day=request.through_day,
        )

    def _assemble(
        self,
        request: AnalysisRequest,
        verdict: AnalystVerdict,
        outcomes: list[ToolOutcome],
        steps: int,
        usage: Usage,
    ) -> Analysis:
        filled: list[str] = []

        def reading(metric: str) -> TestResult:
            for outcome in reversed(outcomes):
                if not _matches(outcome, "metric_test", metric=metric):
                    continue
                args = outcome.call.arguments
                same_days = args.get("through_day") == request.through_day
                default_test = args.get("alternative", "two-sided") == "two-sided"
                same_alpha = args.get("alpha", 0.05) == request.alpha
                if same_days and default_test and same_alpha:
                    if isinstance(outcome.value, TestResult):
                        return outcome.value
            filled.append(f"metric_test:{metric}")
            return self._test(request, metric)

        primary = reading(request.primary_metric)
        guardrails = tuple(
            assess_guardrail(
                m,
                reading(m),
                tolerance=request.guardrail_tolerances.get(m, DEFAULT_GUARDRAIL_TOLERANCE),
                higher_is_better=request.higher_is_better.get(
                    m, self.catalog.get(m).higher_is_better
                ),
            )
            for m in request.guardrail_metrics
        )
        return Analysis(
            request=request,
            primary=primary,
            guardrails=guardrails,
            srm=_last(outcomes, "srm_check", SRMResult),
            trend=_last(outcomes, "daily_lift", LiftTrend, metric=request.primary_metric),
            interim=_last(
                outcomes, "interim_check", SequentialDecision, metric=request.primary_metric
            ),
            verdict=verdict,
            tools_used=tuple(o.call.name for o in outcomes),
            filled_in=tuple(filled),
            steps=steps,
            usage=usage,
        )


def run_analyst_baseline(
    llm: LLMClient,
    sql: ReadOnlySQLTool,
    experiment_id: str,
    *,
    question: str = "",
    catalog: MetricCatalog | None = None,
    trace: Trace | None = None,
) -> Analysis:
    """The single-agent baseline: the Analyst alone, on the registered design."""
    design = fetch_design(sql, experiment_id)
    request = AnalysisRequest.from_design(design, catalog, question=question)
    return AnalystAgent(llm, sql, catalog, trace=trace).run(request)


__all__ = [
    "ANALYST_TOOLS",
    "DEFAULT_GUARDRAIL_TOLERANCE",
    "Analysis",
    "AnalysisRequest",
    "AnalystAgent",
    "AnalystError",
    "AnalystVerdict",
    "GuardrailReading",
    "SYSTEM_PROMPT",
    "assess_guardrail",
    "run_analyst_baseline",
]
