"""A typed state machine that runs Planner → Data → Analyst ⇄ Critic → Reporter.

The orchestrator is deliberately small (D-004): each stage is a method that does one
agent's work, stores its typed output on the run state, records a typed
:class:`~expagent.agents.handoff.Handoff`, and returns the next stage. Allowed moves are
listed in :data:`TRANSITIONS`, and any other move is a bug that stops the run. The
Analyst ⇄ Critic loop is a CRITIQUE → ANALYZE transition taken while the Critic still
has open issues and revisions are left.

:class:`PipelineConfig` switches stages off for the ablations: ``baseline()`` is the
Analyst alone (then the Reporter), ``no_critic()`` drops the review loop, and ``full()``
runs everything. :meth:`AgentModels.offline` wires every agent to its deterministic
policy, so the whole pipeline runs without a model or network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from expagent.agents.analyst import (
    Analysis,
    AnalysisRequest,
    AnalystAgent,
    AnalystError,
)
from expagent.agents.critic import (
    CriticAgent,
    Critique,
    CritiqueVerdict,
    IssueCode,
    ReviewResult,
    final_decision,
)
from expagent.agents.data import DataAgent, DataAgentError, Dataset
from expagent.agents.handoff import AgentName, Handoff, Question
from expagent.agents.llm import LLMClient, LLMError
from expagent.agents.messages import Usage
from expagent.agents.planner import DesignSpec, PlannerAgent, PlannerError
from expagent.agents.policies import AnalystPolicy, DataPolicy, PlannerPolicy, ReporterPolicy
from expagent.agents.reporter import DecisionMemo, ReporterAgent, ReporterError
from expagent.agents.trace import EventKind, Trace
from expagent.simulator import Decision
from expagent.warehouse import MetricCatalog, ReadOnlySQLTool, default_catalog, fetch_design
from expagent.warehouse.sql_tool import SQLToolError


class Stage(StrEnum):
    """Where a run is."""

    PLAN = "plan"
    DATA = "data"
    ANALYZE = "analyze"
    CRITIQUE = "critique"
    REPORT = "report"
    DONE = "done"
    FAILED = "failed"


TRANSITIONS: dict[Stage, frozenset[Stage]] = {
    Stage.PLAN: frozenset({Stage.DATA, Stage.ANALYZE, Stage.FAILED}),
    Stage.DATA: frozenset({Stage.ANALYZE, Stage.FAILED}),
    Stage.ANALYZE: frozenset({Stage.CRITIQUE, Stage.REPORT, Stage.FAILED}),
    Stage.CRITIQUE: frozenset({Stage.ANALYZE, Stage.REPORT, Stage.FAILED}),
    Stage.REPORT: frozenset({Stage.DONE, Stage.FAILED}),
}
"""Allowed moves between stages."""

_AGENT_ERRORS = (
    PlannerError,
    DataAgentError,
    AnalystError,
    ReporterError,
    LLMError,
    SQLToolError,
    ValueError,
)


class PipelineConfig(BaseModel):
    """Which stages run.

    Attributes:
        name: Label used in results.
        use_planner: Run the Planner (needed by the Data agent and the Critic).
        use_data_agent: Run the Data agent.
        use_critic: Run the Analyst ⇄ Critic review loop.
        max_revisions: Times the Critic can send the analysis back.
    """

    model_config = ConfigDict(frozen=True)

    name: str = "full"
    use_planner: bool = True
    use_data_agent: bool = True
    use_critic: bool = True
    max_revisions: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def _needs_planner(self) -> PipelineConfig:
        if (self.use_data_agent or self.use_critic) and not self.use_planner:
            raise ValueError("the Data agent and the Critic need the Planner's design spec")
        return self

    @classmethod
    def full(cls, max_revisions: int = 2) -> PipelineConfig:
        """Every agent, with the review loop."""
        return cls(name="full", max_revisions=max_revisions)

    @classmethod
    def no_critic(cls) -> PipelineConfig:
        """Planner, Data agent, Analyst and Reporter, without review."""
        return cls(name="no_critic", use_critic=False)

    @classmethod
    def baseline(cls) -> PipelineConfig:
        """The single-agent baseline: the Analyst alone, then the Reporter."""
        return cls(name="baseline", use_planner=False, use_data_agent=False, use_critic=False)


@dataclass(frozen=True)
class AgentModels:
    """The model client behind each agent (they can differ, e.g. a cheaper Data model)."""

    planner: LLMClient
    data: LLMClient
    analyst: LLMClient
    reporter: LLMClient
    judge: LLMClient | None = None

    @classmethod
    def single(cls, llm: LLMClient, *, judge: LLMClient | None = None) -> AgentModels:
        """One client for every agent."""
        return cls(planner=llm, data=llm, analyst=llm, reporter=llm, judge=judge)

    @classmethod
    def offline(cls, *, thorough_analyst: bool = False) -> AgentModels:
        """The deterministic policies of :mod:`expagent.agents.policies` (D-031)."""
        return cls(
            planner=PlannerPolicy(),
            data=DataPolicy(),
            analyst=AnalystPolicy(thorough=thorough_analyst),
            reporter=ReporterPolicy(),
        )


class RunResult(BaseModel):
    """Everything one run produced.

    Attributes:
        question: The question asked.
        config: The pipeline configuration.
        stages: Stages visited, in order (ending in ``done`` or ``failed``).
        spec: The Planner's design spec, if it ran.
        dataset: The Data agent's dataset, if it ran.
        analyses: Every analysis, in order.
        critiques: Every critique, in order.
        memo: The decision memo, if the run finished.
        decision: The final decision, if the run finished.
        handoffs: Typed messages passed between agents, in order.
        error: What went wrong, for failed runs.
        trace: Every model call, tool call and hand-off (not serialised).
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    question: Question
    config: PipelineConfig
    stages: tuple[Stage, ...]
    spec: DesignSpec | None = None
    dataset: Dataset | None = None
    analyses: tuple[Analysis, ...] = ()
    critiques: tuple[Critique, ...] = ()
    memo: DecisionMemo | None = None
    decision: Decision | None = None
    handoffs: tuple[Handoff, ...] = ()
    error: str | None = None
    trace: Trace | None = Field(default=None, exclude=True, repr=False)

    @property
    def succeeded(self) -> bool:
        """True if the run produced a memo."""
        return self.stages[-1] is Stage.DONE

    @property
    def final_analysis(self) -> Analysis | None:
        """The last analysis, if any."""
        return self.analyses[-1] if self.analyses else None

    @property
    def revisions(self) -> int:
        """Times the Critic sent the analysis back."""
        return max(len(self.analyses) - 1, 0)

    @property
    def issue_codes(self) -> tuple[IssueCode, ...]:
        """Every issue code raised in any review, without repeats."""
        seen: dict[IssueCode, None] = {}
        for critique in self.critiques:
            for code in critique.codes:
                seen.setdefault(code, None)
        return tuple(seen)

    @property
    def usage(self) -> Usage:
        """Tokens used by every agent."""
        total = Usage()
        for part in (self.spec, self.dataset, self.memo, *self.analyses, *self.critiques):
            if part is not None:
                total += part.usage
        return total


@dataclass
class RunState:
    """Mutable state of one run, advanced one stage at a time by :meth:`Orchestrator.step`.

    Attributes:
        question: The question asked.
        trace: The run's trace.
        stages: Stages visited so far; the last one is the current stage.
        error: Why the run failed, if it did.
        spec, dataset, request, memo, analyses, critiques, handoffs: What the agents
            have produced so far.
    """

    question: Question
    trace: Trace
    stages: list[Stage]
    error: str | None = None
    spec: DesignSpec | None = None
    dataset: Dataset | None = None
    request: AnalysisRequest | None = None
    memo: DecisionMemo | None = None
    analyses: list[Analysis] = field(default_factory=list)
    critiques: list[Critique] = field(default_factory=list)
    handoffs: list[Handoff] = field(default_factory=list)

    @property
    def stage(self) -> Stage:
        """The current stage."""
        return self.stages[-1]

    @property
    def finished(self) -> bool:
        """True once the run is done or has failed."""
        return self.stage in (Stage.DONE, Stage.FAILED)


class Orchestrator:
    """Runs the agents on a question as a state machine.

    Args:
        models: The model client for each agent.
        sql: Read-only SQL tool on the warehouse.
        catalog: Metric catalog; the packaged default if omitted.
        config: Which stages run.
        trace: Where to record the run; a new trace per run if omitted.
    """

    def __init__(
        self,
        models: AgentModels,
        sql: ReadOnlySQLTool,
        catalog: MetricCatalog | None = None,
        *,
        config: PipelineConfig | None = None,
        trace: Trace | None = None,
    ) -> None:
        self.models = models
        self.sql = sql
        self.catalog = catalog if catalog is not None else default_catalog()
        self.config = config if config is not None else PipelineConfig.full()
        self._trace = trace

    def start(self, question: Question | str) -> RunState:
        """A new run of ``question``, at its first stage."""
        if isinstance(question, str):
            question = Question(text=question)
        trace = self._trace if self._trace is not None else Trace()
        first = Stage.PLAN if self.config.use_planner else Stage.ANALYZE
        return RunState(question=question, trace=trace, stages=[first])

    def step(self, state: RunState) -> Stage:
        """Run the current stage and move to the next; returns the new stage.

        Agent failures move the run to ``failed`` and are recorded on the state.

        Raises:
            RuntimeError: if the run is already finished, or a stage asks for a move
                that :data:`TRANSITIONS` doesn't allow (a bug).
        """
        stage = state.stage
        if state.finished:
            raise RuntimeError(f"the run is already {stage}")
        handlers = {
            Stage.PLAN: self._plan,
            Stage.DATA: self._data,
            Stage.ANALYZE: self._analyze,
            Stage.CRITIQUE: self._critique,
            Stage.REPORT: self._report,
        }
        try:
            following = handlers[stage](state)
        except _AGENT_ERRORS as exc:
            state.error = f"{stage} failed: {type(exc).__name__}: {exc}"
            state.trace.record("orchestrator", EventKind.NOTE, state.error)
            following = Stage.FAILED
        if following not in TRANSITIONS[stage]:
            raise RuntimeError(f"illegal transition {stage} -> {following}")
        state.stages.append(following)
        return following

    def result(self, state: RunState) -> RunResult:
        """The :class:`RunResult` of a run (finished or not)."""
        decision = None
        if state.stage is Stage.DONE and state.memo is not None:
            decision = state.memo.decision
        return RunResult(
            question=state.question,
            config=self.config,
            stages=tuple(state.stages),
            spec=state.spec,
            dataset=state.dataset,
            analyses=tuple(state.analyses),
            critiques=tuple(state.critiques),
            memo=state.memo,
            decision=decision,
            handoffs=tuple(state.handoffs),
            error=state.error,
            trace=state.trace,
        )

    def run(self, question: Question | str) -> RunResult:
        """Answer ``question`` and return everything the run produced."""
        state = self.start(question)
        while not state.finished:
            self.step(state)
        return self.result(state)

    # -- stages ----------------------------------------------------------------------------

    def _handoff(
        self,
        state: RunState,
        sender: AgentName,
        recipient: AgentName,
        payload: BaseModel,
        note: str = "",
    ) -> None:
        handoff = Handoff(sender=sender, recipient=recipient, payload=payload, note=note)
        state.handoffs.append(handoff)
        state.trace.record(
            str(sender),
            EventKind.HANDOFF,
            f"{sender} -> {recipient}: {type(payload).__name__}",
            recipient=str(recipient),
            payload_type=type(payload).__name__,
            note=note,
        )

    def _plan(self, state: RunState) -> Stage:
        planner = PlannerAgent(self.models.planner, self.sql, self.catalog, trace=state.trace)
        state.spec = planner.run(state.question)
        state.request = state.spec.analysis_request(self.catalog)
        if self.config.use_data_agent:
            self._handoff(state, AgentName.PLANNER, AgentName.DATA, state.spec)
            return Stage.DATA
        self._handoff(state, AgentName.PLANNER, AgentName.ANALYST, state.request)
        return Stage.ANALYZE

    def _data(self, state: RunState) -> Stage:
        assert state.spec is not None and state.request is not None
        agent = DataAgent(self.models.data, self.sql, self.catalog, trace=state.trace)
        state.dataset = agent.run(state.spec)
        self._handoff(state, AgentName.DATA, AgentName.ANALYST, state.dataset)
        return Stage.ANALYZE

    def _analyze(self, state: RunState) -> Stage:
        if state.request is None:  # the baseline: no Planner, read the registered design
            if state.question.experiment_id is None:
                raise ValueError("without a Planner the question must name its experiment")
            design = fetch_design(self.sql, state.question.experiment_id)
            state.request = AnalysisRequest.from_design(
                design, self.catalog, question=state.question.text
            )
        analyst = AnalystAgent(self.models.analyst, self.sql, self.catalog, trace=state.trace)
        analysis = analyst.run(state.request)
        state.analyses.append(analysis)
        if self.config.use_critic:
            self._handoff(state, AgentName.ANALYST, AgentName.CRITIC, analysis)
            return Stage.CRITIQUE
        self._handoff(state, AgentName.ANALYST, AgentName.REPORTER, analysis)
        return Stage.REPORT

    def _critique(self, state: RunState) -> Stage:
        assert state.spec is not None and state.request is not None
        critic = CriticAgent(self.sql, self.catalog, judge=self.models.judge, trace=state.trace)
        critique = critic.review(
            state.spec, state.analyses[-1], state.dataset, review_round=len(state.analyses)
        )
        state.critiques.append(critique)
        rounds_left = len(state.analyses) <= self.config.max_revisions
        if critique.verdict is CritiqueVerdict.REVISE and rounds_left:
            state.request = state.request.with_feedback(critique.feedback())
            note = "; ".join(str(i.code) for i in critique.open_issues)
            sender, recipient = AgentName.CRITIC, AgentName.ANALYST
            self._handoff(state, sender, recipient, critique, note=f"revise: {note}")
            return Stage.ANALYZE
        self._handoff(state, AgentName.CRITIC, AgentName.REPORTER, critique)
        return Stage.REPORT

    def _report(self, state: RunState) -> Stage:
        assert state.analyses
        review = None
        if state.critiques:
            review = ReviewResult(
                analyses=tuple(state.analyses),
                critiques=tuple(state.critiques),
                decision=final_decision(state.analyses[-1], state.critiques[-1]),
            )
        reporter = ReporterAgent(self.models.reporter, trace=state.trace)
        state.memo = reporter.run(
            state.analyses[-1], review=review, spec=state.spec, dataset=state.dataset
        )
        self._handoff(state, AgentName.REPORTER, AgentName.USER, state.memo)
        return Stage.DONE


__all__ = [
    "TRANSITIONS",
    "AgentModels",
    "Orchestrator",
    "PipelineConfig",
    "RunResult",
    "RunState",
    "Stage",
]
