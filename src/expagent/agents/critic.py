"""The Critic agent: checks an analysis the way a senior data scientist would.

The Critic doesn't trust the Analyst's choice of tools. It re-runs the checks that
matter itself, from the warehouse, and compares the Analyst's recommendation with what
the evidence allows:

=================  ==============================================================  =========
Code               Raised when                                                     Requires
=================  ==============================================================  =========
DATA_QUALITY       the Data agent's checks failed                                  iterate
SRM                the unit counts per arm don't match the planned split           iterate
PEEKING            an interim read hasn't crossed its O'Brien-Fleming boundary     iterate
INTERFERENCE       a shared-supply design (D-033) shows a significant effect       iterate
NOVELTY            the primary metric's lift fades after the first days (D-029)    iterate
UNDERPOWERED       a flat primary result from a test too small for the MDE         iterate
GUARDRAIL          "ship" although a guardrail breached its tolerance              dont_ship
UNSUPPORTED_SHIP   "ship" without a significant improvement in the primary         dont_ship
MULTIPLICITY       "ship" resting on several metrics that don't survive Holm       dont_ship
=================  ==============================================================  =========

Each blocking issue names the decision the evidence requires, and it is *resolved* when
the Analyst's recommendation matches it. An analysis with no unresolved blocking issue
is approved; otherwise it goes back to the Analyst with the issues as feedback, up to a
retry cap (:func:`review_loop`). If the cap is reached, the highest-priority unresolved
issue decides (:func:`final_decision`, D-035).

An optional judge model (:attr:`CriticAgent.judge`) can add issues the rules don't
cover, such as a rationale that cites numbers no tool produced. Its issues are warnings
unless it marks them blocking and names the decision they require.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.analyst import Analysis, AnalysisRequest, AnalystAgent
from expagent.agents.data import Dataset
from expagent.agents.handoff import AgentName
from expagent.agents.llm import LLMClient
from expagent.agents.messages import LLMRequest, Message, Usage
from expagent.agents.planner import DesignSpec
from expagent.agents.structured import StructuredOutputError, parse_model, schema_instructions
from expagent.agents.trace import EventKind, Trace
from expagent.simulator import Decision
from expagent.stats import (
    NOVELTY_ALPHA,
    LiftTrend,
    SequentialDecision,
    SRMResult,
    group_sequential_design,
    holm,
    lift_trend_from_moments,
    sequential_test,
    srm_check,
)
from expagent.warehouse import (
    MetricCatalog,
    ReadOnlySQLTool,
    default_catalog,
    fetch_daily_moments,
    metric_test,
)


class IssueCode(StrEnum):
    """Kinds of problem the Critic raises, in priority order (most serious first)."""

    DATA_QUALITY = "DATA_QUALITY"
    SRM = "SRM"
    PEEKING = "PEEKING"
    INTERFERENCE = "INTERFERENCE"
    NOVELTY = "NOVELTY"
    UNDERPOWERED = "UNDERPOWERED"
    GUARDRAIL = "GUARDRAIL"
    UNSUPPORTED_SHIP = "UNSUPPORTED_SHIP"
    MULTIPLICITY = "MULTIPLICITY"
    JUDGE = "JUDGE"


PRIORITY = tuple(IssueCode)
"""Codes from most to least serious; the first unresolved one decides at the cap."""


class Severity(StrEnum):
    """Blocking issues must be resolved before approval; warnings go in the memo."""

    BLOCKING = "blocking"
    WARNING = "warning"


class Issue(BaseModel):
    """One problem found by the Critic.

    Attributes:
        code: What kind of problem.
        severity: Blocking or a warning.
        message: What was found, with the numbers.
        fix: What the Analyst (or the team) should do.
        required_decision: The decision the evidence allows, for blocking issues.
        resolved: Whether the analysis already reaches ``required_decision``.
    """

    model_config = ConfigDict(frozen=True)

    code: IssueCode
    severity: Severity
    message: str = Field(min_length=1)
    fix: str = ""
    required_decision: Decision | None = None
    resolved: bool = False

    @property
    def open(self) -> bool:
        """A blocking issue the analysis hasn't resolved."""
        return self.severity is Severity.BLOCKING and not self.resolved

    def feedback(self) -> str:
        """The issue as one line of Analyst feedback (``"CODE: message Fix: ..."``)."""
        text = f"{self.code}: {self.message}"
        return f"{text} Fix: {self.fix}" if self.fix else text


class CritiqueVerdict(StrEnum):
    """The Critic's overall call on one analysis."""

    APPROVE = "approve"
    REVISE = "revise"


class Critique(BaseModel):
    """The Critic's review of one analysis.

    Attributes:
        round: 1 for the first review, 2 after the first revision, and so on.
        issues: Every issue found, blocking first.
        srm: The Critic's own SRM check.
        trend: The Critic's own daily-lift test of the primary metric.
        interim: The Critic's own boundary check, for interim reads.
        usage: Tokens used by the judge, if any.
    """

    model_config = ConfigDict(frozen=True)

    round: int = Field(ge=1)
    issues: tuple[Issue, ...] = ()
    srm: SRMResult | None = None
    trend: LiftTrend | None = None
    interim: SequentialDecision | None = None
    usage: Usage = Field(default_factory=Usage)

    @property
    def open_issues(self) -> tuple[Issue, ...]:
        """Blocking issues the analysis hasn't resolved."""
        return tuple(i for i in self.issues if i.open)

    @property
    def verdict(self) -> CritiqueVerdict:
        """Approve if nothing blocking is open."""
        return CritiqueVerdict.REVISE if self.open_issues else CritiqueVerdict.APPROVE

    @property
    def codes(self) -> tuple[IssueCode, ...]:
        """Codes of every issue raised (blocking or not, resolved or not)."""
        return tuple(i.code for i in self.issues)

    def feedback(self) -> tuple[str, ...]:
        """Open issues as Analyst feedback."""
        return tuple(i.feedback() for i in self.open_issues)

    def summary(self) -> str:
        """A few lines for a memo or the trace."""
        head = f"Critique round {self.round}: {self.verdict}"
        lines = [head] + [
            f"  [{i.severity}{', resolved' if i.resolved else ''}] {i.code}: {i.message}"
            for i in self.issues
        ]
        return "\n".join(lines)


def _issue(
    code: IssueCode,
    message: str,
    fix: str,
    analysis: Analysis,
    required: Decision | None,
    severity: Severity = Severity.BLOCKING,
) -> Issue:
    resolved = required is not None and analysis.recommendation is required
    return Issue(
        code=code,
        severity=severity,
        message=message,
        fix=fix,
        required_decision=required if severity is Severity.BLOCKING else None,
        resolved=resolved if severity is Severity.BLOCKING else False,
    )


class JudgeIssue(BaseModel):
    """One issue from the judge model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message: str = Field(min_length=1)
    blocking: bool = False
    required_decision: Decision | None = None


class JudgeVerdict(BaseModel):
    """The judge model's answer: extra issues the rules may have missed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    issues: tuple[JudgeIssue, ...] = ()


JUDGE_SYSTEM = """\
You review an A/B test analysis for problems that automatic checks miss: a rationale
that contradicts the numbers, cites numbers no tool produced, or overstates certainty.
Only report real problems. If there are none, return an empty list.
"""


class CriticAgent:
    """Reviews analyses with rule checks run against the warehouse, plus an optional judge.

    Args:
        sql: Read-only SQL tool on the warehouse.
        catalog: Metric catalog; the packaged default if omitted.
        judge: Optional model that reviews the rationale (LLM-as-judge).
        novelty_alpha: Level of the daily-lift test.
        trace: Where to record reviews.
    """

    name = AgentName.CRITIC

    def __init__(
        self,
        sql: ReadOnlySQLTool,
        catalog: MetricCatalog | None = None,
        *,
        judge: LLMClient | None = None,
        novelty_alpha: float = NOVELTY_ALPHA,
        trace: Trace | None = None,
    ) -> None:
        self.sql = sql
        self.catalog = catalog if catalog is not None else default_catalog()
        self.judge = judge
        self.novelty_alpha = novelty_alpha
        self.trace = trace

    # -- independent checks --------------------------------------------------------------

    def _srm(self, spec: DesignSpec) -> SRMResult:
        rows = self.sql.run(
            "SELECT variant, COUNT(*) FROM assignments WHERE experiment_id = ? GROUP BY variant",
            (spec.experiment_id,),
        ).rows
        counts = {str(v): int(n) for v, n in rows}
        return srm_check(
            counts.get("control", 0),
            counts.get("treatment", 0),
            expected_treatment_share=spec.design.treatment_share,
        )

    def _trend(self, spec: DesignSpec) -> LiftTrend | None:
        daily = fetch_daily_moments(
            self.sql,
            self.catalog.get(spec.design.primary_metric),
            spec.experiment_id,
            max_day=spec.through_day,
        )
        try:
            return lift_trend_from_moments(daily, alpha=self.novelty_alpha)
        except ValueError:  # too few days to compare
            return None

    def _interim(self, spec: DesignSpec) -> SequentialDecision | None:
        if spec.through_day is None:
            return None
        fraction = (spec.through_day + 1) / spec.design.n_days
        result = metric_test(
            self.sql,
            self.catalog.get(spec.design.primary_metric),
            spec.experiment_id,
            alpha=spec.alpha,
            max_day=spec.through_day,
        )
        boundaries = group_sequential_design([fraction, 1.0], alpha=spec.alpha)
        return sequential_test([result], boundaries)

    # -- review ----------------------------------------------------------------------------

    def review(
        self,
        spec: DesignSpec,
        analysis: Analysis,
        dataset: Dataset | None = None,
        *,
        review_round: int = 1,
    ) -> Critique:
        """Check ``analysis`` against the design, the data and the warehouse."""
        issues: list[Issue] = []
        primary = analysis.primary
        primary_def = self.catalog.get(spec.design.primary_metric)
        improves = (primary.relative_lift or 0.0) > 0
        if not primary_def.higher_is_better:
            improves = (primary.relative_lift or 0.0) < 0
        it, no = Decision.ITERATE, Decision.DONT_SHIP  # the decisions issues can require

        if dataset is not None and not dataset.ready:
            failed = ", ".join(c.name for c in dataset.report.failed) or "the data agent"
            issues.append(
                _issue(
                    IssueCode.DATA_QUALITY,
                    f"The data failed validation ({failed}).",
                    "Fix the pipeline and reload before analysing.",
                    analysis,
                    it,
                )
            )

        srm = self._srm(spec)
        if srm.mismatch:
            issues.append(
                _issue(
                    IssueCode.SRM,
                    srm.summary(),
                    "Treat every estimate as invalid: find the assignment bug and re-run.",
                    analysis,
                    it,
                )
            )

        interim = self._interim(spec)
        if interim is not None:
            if interim.reject:
                issues.append(
                    _issue(
                        IssueCode.PEEKING,
                        f"Interim read that crossed its boundary: {interim.summary()}.",
                        "An early decision is justified; say so in the memo.",
                        analysis,
                        None,
                        Severity.WARNING,
                    )
                )
            else:
                issues.append(
                    _issue(
                        IssueCode.PEEKING,
                        f"Interim read (day {spec.through_day + 1} of {spec.design.n_days}) "
                        f"judged on a nominal p = {primary.p_value:.3g}; "
                        f"{interim.summary()}.",
                        "Keep the test running to its planned length.",
                        analysis,
                        it,
                    )
                )

        if spec.interference_risk:
            if primary.significant:
                issues.append(
                    _issue(
                        IssueCode.INTERFERENCE,
                        f"{spec.interference_risk} The measured {primary.relative_lift:+.2%} "
                        "is likely not the effect of shipping to everyone.",
                        "Re-run as a city-day switchback before sizing the launch.",
                        analysis,
                        it,
                    )
                )
            else:
                issues.append(
                    _issue(
                        IssueCode.INTERFERENCE,
                        spec.interference_risk,
                        "Interpret the null with care; a switchback would be cleaner.",
                        analysis,
                        None,
                        Severity.WARNING,
                    )
                )

        trend = self._trend(spec)
        if trend is not None and trend.fading:
            issues.append(
                _issue(
                    IssueCode.NOVELTY,
                    trend.summary(),
                    "Don't decide on the pooled lift: extend the test and read the "
                    "post-novelty window.",
                    analysis,
                    it,
                )
            )

        plan = spec.power_plan
        if interim is None and not plan.adequately_powered:
            if not primary.significant:
                issues.append(
                    _issue(
                        IssueCode.UNDERPOWERED,
                        f"Flat result from an underpowered test: {plan.summary()}.",
                        "A null here can't rule out the MDE; extend the test or accept a "
                        "larger MDE before calling it a no.",
                        analysis,
                        it,
                    )
                )
            else:
                issues.append(
                    _issue(
                        IssueCode.UNDERPOWERED,
                        f"Significant result from an underpowered test: {plan.summary()}. "
                        "The estimate is likely inflated (winner's curse).",
                        "Report the interval, not just the point estimate.",
                        analysis,
                        None,
                        Severity.WARNING,
                    )
                )

        if analysis.recommendation is Decision.SHIP:
            if analysis.breached_guardrails:
                names = ", ".join(analysis.breached_guardrails)
                issues.append(
                    _issue(
                        IssueCode.GUARDRAIL,
                        f"Recommends ship although guardrail(s) {names} breached tolerance.",
                        "A breached guardrail blocks the launch.",
                        analysis,
                        no,
                    )
                )
            if not (primary.significant and improves):
                issues.append(
                    _issue(
                        IssueCode.UNSUPPORTED_SHIP,
                        "Recommends ship without a significant improvement in the "
                        f"pre-registered primary metric ({primary.summary()}).",
                        "The decision must rest on the primary metric.",
                        analysis,
                        no,
                    )
                )
            issues += self._multiplicity(spec, analysis, analysis.verdict.evidence_metrics)

        judged, usage = self._judge(spec, analysis, issues)
        issues += judged
        issues.sort(key=lambda i: (i.severity is not Severity.BLOCKING, PRIORITY.index(i.code)))
        critique = Critique(
            round=review_round,
            issues=tuple(issues),
            srm=srm,
            trend=trend,
            interim=interim,
            usage=usage,
        )
        if self.trace is not None:
            self.trace.record(
                str(self.name),
                EventKind.NOTE,
                f"critique round {review_round}: {critique.verdict}",
                issues=[i.model_dump(mode="json") for i in issues],
            )
        return critique

    def _multiplicity(
        self, spec: DesignSpec, analysis: Analysis, evidence: Sequence[str]
    ) -> list[Issue]:
        """Holm over the metrics a ship rests on, when it rests on more than one."""
        guardrails = set(spec.design.guardrail_metrics)
        family = list(dict.fromkeys(m for m in evidence if m not in guardrails))
        if len(family) < 2:
            return []
        p_values = {}
        for metric in family:
            if metric == analysis.primary.metric:
                p_values[metric] = analysis.primary.p_value
            else:
                p_values[metric] = metric_test(
                    self.sql,
                    self.catalog.get(metric),
                    spec.experiment_id,
                    alpha=spec.alpha,
                    max_day=spec.through_day,
                ).p_value
        adjusted = holm(p_values, alpha=spec.alpha)
        if spec.design.primary_metric in adjusted.rejected_labels:
            return []
        shown = ", ".join(
            f"{m} {p:.3g}"
            for m, p in zip(adjusted.labels, adjusted.adjusted_p_values, strict=True)
        )
        return [
            _issue(
                IssueCode.MULTIPLICITY,
                f"The ship rests on {len(family)} metrics; after Holm correction the primary "
                f"metric is not significant (adjusted p: {shown}).",
                "Decide on the pre-registered primary metric; treat the rest as exploratory.",
                analysis,
                Decision.DONT_SHIP,
            )
        ]

    def _judge(
        self, spec: DesignSpec, analysis: Analysis, issues: Sequence[Issue]
    ) -> tuple[list[Issue], Usage]:
        if self.judge is None:
            return [], Usage()
        found = "\n".join(f"- {i.code}: {i.message}" for i in issues) or "- none"
        prompt = (
            f"Design:\n{spec.summary()}\n\nAnalysis:\n{analysis.summary()}\n\n"
            f"Issues the automatic checks already raised:\n{found}\n\n"
            f"{schema_instructions(JudgeVerdict)}"
        )
        request = LLMRequest(system=JUDGE_SYSTEM, messages=(Message.user(prompt),))
        response = self.judge.complete(request)
        if self.trace is not None:
            self.trace.record_llm_call("critic-judge", response)
        try:
            verdict = parse_model(response.content, JudgeVerdict)
        except StructuredOutputError as exc:
            unreadable = _issue(
                IssueCode.JUDGE,
                f"The judge's review couldn't be parsed ({exc}).",
                "",
                analysis,
                None,
                Severity.WARNING,
            )
            return [unreadable], response.usage
        out = []
        for found_issue in verdict.issues:
            blocking = found_issue.blocking and found_issue.required_decision is not None
            out.append(
                _issue(
                    IssueCode.JUDGE,
                    found_issue.message,
                    "",
                    analysis,
                    found_issue.required_decision if blocking else None,
                    Severity.BLOCKING if blocking else Severity.WARNING,
                )
            )
        return out, response.usage


def final_decision(analysis: Analysis, critique: Critique | None) -> Decision:
    """The decision after review (D-035).

    The Analyst's recommendation stands unless a blocking issue is still open; then the
    most serious open issue's required decision wins.
    """
    if critique is None or not critique.open_issues:
        return analysis.recommendation
    first = min(critique.open_issues, key=lambda i: PRIORITY.index(i.code))
    return first.required_decision or Decision.ITERATE


class ReviewResult(BaseModel):
    """Every round of an analyse-review loop.

    Attributes:
        analyses: The Analyst's analyses, one per round.
        critiques: The Critic's reviews, one per round.
        decision: The decision after the last review.
    """

    model_config = ConfigDict(frozen=True)

    analyses: tuple[Analysis, ...]
    critiques: tuple[Critique, ...]
    decision: Decision

    @property
    def final_analysis(self) -> Analysis:
        """The last analysis."""
        return self.analyses[-1]

    @property
    def final_critique(self) -> Critique:
        """The last review."""
        return self.critiques[-1]

    @property
    def revisions(self) -> int:
        """Times the analysis was sent back."""
        return len(self.analyses) - 1

    @property
    def approved(self) -> bool:
        """True if the last review approved the analysis."""
        return self.final_critique.verdict is CritiqueVerdict.APPROVE

    @property
    def issue_codes(self) -> tuple[IssueCode, ...]:
        """Every code raised in any round, without repeats, in order."""
        seen: dict[IssueCode, None] = {}
        for critique in self.critiques:
            for code in critique.codes:
                seen.setdefault(code, None)
        return tuple(seen)


def review_loop(
    analyst: AnalystAgent,
    critic: CriticAgent,
    spec: DesignSpec,
    request: AnalysisRequest,
    dataset: Dataset | None = None,
    *,
    max_revisions: int = 2,
) -> ReviewResult:
    """Analyse, review, and send back with feedback until approved or out of retries."""
    if max_revisions < 0:
        raise ValueError(f"max_revisions must be >= 0, got {max_revisions}")
    analyses: list[Analysis] = []
    critiques: list[Critique] = []
    for round_ in range(1, max_revisions + 2):
        analysis = analyst.run(request)
        critique = critic.review(spec, analysis, dataset, review_round=round_)
        analyses.append(analysis)
        critiques.append(critique)
        if critique.verdict is CritiqueVerdict.APPROVE:
            break
        request = request.with_feedback(critique.feedback())
    return ReviewResult(
        analyses=tuple(analyses),
        critiques=tuple(critiques),
        decision=final_decision(analyses[-1], critiques[-1]),
    )


def issues_json(critique: Critique) -> str:
    """The critique's issues as JSON, for logs and memos."""
    return json.dumps([i.model_dump(mode="json") for i in critique.issues], indent=2)


__all__ = [
    "JUDGE_SYSTEM",
    "PRIORITY",
    "CriticAgent",
    "Critique",
    "CritiqueVerdict",
    "Issue",
    "IssueCode",
    "JudgeIssue",
    "JudgeVerdict",
    "ReviewResult",
    "Severity",
    "final_decision",
    "issues_json",
    "review_loop",
]
