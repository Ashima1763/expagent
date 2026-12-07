"""The Reporter agent: a decision memo a PM can act on.

The memo's decision and numbers are fixed before the model writes a word: the decision
comes from :func:`~expagent.agents.critic.final_decision` and the results table from the
Analyst's tool-backed :class:`~expagent.agents.analyst.Analysis`. The model writes the
prose (a headline, a short summary and next steps) from that material. The fixes the
Critic attached to blocking issues always lead the next steps (D-037).

:meth:`DecisionMemo.to_markdown` renders the memo for humans, with an appendix that
traces how it was reached: review rounds, the issues raised, and tests the agents had to
run themselves.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.analyst import Analysis, GuardrailReading
from expagent.agents.critic import Critique, Issue, ReviewResult, Severity, final_decision
from expagent.agents.data import Dataset
from expagent.agents.handoff import AgentName
from expagent.agents.llm import LLMClient
from expagent.agents.loop import run_tool_loop
from expagent.agents.messages import Message, Usage
from expagent.agents.planner import DesignSpec
from expagent.agents.structured import StructuredOutputError, parse_model, schema_instructions
from expagent.agents.trace import Trace
from expagent.simulator import Decision
from expagent.stats import TestResult

DECISION_LABELS = {
    Decision.SHIP: "SHIP",
    Decision.DONT_SHIP: "DON'T SHIP",
    Decision.ITERATE: "ITERATE (fix or extend the test before deciding)",
}


class ReporterError(RuntimeError):
    """The Reporter couldn't produce a usable draft."""


class MemoDraft(BaseModel):
    """The prose the model writes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    headline: str = Field(min_length=1, description="One sentence: the decision and why.")
    summary: str = Field(min_length=1, description="Three to five sentences for a PM.")
    next_steps: tuple[str, ...] = Field(default=(), description="Concrete actions.")


class DecisionMemo(BaseModel):
    """A ship / don't ship / iterate memo.

    Attributes:
        experiment_id: The experiment.
        question: The question asked.
        decision: The decision after review.
        recommendation: What the Analyst recommended in its last analysis.
        headline: One-sentence summary.
        summary: A short paragraph for a PM.
        primary: The primary metric's test.
        guardrails: Guardrail readings.
        issues: Issues from the last review (blocking and warnings).
        next_steps: Actions, the Critic's fixes for blocking issues first.
        design: The design summary, when a Planner ran.
        data: The data summary, when a Data agent ran.
        review_rounds: Number of analyses reviewed (0 without a Critic).
        filled_in: Steps the agents ran themselves because the model didn't.
        usage: Tokens used by the Reporter.
    """

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    question: str
    decision: Decision
    recommendation: Decision
    headline: str
    summary: str
    primary: TestResult
    guardrails: tuple[GuardrailReading, ...] = ()
    issues: tuple[Issue, ...] = ()
    next_steps: tuple[str, ...] = ()
    design: str | None = None
    data: str | None = None
    review_rounds: int = 0
    filled_in: tuple[str, ...] = ()
    usage: Usage = Field(default_factory=Usage)

    @property
    def overruled(self) -> bool:
        """True if review changed the Analyst's recommendation."""
        return self.decision is not self.recommendation

    def to_markdown(self) -> str:
        """The memo as Markdown."""
        lines = [
            f"# Decision memo: {self.experiment_id}",
            "",
            f"**Decision: {DECISION_LABELS[self.decision]}**",
            "",
            f"_{self.headline}_",
            "",
            f"**Question.** {self.question}",
            "",
            self.summary,
            "",
            "## Results",
            "",
            "| Metric | Role | Control | Treatment | Lift | 95% CI | p-value |",
            "|---|---|---|---|---|---|---|",
            _row(self.primary, "primary"),
        ]
        lines += [
            _row(g.result, "guardrail" + (" (breached)" if g.breached else ""))
            for g in self.guardrails
        ]
        if self.design or self.data:
            lines += ["", "## Design and data", ""]
            for text in (self.design, self.data):
                if text:
                    lines += [f"    {line}" for line in text.splitlines()]
        blocking = [i for i in self.issues if i.severity is Severity.BLOCKING]
        warnings = [i for i in self.issues if i.severity is Severity.WARNING]
        if blocking or warnings:
            lines += ["", "## Issues raised in review", ""]
            for issue in blocking:
                state = "resolved" if issue.resolved else "open"
                lines.append(f"- **{issue.code}** ({state}): {issue.message}")
            lines += [f"- {issue.code} (warning): {issue.message}" for issue in warnings]
        if self.next_steps:
            lines += ["", "## Next steps", ""]
            lines += [f"{n}. {step}" for n, step in enumerate(self.next_steps, 1)]
        lines += ["", "## How this was decided", ""]
        if self.review_rounds:
            lines.append(
                f"- The Analyst's analysis was reviewed by the Critic {self.review_rounds} "
                f"time(s); its last recommendation was **{self.recommendation}**."
            )
        else:
            lines.append("- No Critic reviewed this analysis.")
        if self.overruled:
            lines.append(f"- The review changed the decision to **{self.decision}**.")
        if self.filled_in:
            lines.append(f"- Steps the agents ran themselves: {', '.join(self.filled_in)}.")
        lines.append("- Every number in this memo comes from a tested statistics function.")
        return "\n".join(lines) + "\n"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2%}"


def _row(result: TestResult, role: str) -> str:
    ci = result.relative_ci
    ci_text = "n/a" if ci is None else f"{ci[0]:+.2%} to {ci[1]:+.2%}"
    return (
        f"| {result.metric or 'metric'} | {role} | {result.control_estimate:.4g} | "
        f"{result.treatment_estimate:.4g} | {_pct(result.relative_lift)} | {ci_text} | "
        f"{result.p_value:.3g} |"
    )


SYSTEM_PROMPT = """\
You are the Reporter in an experimentation team. Write a short decision memo for a
product manager from the material given. The decision is already made and is not yours
to change; explain it plainly. Use only the numbers in the material.
"""


def _material(
    decision: Decision,
    analysis: Analysis,
    critique: Critique | None,
    spec: DesignSpec | None,
) -> dict[str, object]:
    return {
        "decision": str(decision),
        "experiment_id": analysis.request.experiment_id,
        "question": analysis.request.question,
        "analysis": analysis.summary(),
        "design": None if spec is None else spec.summary(),
        "issues": [] if critique is None else [i.feedback() for i in critique.issues],
        "fixes": [] if critique is None else [i.fix for i in critique.issues if i.fix],
    }


class ReporterAgent:
    """Writes the decision memo with an LLM."""

    name = AgentName.REPORTER

    def __init__(
        self, llm: LLMClient, *, max_format_retries: int = 2, trace: Trace | None = None
    ) -> None:
        self.llm = llm
        self.max_format_retries = max_format_retries
        self.trace = trace

    def run(
        self,
        analysis: Analysis,
        *,
        review: ReviewResult | None = None,
        spec: DesignSpec | None = None,
        dataset: Dataset | None = None,
    ) -> DecisionMemo:
        """Write the memo for the final analysis (and its review, if there was one).

        Raises:
            ReporterError: if no usable draft arrives within the retries.
        """
        critique = None if review is None else review.final_critique
        decision = review.decision if review is not None else final_decision(analysis, None)
        material = _material(decision, analysis, critique, spec)
        prompt = (
            "Write the memo from this material.\n\nMaterial:\n```json\n"
            f"{json.dumps(material, indent=2)}\n```\n\n"
            f"{schema_instructions(MemoDraft)}"
        )
        messages = [Message.user(prompt)]
        usage = Usage()
        draft: MemoDraft | None = None
        error = ""
        for _ in range(self.max_format_retries + 1):
            loop = run_tool_loop(
                self.llm,
                messages,
                system=SYSTEM_PROMPT,
                max_steps=1,
                trace=self.trace,
                agent=str(self.name),
            )
            usage += loop.usage
            try:
                draft = parse_model(loop.final_text, MemoDraft)
                break
            except StructuredOutputError as exc:
                error = str(exc)
                messages = [
                    *loop.messages,
                    Message.user(f"Your answer couldn't be used: {exc}. Reply with JSON only."),
                ]
        if draft is None:
            raise ReporterError(f"no usable memo draft: {error}")

        blocking = [] if critique is None else [
            i for i in critique.issues if i.severity is Severity.BLOCKING and i.fix
        ]
        fixes = [i.fix for i in blocking]
        steps = list(dict.fromkeys([*fixes, *draft.next_steps]))
        filled = list(analysis.filled_in)
        if spec is not None:
            filled += [f"planner:{f}" for f in spec.filled_in]
        if dataset is not None:
            filled += [f"data:{f}" for f in dataset.filled_in]
        return DecisionMemo(
            experiment_id=analysis.request.experiment_id,
            question=analysis.request.question,
            decision=decision,
            recommendation=analysis.recommendation,
            headline=draft.headline,
            summary=draft.summary,
            primary=analysis.primary,
            guardrails=analysis.guardrails,
            issues=() if critique is None else critique.issues,
            next_steps=tuple(steps),
            design=None if spec is None else spec.summary(),
            data=None if dataset is None else dataset.summary(),
            review_rounds=0 if review is None else len(review.critiques),
            filled_in=tuple(filled),
            usage=usage,
        )


__all__ = [
    "DECISION_LABELS",
    "SYSTEM_PROMPT",
    "DecisionMemo",
    "MemoDraft",
    "ReporterAgent",
    "ReporterError",
]
