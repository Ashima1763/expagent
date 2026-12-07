"""Scoring a pipeline run against a benchmark case's ground truth.

Four measures, as planned in the design doc:

* **Decision accuracy**: the run's decision equals the case's expected decision. A
  failed run counts as wrong.
* **Effect error**: ``|estimated relative lift - true relative lift|`` for the primary
  metric, where the truth is the global effect of shipping (D-011). Biased designs
  (SRM, novelty, spillover) are expected to have large errors; that is the point.
* **CI coverage**: whether the reported 95% interval for the relative lift contains the
  truth.
* **Problem detection**: whether the run flagged the case's problem (SRM, novelty,
  interference, peeking, underpowered), counting both the Critic's blocking issues and
  the Analyst's own checks (an SRM check that failed, a fading daily lift, an interim
  read that didn't cross its boundary). Flagging a problem the case doesn't have is a
  false alarm.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.critic import IssueCode, Severity
from expagent.agents.orchestrator import RunResult
from expagent.eval.benchmark import BenchmarkCase, Category
from expagent.simulator import Decision
from expagent.stats import SequentialStatus

PROBLEM_CODES = (
    IssueCode.DATA_QUALITY,
    IssueCode.SRM,
    IssueCode.PEEKING,
    IssueCode.INTERFERENCE,
    IssueCode.NOVELTY,
    IssueCode.UNDERPOWERED,
)
"""Issue codes that describe a problem with the test itself (not with a decision)."""


class CaseScore(BaseModel):
    """How one system did on one case.

    Attributes:
        system: Name of the system (pipeline configuration and models).
        case_id: The case.
        category: The case's category.
        expected_decision: What a careful analyst should decide.
        decision: What the system decided (``None`` if the run failed).
        true_lift: Ground-truth relative lift of the primary metric.
        estimate: The system's estimate of it (``None`` if it produced none).
        ci_lower: Lower end of the reported 95% interval.
        ci_upper: Upper end.
        expected_problem: The problem the case has, if any.
        flagged: Problem codes the system raised.
        revisions: Times the Critic sent the analysis back.
        model_calls: Model calls across all agents.
        tokens: Tokens across all agents (estimates for offline policies).
        seconds: Wall-clock time of the run.
        error: Why the run failed, if it did.
    """

    model_config = ConfigDict(frozen=True)

    system: str
    case_id: str
    category: Category
    expected_decision: Decision
    decision: Decision | None
    true_lift: float
    estimate: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    expected_problem: str | None = None
    flagged: tuple[str, ...] = ()
    revisions: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    seconds: float = Field(default=0.0, ge=0)
    error: str | None = None

    @property
    def correct(self) -> bool:
        """The decision matches the expected one."""
        return self.decision is not None and self.decision is self.expected_decision

    @property
    def abs_error(self) -> float | None:
        """``|estimate - true_lift|``, if there is an estimate."""
        return None if self.estimate is None else abs(self.estimate - self.true_lift)

    @property
    def covered(self) -> bool | None:
        """The interval contains the true lift (``None`` without an interval)."""
        if self.ci_lower is None or self.ci_upper is None:
            return None
        return self.ci_lower <= self.true_lift <= self.ci_upper

    @property
    def detected(self) -> bool | None:
        """The case's problem was flagged (``None`` for cases without a problem)."""
        return None if self.expected_problem is None else self.expected_problem in self.flagged

    @property
    def false_alarms(self) -> tuple[str, ...]:
        """Problems flagged that the case doesn't have."""
        return tuple(code for code in self.flagged if code != self.expected_problem)


def flagged_problems(result: RunResult) -> tuple[str, ...]:
    """Problem codes a run raised: the Critic's blocking issues and the Analyst's checks."""
    found: dict[str, None] = {}
    for critique in result.critiques:
        for issue in critique.issues:
            if issue.code in PROBLEM_CODES and issue.severity is Severity.BLOCKING:
                found.setdefault(str(issue.code), None)
    for analysis in result.analyses:
        if analysis.srm is not None and analysis.srm.mismatch:
            found.setdefault(str(IssueCode.SRM), None)
        if analysis.trend is not None and analysis.trend.fading:
            found.setdefault(str(IssueCode.NOVELTY), None)
        if analysis.interim is not None and analysis.interim.status is SequentialStatus.CONTINUE:
            found.setdefault(str(IssueCode.PEEKING), None)
    return tuple(found)


def score_case(
    case: BenchmarkCase, result: RunResult, *, system: str, seconds: float = 0.0
) -> CaseScore:
    """Score one run against its case."""
    analysis = result.final_analysis
    estimate = ci = None
    if analysis is not None:
        estimate = analysis.primary.relative_lift
        ci = analysis.primary.relative_ci
    calls = 0 if result.trace is None else len(result.trace.filter(kind="llm_call"))
    return CaseScore(
        system=system,
        case_id=case.case_id,
        category=case.category,
        expected_decision=case.expected_decision,
        decision=result.decision,
        true_lift=case.true_lift,
        estimate=estimate,
        ci_lower=None if ci is None else ci[0],
        ci_upper=None if ci is None else ci[1],
        expected_problem=case.expected_problem,
        flagged=flagged_problems(result),
        revisions=result.revisions,
        model_calls=calls,
        tokens=result.usage.total_tokens,
        seconds=seconds,
        error=result.error,
    )


def scores_frame(scores: Iterable[CaseScore]) -> pd.DataFrame:
    """One row per (system, case) with every score."""
    rows = []
    for s in scores:
        row = s.model_dump(mode="json")
        row.update(
            correct=s.correct,
            abs_error=s.abs_error,
            covered=s.covered,
            detected=s.detected,
            n_false_alarms=len(s.false_alarms),
            flagged=", ".join(s.flagged),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(scores: Sequence[CaseScore]) -> pd.DataFrame:
    """Headline measures per system, in the order systems first appear."""
    frame = scores_frame(scores)
    out = []
    for system in dict.fromkeys(frame["system"]):
        part = frame[frame["system"] == system]
        clean = part[part["expected_problem"].isna()]
        with_problem = part[part["expected_problem"].notna()]
        out.append(
            {
                "system": system,
                "cases": len(part),
                "decision_accuracy": part["correct"].mean(),
                "effect_mae": part["abs_error"].dropna().mean(),
                "ci_coverage": part["covered"].dropna().astype(float).mean(),
                "detection_recall": with_problem["detected"].astype(float).mean(),
                "false_alarm_rate": (clean["n_false_alarms"] > 0).mean(),
                "failures": int(part["decision"].isna().sum()),
                "mean_revisions": part["revisions"].mean(),
                "mean_model_calls": part["model_calls"].mean(),
            }
        )
    return pd.DataFrame(out)


def accuracy_by_category(scores: Sequence[CaseScore]) -> pd.DataFrame:
    """Decision accuracy per category (rows) and system (columns)."""
    frame = scores_frame(scores)
    table = frame.pivot_table(
        index="category", columns="system", values="correct", aggfunc="mean", sort=False
    )
    order = [c.value for c in Category if c.value in table.index]
    systems = list(dict.fromkeys(frame["system"]))
    return table.loc[order, systems]


def detection_by_problem(scores: Sequence[CaseScore]) -> pd.DataFrame:
    """Detection recall per expected problem (rows) and system (columns)."""
    frame = scores_frame(scores)
    frame = frame[frame["expected_problem"].notna()].copy()
    frame["detected"] = frame["detected"].astype(float)
    table = frame.pivot_table(
        index="expected_problem", columns="system", values="detected", aggfunc="mean", sort=False
    )
    systems = list(dict.fromkeys(frame["system"]))
    return table[systems]


def effect_error_by_category(scores: Sequence[CaseScore]) -> pd.DataFrame:
    """Mean absolute effect error per category for one system's scores (they're shared
    across systems that analyse the same data, so one system is enough)."""
    frame = scores_frame(scores)
    first = next(iter(dict.fromkeys(frame["system"])))
    part = frame[frame["system"] == first]
    grouped = part.groupby("category", sort=False).agg(
        mean_true_lift=("true_lift", "mean"),
        mean_estimate=("estimate", "mean"),
        effect_mae=("abs_error", "mean"),
        ci_coverage=("covered", lambda c: c.dropna().astype(float).mean()),
    )
    order = [c.value for c in Category if c.value in grouped.index]
    return grouped.loc[order]


__all__ = [
    "PROBLEM_CODES",
    "CaseScore",
    "accuracy_by_category",
    "detection_by_problem",
    "effect_error_by_category",
    "flagged_problems",
    "score_case",
    "scores_frame",
    "summarise",
]
