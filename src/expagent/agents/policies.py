"""Deterministic stand-ins for a model: each agent's behaviour written as code.

An agent here talks to an :class:`~expagent.agents.llm.LLMClient`. These classes are
LLM clients that never call a model: they read the request the agent sent (the request
JSON in the prompt, earlier tool calls and their results) and reply with tool calls or
a final JSON answer, following a fixed policy. They make it possible to run every agent,
the whole pipeline and the benchmark offline, deterministically and in CI (D-031).

They are deliberately simple and transparent. What they measure is the plumbing, the
tools and the value of the pipeline's structure (for example, what the Critic adds when
the Analyst is careless), not the judgement of any real model. Results produced with
them must say so.

Like a model, a policy reads tools' *text* output: the verdict on a summary line
("SRM DETECTED", "FADING LIFT", "CONTINUE") and the numbers in the JSON below it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from expagent.agents.messages import LLMRequest, LLMResponse, Role
from expagent.agents.scripted import reply, tool_use
from expagent.agents.structured import StructuredOutputError, extract_json

POLICY_MODEL = "offline-policy"


@dataclass(frozen=True)
class ToolRecord:
    """One tool call seen in a conversation, with its result (if it has one yet)."""

    name: str
    arguments: dict[str, Any]
    output: str | None
    is_error: bool

    @property
    def headline(self) -> str:
        """First line of the output: the tool's one-line verdict."""
        return (self.output or "").split("\n", 1)[0]

    @property
    def data(self) -> dict[str, Any]:
        """The JSON part of the output (empty if there is none)."""
        if not self.output or self.is_error:
            return {}
        try:
            value = extract_json(self.output)
        except StructuredOutputError:
            return {}
        return value if isinstance(value, dict) else {}


def tool_records(request: LLMRequest) -> list[ToolRecord]:
    """Every tool call in the conversation, in order, joined to its result."""
    results = {
        m.tool_call_id: m for m in request.messages if m.role is Role.TOOL and m.tool_call_id
    }
    records = []
    for msg in request.messages:
        for call in msg.tool_calls:
            result = results.get(call.id)
            records.append(
                ToolRecord(
                    name=call.name,
                    arguments=dict(call.arguments),
                    output=None if result is None else result.content,
                    is_error=False if result is None else result.is_error,
                )
            )
    return records


def request_payload(request: LLMRequest) -> dict[str, Any]:
    """The JSON request block in the first user message.

    Raises:
        StructuredOutputError: if the prompt has no JSON object.
    """
    value = extract_json(request.messages[0].content)
    if not isinstance(value, dict):
        raise StructuredOutputError("the prompt's request block is not a JSON object")
    return value


def feedback_codes(payload: Mapping[str, Any]) -> set[str]:
    """Issue codes in a request's Critic feedback (``"CODE: text"`` entries)."""
    return {str(f).split(":", 1)[0].strip().upper() for f in payload.get("feedback", ())}


def _key(name: str, arguments: Mapping[str, Any]) -> str:
    return name + json.dumps(dict(arguments), sort_keys=True)


def next_calls(
    request: LLMRequest, wanted: list[tuple[str, dict[str, Any]]], *, model: str = POLICY_MODEL
) -> LLMResponse | None:
    """A reply calling every wanted tool not called yet, or ``None`` if all were.

    Call ids continue the conversation's count (``call_0``, ``call_1``, ...), so they
    are unique across turns.
    """
    records = tool_records(request)
    done = {_key(r.name, r.arguments) for r in records}
    missing = [(n, a) for n, a in wanted if _key(n, a) not in done]
    if not missing:
        return None
    response = tool_use(*missing)
    calls = tuple(
        c.model_copy(update={"id": f"call_{len(records) + i}"})
        for i, c in enumerate(response.tool_calls)
    )
    return response.model_copy(update={"tool_calls": calls, "model": model})


def finish(answer: Mapping[str, Any], *, model: str = POLICY_MODEL) -> LLMResponse:
    """A final reply carrying ``answer`` as JSON."""
    return reply(json.dumps(dict(answer))).model_copy(update={"model": model})


class AnalystPolicy:
    """The Analyst's behaviour, as code.

    The *naive* policy (``thorough=False``) reads the experiment the way a quick
    dashboard read does: it tests the primary metric and the guardrails and ships a
    significant improvement that doesn't breach a guardrail. It doesn't check SRM,
    novelty or interim boundaries unless the Critic's feedback asks it to, and then it
    does what the feedback says.

    The *thorough* policy also runs the SRM check, the daily-lift test and, on interim
    reads, the boundary check, on its own initiative.
    """

    def __init__(self, *, thorough: bool = False) -> None:
        self.thorough = thorough
        self.model = POLICY_MODEL + ("-thorough-analyst" if thorough else "-naive-analyst")

    def complete(self, request: LLMRequest) -> LLMResponse:
        """The next step: missing tool calls, then the verdict."""
        payload = request_payload(request)
        codes = feedback_codes(payload)
        primary = payload["primary_metric"]
        through_day = payload.get("through_day")
        days = {} if through_day is None else {"through_day": through_day}
        exp = {"experiment_id": payload["experiment_id"]}

        wanted: list[tuple[str, dict[str, Any]]] = [
            ("metric_test", {**exp, "metric": primary, **days})
        ]
        wanted += [
            ("metric_test", {**exp, "metric": g, **days}) for g in payload["guardrail_metrics"]
        ]
        if self.thorough or "SRM" in codes:
            wanted.append(("srm_check", exp))
        if self.thorough or "NOVELTY" in codes:
            wanted.append(("daily_lift", {**exp, "metric": primary, **days}))
        if through_day is not None and (self.thorough or "PEEKING" in codes):
            wanted.append(
                ("interim_check", {**exp, "metric": primary, "through_day": through_day})
            )
        calls = next_calls(request, wanted, model=self.model)
        if calls is not None:
            return calls
        return finish(self._verdict(payload, codes, tool_records(request)), model=self.model)

    def _verdict(
        self, payload: Mapping[str, Any], codes: set[str], records: list[ToolRecord]
    ) -> dict[str, Any]:
        primary = payload["primary_metric"]
        alpha = payload.get("alpha", 0.05)
        better = payload.get("higher_is_better", {})

        def latest(name: str, metric: str | None = None) -> ToolRecord | None:
            for r in reversed(records):
                if r.name == name and not r.is_error and (
                    metric is None or r.arguments.get("metric") == metric
                ):
                    return r
            return None

        def iterate(why: str) -> dict[str, Any]:
            return {"recommendation": "iterate", "rationale": why, "evidence_metrics": [primary]}

        srm = latest("srm_check")
        if srm is not None and srm.headline.startswith("SRM DETECTED"):
            return iterate(f"srm_check: {srm.headline}. The assignment is broken.")
        for code in ("INTERFERENCE", "UNDERPOWERED", "DATA_QUALITY"):
            if code in codes:
                return iterate(f"The Critic raised {code}; the test can't support a decision.")
        trend = latest("daily_lift", primary)
        if trend is not None and trend.headline.startswith("FADING LIFT"):
            return iterate(f"daily_lift: {trend.headline}. Read the post-novelty lift first.")
        interim = latest("interim_check", primary)
        if interim is not None and not interim.headline.startswith("REJECT"):
            return iterate(f"interim_check: {interim.headline}. Keep the test running.")

        for guardrail in payload["guardrail_metrics"]:
            record = latest("metric_test", guardrail)
            data = {} if record is None else record.data
            lift = data.get("relative_lift")
            if lift is None:
                continue
            harm = -lift if better.get(guardrail, True) else lift
            tolerance = payload.get("guardrail_tolerances", {}).get(guardrail, 0.02)
            if data.get("p_value", 1.0) < alpha and harm > tolerance:
                return {
                    "recommendation": "dont_ship",
                    "rationale": (
                        f"Guardrail {guardrail} moved {lift:+.2%} (p = {data['p_value']:.3g}), "
                        f"beyond its {tolerance:.0%} tolerance."
                    ),
                    "evidence_metrics": [primary, guardrail],
                }

        record = latest("metric_test", primary)
        data = {} if record is None else record.data
        lift = data.get("relative_lift") or 0.0
        p = data.get("p_value", 1.0)
        improves = lift > 0 if better.get(primary, True) else lift < 0
        if p < alpha and improves:
            return {
                "recommendation": "ship",
                "rationale": (
                    f"metric_test: {primary} moved {lift:+.2%} (p = {p:.3g}) and no guardrail "
                    "breached its tolerance."
                ),
                "evidence_metrics": [primary],
            }
        return {
            "recommendation": "dont_ship",
            "rationale": (
                f"metric_test: {primary} moved {lift:+.2%} (p = {p:.3g}), not a significant "
                "improvement."
            ),
            "evidence_metrics": [primary],
        }


_MDE = re.compile(
    r"(?:mde|minimum detectable|detect|lift of at least)\D{0,30}?(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


def mde_from_text(text: str, default: float) -> float:
    """A relative MDE stated in a question ("an MDE of 2%"), or ``default``."""
    match = _MDE.search(text)
    if match is None:
        return default
    value = float(match.group(1)) / 100
    return value if 0 < value < 1 else default


_STOPWORDS = frozenset(
    "the and for did does what about with our was were will should can this that from "
    "into have has its are how why who which when ship test experiment".split()
)


def _words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def best_matching_experiment(question: str, listing: str) -> str | None:
    """The experiment in a ``run_sql`` listing (``experiment_id | hypothesis`` rows)
    whose id and hypothesis share the most words with the question."""
    best, best_score = None, 0
    for line in listing.splitlines()[1:]:
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) < 2:
            continue
        score = len(_words(question) & _words(" ".join(parts).replace("_", " ")))
        if score > best_score:
            best, best_score = parts[0], score
    return best


class PlannerPolicy:
    """The Planner's behaviour, as code: find the experiment (from the question's id, or
    by matching the question against the registered hypotheses), read its design, and
    size the primary metric for the MDE the question states or ``default_mde``."""

    def __init__(self, *, default_mde: float = 0.03) -> None:
        self.default_mde = default_mde
        self.model = POLICY_MODEL + "-planner"

    def complete(self, request: LLMRequest) -> LLMResponse:
        """The next step of planning."""
        question = request_payload(request)
        text = str(question.get("text", ""))
        records = tool_records(request)
        exp = question.get("experiment_id")
        if exp is None:
            sql = "SELECT experiment_id, hypothesis FROM experiments ORDER BY experiment_id"
            calls = next_calls(request, [("run_sql", {"sql": sql})], model=self.model)
            if calls is not None:
                return calls
            listing = next(r for r in records if r.name == "run_sql")
            exp = best_matching_experiment(text, listing.output or "")
            if exp is None:
                note = "No registered experiment matches the question."
                return finish({"experiment_id": "unknown", "notes": note}, model=self.model)
        mde = mde_from_text(text, self.default_mde)
        describe = [("describe_experiment", {"experiment_id": exp})]
        calls = next_calls(request, describe, model=self.model)
        if calls is not None:
            return calls
        design = next(r for r in records if r.name == "describe_experiment")
        if design.is_error:
            return finish({"experiment_id": exp, "notes": design.output or ""}, model=self.model)
        plan_args = {
            "experiment_id": exp,
            "metric": design.data["primary_metric"],
            "relative_mde": mde,
        }
        calls = next_calls(request, [("power_plan", plan_args)], model=self.model)
        if calls is not None:
            return calls
        note = f"Sized the primary metric for a {mde:.1%} lift."
        return finish(
            {"experiment_id": exp, "relative_mde": mde, "notes": note}, model=self.model
        )


class DataPolicy:
    """The Data agent's behaviour, as code: run the data checks and report them."""

    def __init__(self) -> None:
        self.model = POLICY_MODEL + "-data"

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run ``data_checks``, then say whether they passed."""
        exp = request_payload(request)["experiment_id"]
        calls = next_calls(request, [("data_checks", {"experiment_id": exp})], model=self.model)
        if calls is not None:
            return calls
        report = next(r for r in tool_records(request) if r.name == "data_checks")
        ready = not report.is_error and report.headline.startswith("Data checks passed")
        note = "All data checks passed." if ready else "Data checks failed; see the report."
        return finish({"ready": ready, "notes": note}, model=self.model)


class ReporterPolicy:
    """The Reporter's behaviour, as code: a templated headline and summary built from
    the material it is given (the decision, the analysis summary and the issues)."""

    def __init__(self) -> None:
        self.model = POLICY_MODEL + "-reporter"

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Write the memo draft."""
        material = request_payload(request)
        decision = material["decision"]
        analysis = str(material.get("analysis", ""))
        lines = analysis.splitlines()
        primary = next((ln for ln in lines if ln.startswith("Primary:")), "")
        rationale = next((ln for ln in lines if ln.startswith("Rationale:")), "")
        issues = [str(i).split(":", 1)[0] for i in material.get("issues", [])]
        if decision == "ship":
            headline = (
                "Ship: the primary metric improved significantly and no guardrail breached."
            )
            steps = ["Roll out gradually and keep monitoring the guardrails."]
        elif decision == "dont_ship":
            if "BREACHED" in analysis or "GUARDRAIL" in issues:
                headline = "Don't ship: a guardrail degraded beyond its tolerance."
            else:
                headline = "Don't ship: the primary metric didn't improve significantly."
            steps = ["Record the result and close the experiment."]
        else:
            reasons = ", ".join(dict.fromkeys(issues)) or "the evidence is not conclusive"
            headline = f"Iterate: the test can't support a decision yet ({reasons})."
            steps = []
        summary = " ".join(part for part in (primary, rationale) if part) or analysis
        return finish(
            {"headline": headline, "summary": summary, "next_steps": steps}, model=self.model
        )


__all__ = [
    "POLICY_MODEL",
    "AnalystPolicy",
    "DataPolicy",
    "PlannerPolicy",
    "ReporterPolicy",
    "ToolRecord",
    "best_matching_experiment",
    "feedback_codes",
    "finish",
    "mde_from_text",
    "next_calls",
    "request_payload",
    "tool_records",
]
