"""The Data agent: from a design spec to a validated dataset.

The Data agent profiles the experiment's data and runs the data-quality checks
(:func:`~expagent.warehouse.run_data_checks`), may run its own read-only SQL to look
closer, and says whether the data is ready for analysis. It also prepares the SQL that
computes the primary metric's per-arm sufficient statistics, checks that it runs and
returns both arms, and hands it on with the data report, so the analysis query is
visible and reviewable.

The agent never lets the model overrule the checks: a dataset is ``ready`` only if the
model says so *and* every check passed (D-034).
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.handoff import AgentName
from expagent.agents.llm import LLMClient
from expagent.agents.loop import run_tool_loop
from expagent.agents.messages import Message, Usage
from expagent.agents.planner import DesignSpec
from expagent.agents.structured import StructuredOutputError, parse_model, schema_instructions
from expagent.agents.toolkit import warehouse_toolkit
from expagent.agents.tools import ToolOutcome, last_value
from expagent.agents.trace import Trace
from expagent.warehouse import (
    DataReport,
    MetricCatalog,
    QueryError,
    ReadOnlySQLTool,
    arm_moments_sql,
    default_catalog,
    run_data_checks,
)

DATA_TOOLS = ("describe_schema", "data_checks", "run_sql")


class DataAgentError(RuntimeError):
    """The Data agent couldn't produce a usable dataset."""


class DataVerdict(BaseModel):
    """The model's assessment of the data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ready: bool = Field(description="True if the data can be analysed as it is.")
    notes: str = Field(default="", description="What was checked and anything unusual.")


class Dataset(BaseModel):
    """A validated, analysis-ready view of one experiment.

    Attributes:
        experiment_id: The experiment.
        through_day: Last day of data used (interim reads), or ``None`` for all.
        report: Arm sizes and data-quality checks.
        analysis_sql: The primary metric's per-arm moments query (parameters
            ``:experiment_id`` and, for interim reads, ``:max_day``).
        analysis_rows: Arms the analysis query returned when it was test-run.
        ready: The model said the data is usable and every check passed.
        notes: The model's notes.
        filled_in: Steps the agent ran itself because the model didn't.
        usage: Tokens used.
    """

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    through_day: int | None = None
    report: DataReport
    analysis_sql: str
    analysis_rows: tuple[str, ...]
    ready: bool
    notes: str = ""
    filled_in: tuple[str, ...] = ()
    usage: Usage = Field(default_factory=Usage)

    def summary(self) -> str:
        """A few lines for another agent's context or a memo."""
        status = "ready" if self.ready else "NOT READY"
        lines = [f"Dataset {status}: {self.report.summary()}"]
        lines += [f"  - {c.name}: {c.detail}" for c in self.report.failed]
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)


SYSTEM_PROMPT = """\
You are the Data engineer in an experimentation team. Before anyone analyses an
experiment, check that its data can be trusted: run data_checks, look closer with
read-only SQL if something is off, and say whether the data is ready. Never guess:
report what the checks and queries returned.
"""


def _prompt(spec: DesignSpec) -> str:
    body = json.dumps(
        {
            "experiment_id": spec.experiment_id,
            "unit": spec.design.unit,
            "primary_metric": spec.design.primary_metric,
            "guardrail_metrics": list(spec.design.guardrail_metrics),
            "n_days_planned": spec.design.n_days,
            "days_observed": spec.design.days_observed,
        },
        indent=2,
    )
    return (
        f"Validate the data for this experiment.\n\nSpec:\n```json\n{body}\n```\n\n"
        "When you are done, reply with the JSON only.\n\n"
        f"{schema_instructions(DataVerdict)}"
    )


class DataAgent:
    """Runs the Data agent with an LLM and the warehouse tools."""

    name = AgentName.DATA

    def __init__(
        self,
        llm: LLMClient,
        sql: ReadOnlySQLTool,
        catalog: MetricCatalog | None = None,
        *,
        max_steps: int = 8,
        max_format_retries: int = 2,
        trace: Trace | None = None,
    ) -> None:
        self.llm = llm
        self.sql = sql
        self.catalog = catalog if catalog is not None else default_catalog()
        self.max_steps = max_steps
        self.max_format_retries = max_format_retries
        self.trace = trace
        self.registry = warehouse_toolkit(sql, self.catalog).subset(DATA_TOOLS)

    def run(self, spec: DesignSpec) -> Dataset:
        """Validate the data for ``spec``.

        Raises:
            DataAgentError: if no usable verdict arrives within the retries.
        """
        messages = [Message.user(_prompt(spec))]
        outcomes: list[ToolOutcome] = []
        usage = Usage()
        verdict: DataVerdict | None = None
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
                verdict = parse_model(loop.final_text, DataVerdict)
                break
            except StructuredOutputError as exc:
                error = str(exc)
                messages = [
                    *loop.messages,
                    Message.user(f"Your answer couldn't be used: {exc}. Reply with JSON only."),
                ]
        if verdict is None:
            raise DataAgentError(f"no usable data verdict: {error}")

        filled: list[str] = []
        report = last_value(outcomes, "data_checks", DataReport, experiment_id=spec.experiment_id)
        if report is None:
            filled.append("data_checks")
            report = run_data_checks(self.sql, spec.experiment_id)

        through_day = spec.through_day
        sql = arm_moments_sql(
            self.catalog.get(spec.design.primary_metric), through_day=through_day is not None
        )
        params: dict[str, object] = {"experiment_id": spec.experiment_id}
        if through_day is not None:
            params["max_day"] = through_day
        try:
            arms = tuple(str(r[0]) for r in self.sql.run(sql, params).rows)
        except QueryError as exc:  # pragma: no cover - the generated SQL is tested
            raise DataAgentError(f"the analysis query failed: {exc}") from exc
        query_ok = set(arms) == {"control", "treatment"}
        return Dataset(
            experiment_id=spec.experiment_id,
            through_day=through_day,
            report=report,
            analysis_sql=sql,
            analysis_rows=arms,
            ready=verdict.ready and report.passed and query_ok,
            notes=verdict.notes,
            filled_in=tuple(filled),
            usage=usage,
        )


__all__ = ["DATA_TOOLS", "SYSTEM_PROMPT", "DataAgent", "DataAgentError", "DataVerdict", "Dataset"]
