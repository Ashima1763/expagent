"""Ready-made tools over the warehouse and the stats toolkit.

These wrap code that already exists and is tested (the read-only SQL tool, the metric
catalog, the registered design, the SRM check, the warehouse-side delta-method test, the
daily-lift test and group-sequential boundaries) so an agent can call them by name.
Each tool's arguments are a strict pydantic model (unknown fields are rejected), and
each description says when to use the tool, because that text is all the model sees.

:func:`warehouse_toolkit` returns a :class:`~expagent.agents.tools.ToolRegistry` with
all of them; agents take :meth:`~expagent.agents.tools.ToolRegistry.subset` of it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from expagent.agents.tools import Tool, ToolRegistry
from expagent.stats import (
    Alternative,
    LiftTrend,
    SequentialDecision,
    SRMResult,
    TestResult,
    group_sequential_design,
    lift_trend_from_moments,
    sequential_test,
    srm_check,
)
from expagent.warehouse import (
    DataReport,
    MetricCatalog,
    PowerPlan,
    QueryResult,
    ReadOnlySQLTool,
    RegisteredDesign,
    default_catalog,
    fetch_daily_moments,
    fetch_design,
    metric_test,
    plan_power,
    run_data_checks,
    schema_text,
)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NoArgs(_Args):
    """A tool that takes no arguments."""


class RunSQLArgs(_Args):
    """Arguments of ``run_sql``."""

    sql: str = Field(min_length=1, description="One read-only SELECT (or WITH ... SELECT).")
    max_rows: int = Field(
        default=100, ge=1, le=1_000, description="Most rows to return (aggregate in SQL)."
    )


class ExperimentArgs(_Args):
    """Arguments naming one experiment."""

    experiment_id: str = Field(min_length=1, description="Experiment id, as in experiments.")


_THROUGH_DAY = Field(
    default=None,
    ge=0,
    description="Use only days 0..through_day (an interim read); omit for all data.",
)


class MetricTestArgs(ExperimentArgs):
    """Arguments of ``metric_test``."""

    metric: str = Field(min_length=1, description="Metric name from the metric catalog.")
    alternative: Alternative = Field(
        default=Alternative.TWO_SIDED, description="Alternative hypothesis."
    )
    alpha: float = Field(default=0.05, gt=0, lt=0.5, description="Significance level.")
    through_day: int | None = _THROUGH_DAY


class DailyLiftArgs(ExperimentArgs):
    """Arguments of ``daily_lift``."""

    metric: str = Field(min_length=1, description="Metric name from the metric catalog.")
    early_days: int = Field(
        default=3, ge=1, le=7, description="Days in the early window compared with the rest."
    )
    through_day: int | None = _THROUGH_DAY


class InterimArgs(ExperimentArgs):
    """Arguments of ``interim_check``."""

    metric: str = Field(min_length=1, description="Metric name from the metric catalog.")
    through_day: int = Field(ge=0, description="Last day of data in this interim read.")
    alpha: float = Field(default=0.05, gt=0, lt=0.5, description="Overall significance level.")


class PowerPlanArgs(ExperimentArgs):
    """Arguments of ``power_plan``."""

    metric: str = Field(min_length=1, description="Metric name from the metric catalog.")
    relative_mde: float = Field(
        default=0.03, gt=0, lt=1, description="Smallest relative lift worth detecting."
    )
    alpha: float = Field(default=0.05, gt=0, lt=0.5, description="Significance level.")
    power: float = Field(default=0.8, ge=0.5, lt=1, description="Target power.")


def _require_experiment(sql: ReadOnlySQLTool, experiment_id: str) -> float:
    """The planned treatment share of ``experiment_id``; raises if it isn't loaded."""
    return fetch_design(sql, experiment_id).treatment_share


def run_sql_tool(sql: ReadOnlySQLTool) -> Tool:
    """``run_sql``: a read-only query against the warehouse."""

    def run_sql(args: RunSQLArgs) -> QueryResult:
        limit = min(args.max_rows, sql.guardrails.max_rows)
        return sql.run(args.sql, max_rows=limit)

    return Tool(
        name="run_sql",
        description=(
            "Run one read-only SQL query (SQLite dialect) against the experiment warehouse "
            "and get the rows back as a table. Only SELECT / WITH queries are allowed; "
            "results are capped at max_rows, so aggregate with GROUP BY instead of "
            "fetching raw sessions. Always filter by experiment_id. Call describe_schema "
            "first if you don't know the tables."
        ),
        input_model=RunSQLArgs,
        func=run_sql,
    )


def describe_schema_tool() -> Tool:
    """``describe_schema``: every warehouse table and column with its meaning."""

    def describe_schema(args: NoArgs) -> str:
        return schema_text()

    return Tool(
        name="describe_schema",
        description=(
            "List the warehouse tables and what every column means. Use it before writing "
            "SQL."
        ),
        input_model=NoArgs,
        func=describe_schema,
    )


def list_metrics_tool(catalog: MetricCatalog) -> Tool:
    """``list_metrics``: the metric catalog, one line per metric."""

    def list_metrics(args: NoArgs) -> str:
        return catalog.describe()

    return Tool(
        name="list_metrics",
        description=(
            "List the metrics in the catalog: definition, direction of improvement, and "
            "whether each is a guardrail with its tolerated degradation."
        ),
        input_model=NoArgs,
        func=list_metrics,
    )


def srm_check_tool(sql: ReadOnlySQLTool) -> Tool:
    """``srm_check``: chi-square test of unit counts per arm against the planned split."""

    def check(args: ExperimentArgs) -> SRMResult:
        share = _require_experiment(sql, args.experiment_id)
        frame = sql.query_frame(
            "SELECT variant, COUNT(*) AS n FROM assignments WHERE experiment_id = ? "
            "GROUP BY variant",
            (args.experiment_id,),
        )
        counts = dict(zip(frame["variant"], frame["n"], strict=True))
        return srm_check(
            int(counts.get("control", 0)),
            int(counts.get("treatment", 0)),
            expected_treatment_share=share,
        )

    return Tool(
        name="srm_check",
        description=(
            "Sample ratio mismatch check: compares the number of randomization units in "
            "each arm with the planned split (chi-square test, flagged at p < 0.001). Run "
            "it before trusting any effect estimate; a mismatch means the assignment "
            "pipeline is broken."
        ),
        input_model=ExperimentArgs,
        func=check,
    )


def metric_test_tool(sql: ReadOnlySQLTool, catalog: MetricCatalog) -> Tool:
    """``metric_test``: the delta-method test of one catalog metric in one experiment."""

    def run_test(args: MetricTestArgs) -> TestResult:
        _require_experiment(sql, args.experiment_id)
        return metric_test(
            sql,
            catalog.get(args.metric),
            args.experiment_id,
            alpha=args.alpha,
            alternative=args.alternative,
            max_day=args.through_day,
        )

    return Tool(
        name="metric_test",
        description=(
            "Test one catalog metric for a treatment effect in one experiment. Analyses "
            "at the randomization unit with a delta-method standard error, and returns "
            "both arms' estimates, the absolute and relative effect with confidence "
            "intervals, and the p-value."
        ),
        input_model=MetricTestArgs,
        func=run_test,
    )


def describe_experiment_tool(sql: ReadOnlySQLTool) -> Tool:
    """``describe_experiment``: the registered design and how many days have data."""

    def describe(args: ExperimentArgs) -> RegisteredDesign:
        return fetch_design(sql, args.experiment_id)

    return Tool(
        name="describe_experiment",
        description=(
            "Get an experiment's registered design: hypothesis, randomization unit, planned "
            "split, primary and guardrail metrics, planned length, and how many days of "
            "data exist so far. If fewer days are observed than planned, any read is an "
            "interim read."
        ),
        input_model=ExperimentArgs,
        func=describe,
    )


def daily_lift_tool(sql: ReadOnlySQLTool, catalog: MetricCatalog) -> Tool:
    """``daily_lift``: per-day lifts and the early-vs-late (novelty) test."""

    def run_daily(args: DailyLiftArgs) -> LiftTrend:
        _require_experiment(sql, args.experiment_id)
        daily = fetch_daily_moments(
            sql, catalog.get(args.metric), args.experiment_id, max_day=args.through_day
        )
        return lift_trend_from_moments(daily, early_days=args.early_days)

    return Tool(
        name="daily_lift",
        description=(
            "Compute the treatment lift of a metric on each day and test whether the lift "
            "in the first days differs from the lift afterwards. A FADING LIFT is the "
            "novelty pattern: the pooled estimate overstates the long-run effect, and the "
            "later-days lift is the better guide."
        ),
        input_model=DailyLiftArgs,
        func=run_daily,
    )


def interim_check_tool(sql: ReadOnlySQLTool, catalog: MetricCatalog) -> Tool:
    """``interim_check``: an interim read against O'Brien-Fleming boundaries."""

    def check(args: InterimArgs) -> SequentialDecision:
        design = fetch_design(sql, args.experiment_id)
        fraction = (args.through_day + 1) / design.n_days
        if fraction >= 1:
            raise ValueError(
                f"day {args.through_day} is not before the planned end ({design.n_days} "
                "days); this is a final read, use metric_test"
            )
        boundaries = group_sequential_design([fraction, 1.0], alpha=args.alpha)
        result = metric_test(
            sql,
            catalog.get(args.metric),
            args.experiment_id,
            alpha=args.alpha,
            max_day=args.through_day,
        )
        return sequential_test([result], boundaries)

    return Tool(
        name="interim_check",
        description=(
            "Judge an interim read (before the planned end) correctly: compares the "
            "metric's z statistic on the data so far with an O'Brien-Fleming boundary for "
            "this information fraction. REJECT means the effect is strong enough to stop "
            "early; CONTINUE means keep the test running, whatever the nominal p-value."
        ),
        input_model=InterimArgs,
        func=check,
    )


def power_plan_tool(sql: ReadOnlySQLTool, catalog: MetricCatalog) -> Tool:
    """``power_plan``: units needed for a lift, against units assigned."""

    def plan(args: PowerPlanArgs) -> PowerPlan:
        design = fetch_design(sql, args.experiment_id)
        return plan_power(
            sql,
            catalog.get(args.metric),
            args.experiment_id,
            relative_mde=args.relative_mde,
            alpha=args.alpha,
            power=args.power,
            treatment_share=design.treatment_share,
        )

    return Tool(
        name="power_plan",
        description=(
            "Size the test: how many units each arm needs to detect a relative lift in a "
            "metric with the target power, estimated from pre-period data (or the control "
            "arm when there is no pre-period), compared with the units actually assigned. "
            "UNDERPOWERED means a flat result can't rule out a lift of that size."
        ),
        input_model=PowerPlanArgs,
        func=plan,
    )


def data_checks_tool(sql: ReadOnlySQLTool) -> Tool:
    """``data_checks``: arm sizes and data-quality checks for an experiment."""

    def check(args: ExperimentArgs) -> DataReport:
        return run_data_checks(sql, args.experiment_id)

    return Tool(
        name="data_checks",
        description=(
            "Profile an experiment's data (units assigned and active, sessions per arm, "
            "days observed) and run the data-quality checks: sessions match their unit's "
            "assigned arm, every session's unit is assigned, days are in the planned window, "
            "outcomes are consistent, both arms have data."
        ),
        input_model=ExperimentArgs,
        func=check,
    )


def warehouse_toolkit(
    sql: ReadOnlySQLTool,
    catalog: MetricCatalog | None = None,
    *,
    max_output_chars: int | None = None,
) -> ToolRegistry:
    """All warehouse and stats tools in one registry.

    Args:
        sql: A read-only SQL tool on the warehouse (``Warehouse.sql_tool()``). The
            caller owns it and closes it.
        catalog: Metric catalog; the packaged default if omitted.
        max_output_chars: Output cap per tool call; the registry default if omitted.
    """
    catalog = catalog if catalog is not None else default_catalog()
    tools = [
        describe_schema_tool(),
        list_metrics_tool(catalog),
        describe_experiment_tool(sql),
        run_sql_tool(sql),
        srm_check_tool(sql),
        metric_test_tool(sql, catalog),
        daily_lift_tool(sql, catalog),
        interim_check_tool(sql, catalog),
        power_plan_tool(sql, catalog),
        data_checks_tool(sql),
    ]
    if max_output_chars is None:
        return ToolRegistry(tools)
    return ToolRegistry(tools, max_output_chars=max_output_chars)


__all__ = [
    "DailyLiftArgs",
    "ExperimentArgs",
    "InterimArgs",
    "MetricTestArgs",
    "NoArgs",
    "PowerPlanArgs",
    "RunSQLArgs",
    "daily_lift_tool",
    "data_checks_tool",
    "describe_experiment_tool",
    "describe_schema_tool",
    "interim_check_tool",
    "list_metrics_tool",
    "metric_test_tool",
    "power_plan_tool",
    "run_sql_tool",
    "srm_check_tool",
    "warehouse_toolkit",
]
