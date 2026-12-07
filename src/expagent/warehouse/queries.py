"""SQL for catalog metrics, and the bridge from SQL aggregates to the stats toolkit.

Queries per metric, all parameterised by ``:experiment_id``:

* :func:`unit_totals_sql`: one row per randomization unit with its numerator and
  denominator totals (what :func:`expagent.stats.unit_totals` computes in pandas).
* :func:`arm_moments_sql`: one row per arm with the sufficient statistics of those
  totals (:class:`expagent.stats.UnitMoments`), so the delta-method test runs on two rows
  instead of one row per unit, well inside the SQL tool's row limit.
* :func:`daily_arm_moments_sql`: the same statistics for each day and arm, with a unit's
  totals taken over that day's sessions only, for daily-lift (novelty) checks.

The arm-level queries can stop at a given day (``through_day``, an ``AND day <=
:max_day`` filter), which is how an interim read sees only the data available so far.

Column names come only from validated :class:`MetricDefinition` fields, never from free
text, so the generated SQL can't be injected into.
"""

from __future__ import annotations

import pandas as pd

from expagent.stats import (
    Alternative,
    TestResult,
    UnitMoments,
    delta_method_ratio_test_from_moments,
)
from expagent.warehouse.catalog import MetricDefinition
from expagent.warehouse.sql_tool import QueryError, ReadOnlySQLTool

_SESSION_TABLES = ("sessions", "pre_period_sessions")


def _check_table(table: str) -> None:
    if table not in _SESSION_TABLES:
        raise ValueError(f"table must be one of {_SESSION_TABLES}, got {table!r}")


def _totals_select(
    metric: MetricDefinition,
    table: str,
    *,
    with_variant: bool,
    by_day: bool = False,
    through_day: bool = False,
) -> str:
    numerator = f"SUM(COALESCE({metric.numerator}, 0))"
    denominator = (
        "COUNT(*)" if metric.counts_sessions else f"SUM(COALESCE({metric.denominator}, 0))"
    )
    keys = "unit_id, variant" if with_variant else "unit_id"
    if by_day:
        keys = f"day, {keys}"
    where = "WHERE experiment_id = :experiment_id"
    if through_day:
        where += " AND day <= :max_day"
    return (
        f"SELECT {keys}, {numerator} AS numerator, {denominator} AS denominator\n"
        f"FROM {table}\n"
        f"{where}\n"
        f"GROUP BY {keys}"
    )


_MOMENT_COLUMNS = (
    "       COUNT(*) AS n_units,\n"
    "       SUM(numerator) AS sum_numerator,\n"
    "       SUM(denominator) AS sum_denominator,\n"
    "       SUM(numerator * numerator) AS sum_numerator_sq,\n"
    "       SUM(denominator * denominator) AS sum_denominator_sq,\n"
    "       SUM(numerator * denominator) AS sum_cross\n"
)


def _moments(row: pd.Series) -> UnitMoments:
    return UnitMoments(
        n_units=int(row["n_units"]),
        sum_numerator=float(row["sum_numerator"]),
        sum_denominator=float(row["sum_denominator"]),
        sum_numerator_sq=float(row["sum_numerator_sq"]),
        sum_denominator_sq=float(row["sum_denominator_sq"]),
        sum_cross=float(row["sum_cross"]),
    )


def _params(experiment_id: str, max_day: int | None) -> dict[str, object]:
    params: dict[str, object] = {"experiment_id": experiment_id}
    if max_day is not None:
        if max_day < 0:
            raise ValueError(f"max_day must be >= 0, got {max_day}")
        params["max_day"] = int(max_day)
    return params


def unit_totals_sql(metric: MetricDefinition, table: str = "sessions") -> str:
    """Per-unit numerator and denominator totals of ``metric``.

    Columns: ``unit_id``, ``variant`` (experiment sessions only), ``numerator`` and
    ``denominator``, ordered by ``unit_id``. Units without sessions don't appear, as in
    :func:`expagent.stats.unit_totals`.

    Args:
        metric: The catalog definition.
        table: ``"sessions"`` or ``"pre_period_sessions"`` (which has no ``variant``).
    """
    _check_table(table)
    select = _totals_select(metric, table, with_variant=table == "sessions")
    return f"{select}\nORDER BY unit_id"


def arm_moments_sql(metric: MetricDefinition, *, through_day: bool = False) -> str:
    """Per-arm sufficient statistics of the per-unit totals of ``metric``.

    Columns: ``variant``, ``n_units``, ``sum_numerator``, ``sum_denominator``,
    ``sum_numerator_sq``, ``sum_denominator_sq`` and ``sum_cross``, one row per arm.

    Args:
        metric: The catalog definition.
        through_day: Add a ``day <= :max_day`` filter (an interim read).
    """
    units = _totals_select(
        metric, "sessions", with_variant=True, through_day=through_day
    ).replace("\n", "\n    ")
    return (
        "WITH units AS (\n"
        f"    {units}\n"
        ")\n"
        "SELECT variant,\n"
        f"{_MOMENT_COLUMNS}"
        "FROM units\n"
        "GROUP BY variant\n"
        "ORDER BY variant"
    )


def pooled_moments_sql(metric: MetricDefinition, table: str = "pre_period_sessions") -> str:
    """Sufficient statistics of the per-unit totals of ``metric`` over all units in
    ``table`` (one row, no split by arm), e.g. for planning from the pre-period."""
    _check_table(table)
    units = _totals_select(metric, table, with_variant=False).replace("\n", "\n    ")
    return f"WITH units AS (\n    {units}\n)\nSELECT\n{_MOMENT_COLUMNS}FROM units"


def fetch_pooled_moments(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    table: str = "pre_period_sessions",
) -> UnitMoments | None:
    """Run :func:`pooled_moments_sql`; ``None`` if the table has no rows for the
    experiment."""
    frame = tool.query_frame(pooled_moments_sql(metric, table), {"experiment_id": experiment_id})
    if frame.empty or int(frame.iloc[0]["n_units"]) == 0:
        return None
    return _moments(frame.iloc[0])


def daily_arm_moments_sql(metric: MetricDefinition, *, through_day: bool = False) -> str:
    """Per-day, per-arm sufficient statistics of each unit's totals on that day.

    Columns: ``day``, ``variant`` and the moment columns of :func:`arm_moments_sql`. A
    unit counts on a day only if it had a session that day.
    """
    units = _totals_select(
        metric, "sessions", with_variant=True, by_day=True, through_day=through_day
    ).replace("\n", "\n    ")
    return (
        "WITH units AS (\n"
        f"    {units}\n"
        ")\n"
        "SELECT day, variant,\n"
        f"{_MOMENT_COLUMNS}"
        "FROM units\n"
        "GROUP BY day, variant\n"
        "ORDER BY day, variant"
    )


def fetch_arm_moments(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    *,
    max_day: int | None = None,
) -> dict[str, UnitMoments]:
    """Run :func:`arm_moments_sql` and return ``{variant: UnitMoments}``.

    Args:
        max_day: Use only sessions up to and including this day (an interim read).

    Raises:
        QueryError: if the experiment has no sessions in one of the arms.
    """
    sql = arm_moments_sql(metric, through_day=max_day is not None)
    frame = tool.query_frame(sql, _params(experiment_id, max_day))
    moments = {str(row["variant"]): _moments(row) for _, row in frame.iterrows()}
    missing = {"control", "treatment"} - moments.keys()
    if missing:
        raise QueryError(
            f"experiment {experiment_id!r} has no sessions in arm(s) {sorted(missing)}"
        )
    return moments


def fetch_daily_moments(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    *,
    max_day: int | None = None,
) -> dict[int, dict[str, UnitMoments]]:
    """Run :func:`daily_arm_moments_sql` and return ``{day: {variant: UnitMoments}}``.

    Days where either arm has no sessions are left out.
    """
    sql = daily_arm_moments_sql(metric, through_day=max_day is not None)
    frame = tool.query_frame(sql, _params(experiment_id, max_day))
    days: dict[int, dict[str, UnitMoments]] = {}
    for _, row in frame.iterrows():
        days.setdefault(int(row["day"]), {})[str(row["variant"])] = _moments(row)
    return {d: arms for d, arms in sorted(days.items()) if len(arms) == 2}


def metric_test(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    max_day: int | None = None,
) -> TestResult:
    """Delta-method test of ``metric`` in one experiment, aggregated in the warehouse.

    Equivalent to :func:`expagent.stats.ratio_test_from_sessions` on the experiment's
    session rows (up to ``max_day`` if given), but only two aggregate rows leave the
    database.
    """
    moments = fetch_arm_moments(tool, metric, experiment_id, max_day=max_day)
    return delta_method_ratio_test_from_moments(
        moments["control"],
        moments["treatment"],
        alpha=alpha,
        alternative=alternative,
        metric=metric.name,
    )


__all__ = [
    "arm_moments_sql",
    "daily_arm_moments_sql",
    "fetch_arm_moments",
    "fetch_daily_moments",
    "fetch_pooled_moments",
    "metric_test",
    "pooled_moments_sql",
    "unit_totals_sql",
]
