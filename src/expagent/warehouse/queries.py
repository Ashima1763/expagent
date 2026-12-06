"""SQL for catalog metrics, and the bridge from SQL aggregates to the stats toolkit.

Two queries per metric, both parameterised by ``:experiment_id``:

* :func:`unit_totals_sql`: one row per randomization unit with its numerator and
  denominator totals (what :func:`expagent.stats.unit_totals` computes in pandas).
* :func:`arm_moments_sql`: one row per arm with the sufficient statistics of those
  totals (:class:`expagent.stats.UnitMoments`), so the delta-method test runs on two rows
  instead of one row per unit, well inside the SQL tool's row limit.

Column names come only from validated :class:`MetricDefinition` fields, never from free
text, so the generated SQL can't be injected into.
"""

from __future__ import annotations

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


def _totals_select(metric: MetricDefinition, table: str, *, with_variant: bool) -> str:
    numerator = f"SUM(COALESCE({metric.numerator}, 0))"
    denominator = (
        "COUNT(*)" if metric.counts_sessions else f"SUM(COALESCE({metric.denominator}, 0))"
    )
    keys = "unit_id, variant" if with_variant else "unit_id"
    return (
        f"SELECT {keys}, {numerator} AS numerator, {denominator} AS denominator\n"
        f"FROM {table}\n"
        "WHERE experiment_id = :experiment_id\n"
        f"GROUP BY {keys}"
    )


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


def arm_moments_sql(metric: MetricDefinition) -> str:
    """Per-arm sufficient statistics of the per-unit totals of ``metric``.

    Columns: ``variant``, ``n_units``, ``sum_numerator``, ``sum_denominator``,
    ``sum_numerator_sq``, ``sum_denominator_sq`` and ``sum_cross``, one row per arm.
    """
    units = _totals_select(metric, "sessions", with_variant=True).replace("\n", "\n    ")
    return (
        "WITH units AS (\n"
        f"    {units}\n"
        ")\n"
        "SELECT variant,\n"
        "       COUNT(*) AS n_units,\n"
        "       SUM(numerator) AS sum_numerator,\n"
        "       SUM(denominator) AS sum_denominator,\n"
        "       SUM(numerator * numerator) AS sum_numerator_sq,\n"
        "       SUM(denominator * denominator) AS sum_denominator_sq,\n"
        "       SUM(numerator * denominator) AS sum_cross\n"
        "FROM units\n"
        "GROUP BY variant\n"
        "ORDER BY variant"
    )


def fetch_arm_moments(
    tool: ReadOnlySQLTool, metric: MetricDefinition, experiment_id: str
) -> dict[str, UnitMoments]:
    """Run :func:`arm_moments_sql` and return ``{variant: UnitMoments}``.

    Raises:
        QueryError: if the experiment has no sessions in one of the arms.
    """
    frame = tool.query_frame(arm_moments_sql(metric), {"experiment_id": experiment_id})
    moments = {
        str(row["variant"]): UnitMoments(
            n_units=int(row["n_units"]),
            sum_numerator=float(row["sum_numerator"]),
            sum_denominator=float(row["sum_denominator"]),
            sum_numerator_sq=float(row["sum_numerator_sq"]),
            sum_denominator_sq=float(row["sum_denominator_sq"]),
            sum_cross=float(row["sum_cross"]),
        )
        for _, row in frame.iterrows()
    }
    missing = {"control", "treatment"} - moments.keys()
    if missing:
        raise QueryError(
            f"experiment {experiment_id!r} has no sessions in arm(s) {sorted(missing)}"
        )
    return moments


def metric_test(
    tool: ReadOnlySQLTool,
    metric: MetricDefinition,
    experiment_id: str,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
) -> TestResult:
    """Delta-method test of ``metric`` in one experiment, aggregated in the warehouse.

    Equivalent to :func:`expagent.stats.ratio_test_from_sessions` on the experiment's
    session rows, but only two aggregate rows leave the database.
    """
    moments = fetch_arm_moments(tool, metric, experiment_id)
    return delta_method_ratio_test_from_moments(
        moments["control"],
        moments["treatment"],
        alpha=alpha,
        alternative=alternative,
        metric=metric.name,
    )


__all__ = ["arm_moments_sql", "fetch_arm_moments", "metric_test", "unit_totals_sql"]
