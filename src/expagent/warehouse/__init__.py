"""Data layer: a SQLite warehouse, a metric catalog and a guarded read-only SQL tool.

* :class:`Warehouse` loads simulator output (only what a real warehouse would hold).
* :class:`MetricCatalog` holds typed metric definitions from YAML.
* :class:`ReadOnlySQLTool` runs agent-written SQL with SELECT-only, row-limit and
  timeout guardrails.
* :mod:`~expagent.warehouse.queries` turns catalog metrics into SQL and feeds the
  aggregates to the stats toolkit.
* :func:`fetch_design`, :func:`plan_power` and :func:`run_data_checks` give the Planner
  and the Data agent the registered design, a power plan and data-quality checks.
"""

from expagent.warehouse.catalog import (
    SESSIONS,
    MetricCatalog,
    MetricDefinition,
    default_catalog,
    load_catalog,
)
from expagent.warehouse.design import RegisteredDesign, UnknownExperimentError, fetch_design
from expagent.warehouse.loader import Warehouse, build_warehouse
from expagent.warehouse.planning import PowerPlan, VarianceSource, plan_power
from expagent.warehouse.queries import (
    arm_moments_sql,
    daily_arm_moments_sql,
    fetch_arm_moments,
    fetch_daily_moments,
    fetch_pooled_moments,
    metric_test,
    pooled_moments_sql,
    unit_totals_sql,
)
from expagent.warehouse.schema import TABLES, Column, Table, schema_text
from expagent.warehouse.sql_tool import (
    QueryError,
    QueryResult,
    QueryTimeoutError,
    ReadOnlySQLTool,
    SQLGuardrails,
    SQLToolError,
    UnsafeQueryError,
    check_select,
)
from expagent.warehouse.validation import DataCheck, DataReport, run_data_checks

__all__ = [
    "SESSIONS",
    "TABLES",
    "Column",
    "DataCheck",
    "DataReport",
    "MetricCatalog",
    "MetricDefinition",
    "PowerPlan",
    "QueryError",
    "QueryResult",
    "QueryTimeoutError",
    "ReadOnlySQLTool",
    "RegisteredDesign",
    "SQLGuardrails",
    "SQLToolError",
    "Table",
    "UnknownExperimentError",
    "UnsafeQueryError",
    "VarianceSource",
    "Warehouse",
    "arm_moments_sql",
    "build_warehouse",
    "check_select",
    "daily_arm_moments_sql",
    "default_catalog",
    "fetch_arm_moments",
    "fetch_daily_moments",
    "fetch_design",
    "fetch_pooled_moments",
    "load_catalog",
    "metric_test",
    "plan_power",
    "pooled_moments_sql",
    "run_data_checks",
    "schema_text",
    "unit_totals_sql",
]
