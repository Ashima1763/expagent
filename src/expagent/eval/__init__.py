"""Evaluation: a generated benchmark with known answers, scoring, and a runner.

* :func:`generate_benchmark` builds about 50 simulated experiments in nine categories,
  each with the decision a careful analyst should reach and the problem it should find.
* :func:`score_case` scores a run on decision accuracy, effect error, CI coverage and
  problem detection; :func:`summarise` and friends aggregate the scores.
* :func:`run_benchmark` runs several systems (pipeline configurations and their models)
  over the same cases.
"""

from expagent.eval.benchmark import (
    DEFAULT_COUNTS,
    EXPECTED_DECISION,
    EXPECTED_PROBLEM,
    BenchmarkCase,
    Category,
    by_category,
    generate_benchmark,
)
from expagent.eval.runner import (
    PRE_PERIOD_DAYS,
    BenchmarkReport,
    System,
    build_benchmark_warehouse,
    default_systems,
    load_cases,
    markdown_table,
    run_benchmark,
    run_system,
)
from expagent.eval.scoring import (
    PROBLEM_CODES,
    CaseScore,
    accuracy_by_category,
    detection_by_problem,
    effect_error_by_category,
    flagged_problems,
    score_case,
    scores_frame,
    summarise,
)

__all__ = [
    "DEFAULT_COUNTS",
    "EXPECTED_DECISION",
    "EXPECTED_PROBLEM",
    "PRE_PERIOD_DAYS",
    "PROBLEM_CODES",
    "BenchmarkCase",
    "BenchmarkReport",
    "CaseScore",
    "Category",
    "System",
    "accuracy_by_category",
    "build_benchmark_warehouse",
    "by_category",
    "default_systems",
    "detection_by_problem",
    "effect_error_by_category",
    "flagged_problems",
    "generate_benchmark",
    "load_cases",
    "markdown_table",
    "run_benchmark",
    "run_system",
    "score_case",
    "scores_frame",
    "summarise",
]
