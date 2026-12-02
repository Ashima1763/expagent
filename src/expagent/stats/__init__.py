"""Statistics toolkit: deterministic, typed and unit-tested A/B test methods.

The agents decide *which* analysis to run; the functions here do the maths (D-002).
Every test returns a :class:`TestResult` with the effect, its interval and a p-value.
"""

from expagent.stats.continuous import welch_df, welch_ttest, welch_ttest_from_stats
from expagent.stats.proportions import two_proportion_ztest
from expagent.stats.ratio import (
    RatioEstimate,
    delta_method_ratio_test,
    ratio_estimate,
    ratio_test_from_sessions,
    unit_totals,
)
from expagent.stats.result import Alternative, TestKind, TestResult

__all__ = [
    "Alternative",
    "RatioEstimate",
    "TestKind",
    "TestResult",
    "delta_method_ratio_test",
    "ratio_estimate",
    "ratio_test_from_sessions",
    "two_proportion_ztest",
    "unit_totals",
    "welch_df",
    "welch_ttest",
    "welch_ttest_from_stats",
]
