"""Statistics toolkit: deterministic, typed and unit-tested A/B test methods.

The agents decide *which* analysis to run; the functions here do the maths (D-002).
Every test returns a :class:`TestResult` with the effect, its interval and a p-value.
Design checks (power, sample size, MDE, SRM and A/A simulation) return their own typed
results so the Planner and Critic can quote them directly.
"""

from expagent.stats.aa import (
    AASimulationResult,
    rerandomization_aa,
    simulate_aa,
    summarise_p_values,
)
from expagent.stats.continuous import welch_df, welch_ttest, welch_ttest_from_stats
from expagent.stats.power import (
    MetricType,
    PowerAnalysis,
    mde_means,
    mde_proportions,
    power_means,
    power_proportions,
    sample_size_means,
    sample_size_proportions,
)
from expagent.stats.proportions import two_proportion_ztest
from expagent.stats.ratio import (
    RatioEstimate,
    delta_method_ratio_test,
    ratio_estimate,
    ratio_test_from_sessions,
    unit_totals,
)
from expagent.stats.result import Alternative, TestKind, TestResult
from expagent.stats.srm import SRM_THRESHOLD, SRMResult, srm_check, srm_check_from_assignments

__all__ = [
    "SRM_THRESHOLD",
    "AASimulationResult",
    "Alternative",
    "MetricType",
    "PowerAnalysis",
    "RatioEstimate",
    "SRMResult",
    "TestKind",
    "TestResult",
    "delta_method_ratio_test",
    "mde_means",
    "mde_proportions",
    "power_means",
    "power_proportions",
    "ratio_estimate",
    "ratio_test_from_sessions",
    "rerandomization_aa",
    "sample_size_means",
    "sample_size_proportions",
    "simulate_aa",
    "srm_check",
    "srm_check_from_assignments",
    "summarise_p_values",
    "two_proportion_ztest",
    "unit_totals",
    "welch_df",
    "welch_ttest",
    "welch_ttest_from_stats",
]
