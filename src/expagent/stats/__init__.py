"""Statistics toolkit: deterministic, typed and unit-tested A/B test methods.

The agents decide *which* analysis to run; the functions here do the maths (D-002).
Every test returns a :class:`TestResult` with the effect, its interval and a p-value.
CUPED returns a :class:`CUPEDResult` with the adjusted and unadjusted tests.
Design checks (power, sample size, MDE, SRM and A/A simulation), group-sequential
designs and multiple-comparison corrections return their own typed results so the
Planner and Critic can quote them directly.
"""

from expagent.stats.aa import (
    AASimulationResult,
    rerandomization_aa,
    simulate_aa,
    summarise_p_values,
)
from expagent.stats.continuous import welch_df, welch_ttest, welch_ttest_from_stats
from expagent.stats.cuped import (
    CUPEDResult,
    cuped_adjust,
    cuped_from_sessions,
    cuped_planning_sd,
    cuped_theta,
    cuped_ttest,
)
from expagent.stats.multiplicity import (
    CorrectionMethod,
    MultipleTestingResult,
    adjust_p_values,
    benjamini_hochberg,
    bonferroni,
    holm,
)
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
    UnitMoments,
    delta_method_ratio_test,
    delta_method_ratio_test_from_moments,
    ratio_estimate,
    ratio_estimate_from_moments,
    ratio_test_from_sessions,
    unit_totals,
)
from expagent.stats.result import Alternative, TestKind, TestResult
from expagent.stats.sequential import (
    GroupSequentialDesign,
    SequentialDecision,
    SequentialLook,
    SequentialStatus,
    SpendingFunction,
    alpha_spent,
    boundary_crossing_probabilities,
    group_sequential_design,
    inflation_factor,
    sequential_power,
    sequential_test,
    z_statistic,
)
from expagent.stats.srm import SRM_THRESHOLD, SRMResult, srm_check, srm_check_from_assignments
from expagent.stats.trend import (
    NOVELTY_ALPHA,
    DailyLift,
    LiftTrend,
    daily_lift,
    lift_trend,
    lift_trend_from_moments,
)

__all__ = [
    "NOVELTY_ALPHA",
    "SRM_THRESHOLD",
    "AASimulationResult",
    "Alternative",
    "CUPEDResult",
    "CorrectionMethod",
    "DailyLift",
    "GroupSequentialDesign",
    "LiftTrend",
    "MetricType",
    "MultipleTestingResult",
    "PowerAnalysis",
    "RatioEstimate",
    "SRMResult",
    "SequentialDecision",
    "SequentialLook",
    "SequentialStatus",
    "SpendingFunction",
    "TestKind",
    "TestResult",
    "UnitMoments",
    "adjust_p_values",
    "alpha_spent",
    "benjamini_hochberg",
    "bonferroni",
    "boundary_crossing_probabilities",
    "cuped_adjust",
    "cuped_from_sessions",
    "cuped_planning_sd",
    "cuped_theta",
    "cuped_ttest",
    "daily_lift",
    "delta_method_ratio_test",
    "delta_method_ratio_test_from_moments",
    "group_sequential_design",
    "holm",
    "inflation_factor",
    "lift_trend",
    "lift_trend_from_moments",
    "mde_means",
    "mde_proportions",
    "power_means",
    "power_proportions",
    "ratio_estimate",
    "ratio_estimate_from_moments",
    "ratio_test_from_sessions",
    "rerandomization_aa",
    "sample_size_means",
    "sample_size_proportions",
    "sequential_power",
    "sequential_test",
    "simulate_aa",
    "srm_check",
    "srm_check_from_assignments",
    "summarise_p_values",
    "two_proportion_ztest",
    "unit_totals",
    "welch_df",
    "welch_ttest",
    "welch_ttest_from_stats",
    "z_statistic",
]
