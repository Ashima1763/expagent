"""Welch's two-sample t-test for continuous (or per-unit) metrics."""

from __future__ import annotations

import math

import numpy as np

from expagent.stats._inference import (
    ArrayLike,
    as_sample,
    check_alpha,
    interval,
    p_value,
    relative_lift_interval,
)
from expagent.stats.result import Alternative, TestKind, TestResult


def welch_df(var_control: float, n_control: int, var_treatment: float, n_treatment: int) -> float:
    """Welch–Satterthwaite degrees of freedom for two samples with unequal variances.

    ``df = (v_c/n_c + v_t/n_t)² / ((v_c/n_c)²/(n_c-1) + (v_t/n_t)²/(n_t-1))``
    """
    a = var_control / n_control
    b = var_treatment / n_treatment
    return (a + b) ** 2 / (a**2 / (n_control - 1) + b**2 / (n_treatment - 1))


def welch_ttest_from_stats(
    mean_control: float,
    var_control: float,
    n_control: int,
    mean_treatment: float,
    var_treatment: float,
    n_treatment: int,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
) -> TestResult:
    """Welch's t-test from summary statistics (per-arm mean, sample variance and size).

    This is the form an agent uses after aggregating in SQL. Variances must be *sample*
    variances (``ddof=1``). The interval for the difference uses the t distribution with
    Welch–Satterthwaite degrees of freedom; the relative-lift interval uses the delta
    method (see :func:`~expagent.stats._inference.relative_lift_interval`).

    Raises:
        ValueError: if an arm has fewer than 2 observations, a variance is negative or
            not finite, or both variances are 0 (the test is undefined).
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    for name, n in (("n_control", n_control), ("n_treatment", n_treatment)):
        if int(n) != n or n < 2:
            raise ValueError(f"{name} must be an integer >= 2, got {n}")
    values = (mean_control, var_control, mean_treatment, var_treatment)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("means and variances must be finite")
    if var_control < 0 or var_treatment < 0:
        raise ValueError("variances must be non-negative")

    se_c = math.sqrt(var_control / n_control)
    se_t = math.sqrt(var_treatment / n_treatment)
    se = math.hypot(se_c, se_t)
    if se == 0.0:
        raise ValueError("both arms have zero variance; the t-test is undefined")

    diff = mean_treatment - mean_control
    df = welch_df(var_control, int(n_control), var_treatment, int(n_treatment))
    statistic = diff / se
    lower, upper = interval(diff, se, alpha, alternative, df=df)
    relative = relative_lift_interval(mean_control, mean_treatment, se_c, se_t, alpha, alternative)
    return TestResult(
        test=TestKind.WELCH_T,
        metric=metric,
        alternative=alternative,
        alpha=alpha,
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        control_estimate=float(mean_control),
        treatment_estimate=float(mean_treatment),
        absolute_effect=diff,
        standard_error=se,
        statistic=statistic,
        df=df,
        p_value=p_value(statistic, alternative, df=df),
        ci_lower=lower,
        ci_upper=upper,
        relative_lift=None if relative is None else relative[0],
        relative_ci_lower=None if relative is None else relative[1],
        relative_ci_upper=None if relative is None else relative[2],
    )


def welch_ttest(
    control: ArrayLike,
    treatment: ArrayLike,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
) -> TestResult:
    """Welch's t-test comparing the means of two independent samples.

    Each element should be one independent observation, i.e. one value per
    randomization unit. For session-level metrics in a rider-randomized test, aggregate
    to the rider first or use :func:`~expagent.stats.ratio.delta_method_ratio_test`.

    Matches ``scipy.stats.ttest_ind(treatment, control, equal_var=False)``.

    Raises:
        ValueError: on NaN/inf values, fewer than 2 observations per arm, or zero
            variance in both arms.
    """
    c = as_sample(control, "control", min_size=2)
    t = as_sample(treatment, "treatment", min_size=2)
    return welch_ttest_from_stats(
        float(np.mean(c)),
        float(np.var(c, ddof=1)),
        c.size,
        float(np.mean(t)),
        float(np.var(t, ddof=1)),
        t.size,
        alpha=alpha,
        alternative=alternative,
        metric=metric,
    )
