"""Two-proportion z-test for binary metrics (conversion rates)."""

from __future__ import annotations

import math

from expagent.stats._inference import check_alpha, interval, p_value, relative_lift_interval
from expagent.stats.result import Alternative, TestKind, TestResult


def two_proportion_ztest(
    successes_control: int,
    n_control: int,
    successes_treatment: int,
    n_treatment: int,
    *,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
) -> TestResult:
    """Two-proportion z-test of ``p_treatment - p_control``.

    The **test** uses the pooled standard error, which is the standard error under the
    null hypothesis that both arms share one rate ``p̂ = (x_c + x_t) / (n_c + n_t)``:

        z = (p̂_t - p̂_c) / sqrt(p̂ (1 - p̂) (1/n_c + 1/n_t))

    Its two-sided p-value equals that of Pearson's chi-square test on the 2×2 table
    without continuity correction (``z² = χ²``). The **interval** for the difference uses
    the unpooled (Wald) standard error ``sqrt(p̂_c(1-p̂_c)/n_c + p̂_t(1-p̂_t)/n_t)``, because
    under the alternative the arms have different rates. The relative-lift interval uses
    the delta method with the same per-arm standard errors.

    Observations must be independent, e.g. one binary outcome per randomization unit.
    For per-session rates in a rider-randomized test, use
    :func:`~expagent.stats.ratio.delta_method_ratio_test` instead.

    Raises:
        ValueError: on invalid counts, or when the pooled rate is 0 or 1 (no variation,
            so the test is undefined).
    """
    check_alpha(alpha)
    alternative = Alternative(alternative)
    for label, x, n in (
        ("control", successes_control, n_control),
        ("treatment", successes_treatment, n_treatment),
    ):
        if int(n) != n or n < 1:
            raise ValueError(f"n_{label} must be a positive integer, got {n}")
        if int(x) != x or not 0 <= x <= n:
            raise ValueError(f"successes_{label} must be an integer in [0, n], got {x}")

    p_c = successes_control / n_control
    p_t = successes_treatment / n_treatment
    pooled = (successes_control + successes_treatment) / (n_control + n_treatment)
    if pooled in (0.0, 1.0):
        raise ValueError("every observation has the same outcome; the z-test is undefined")

    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_control + 1.0 / n_treatment))
    se_c = math.sqrt(p_c * (1.0 - p_c) / n_control)
    se_t = math.sqrt(p_t * (1.0 - p_t) / n_treatment)
    se_unpooled = math.hypot(se_c, se_t)

    diff = p_t - p_c
    statistic = diff / se_pooled
    lower, upper = interval(diff, se_unpooled, alpha, alternative)
    relative = relative_lift_interval(p_c, p_t, se_c, se_t, alpha, alternative)
    return TestResult(
        test=TestKind.TWO_PROPORTION_Z,
        metric=metric,
        alternative=alternative,
        alpha=alpha,
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        control_estimate=p_c,
        treatment_estimate=p_t,
        absolute_effect=diff,
        standard_error=se_unpooled,
        statistic=statistic,
        df=None,
        p_value=p_value(statistic, alternative),
        ci_lower=lower,
        ci_upper=upper,
        relative_lift=None if relative is None else relative[0],
        relative_ci_lower=None if relative is None else relative[1],
        relative_ci_upper=None if relative is None else relative[2],
    )
