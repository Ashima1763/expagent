"""Typed result of a two-sample A/B comparison.

Every test in the stats toolkit returns a :class:`TestResult`. It is a frozen pydantic
model, so the agents can pass it around, serialise it into messages and quote it in a
decision memo without anyone recomputing (or mis-copying) the numbers.

Conventions used throughout the toolkit:

* The effect is always **treatment minus control** (``absolute_effect``) and
  **treatment / control - 1** (``relative_lift``).
* ``Alternative.GREATER`` means the alternative hypothesis is "treatment > control".
* Confidence intervals match the alternative: two-sided tests get a two-sided interval,
  one-sided tests get a one-sided interval with an infinite end. For the Welch and
  delta-method tests the interval uses the same standard error as the test, so it
  excludes 0 exactly when ``p_value < alpha``. The two-proportion test uses the pooled
  standard error for the test and the unpooled one for the interval (the textbook
  pairing), so the two can disagree for results right at the threshold.
* The relative-lift interval comes from the delta method on the log scale and is
  approximate; it can also disagree with the p-value at the margin. The p-value is the
  authority for significance.
"""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Alternative(StrEnum):
    """Alternative hypothesis, using the same names as :mod:`scipy.stats`."""

    TWO_SIDED = "two-sided"
    GREATER = "greater"  # treatment > control
    LESS = "less"  # treatment < control


class TestKind(StrEnum):
    """Which test produced a result."""

    __test__ = False  # not a pytest test class, despite the name

    WELCH_T = "welch_t"
    TWO_PROPORTION_Z = "two_proportion_z"
    DELTA_METHOD_RATIO_Z = "delta_method_ratio_z"
    CUPED_WELCH_T = "cuped_welch_t"


class TestResult(BaseModel):
    """Outcome of comparing one metric between control and treatment.

    Attributes:
        test: The test that produced this result.
        metric: Optional label of the metric that was tested.
        alternative: The alternative hypothesis.
        alpha: Significance level; the confidence level of both intervals is ``1 - alpha``.
        n_control: Number of independent observations (randomization units) in control.
        n_treatment: Number of independent observations in treatment.
        control_estimate: Control mean, proportion or ratio.
        treatment_estimate: Treatment mean, proportion or ratio.
        absolute_effect: ``treatment_estimate - control_estimate``.
        standard_error: Standard error of ``absolute_effect`` used for the interval.
        statistic: Test statistic (t or z), positive when treatment is higher.
        df: Degrees of freedom for t-tests; ``None`` for z-tests.
        p_value: p-value for ``alternative``.
        ci_lower: Lower end of the interval for ``absolute_effect`` (may be ``-inf``).
        ci_upper: Upper end of the interval for ``absolute_effect`` (may be ``+inf``).
        relative_lift: ``treatment_estimate / control_estimate - 1``, or ``None`` unless
            both estimates are positive.
        relative_ci_lower: Lower end of the log-scale delta-method interval for
            ``relative_lift`` (exactly ``-1`` for one-sided "less" intervals).
        relative_ci_upper: Upper end of that interval (may be ``+inf``).
    """

    __test__ = False  # not a pytest test class, despite the name

    # One-sided intervals have an infinite end. By default pydantic writes inf as JSON
    # null, which can't be read back; "strings" writes "Infinity" (still valid JSON).
    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    test: TestKind
    metric: str | None = None
    alternative: Alternative = Alternative.TWO_SIDED
    alpha: float = Field(gt=0, lt=1)
    n_control: int = Field(ge=1)
    n_treatment: int = Field(ge=1)
    control_estimate: float
    treatment_estimate: float
    absolute_effect: float
    standard_error: float = Field(ge=0)
    statistic: float
    df: float | None = Field(default=None, gt=0)
    p_value: float = Field(ge=0, le=1)
    ci_lower: float
    ci_upper: float
    relative_lift: float | None = None
    relative_ci_lower: float | None = None
    relative_ci_upper: float | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> TestResult:
        if not self.ci_lower <= self.absolute_effect <= self.ci_upper:
            raise ValueError("the confidence interval must contain the point estimate")
        relative = (self.relative_lift, self.relative_ci_lower, self.relative_ci_upper)
        if any(v is None for v in relative) and any(v is not None for v in relative):
            raise ValueError("relative lift and its interval must be given together")
        if self.relative_lift is not None:
            lo, hi = self.relative_ci_lower, self.relative_ci_upper
            assert lo is not None and hi is not None  # narrowed by the check above
            if not lo <= self.relative_lift <= hi:
                raise ValueError("the relative interval must contain the relative lift")
        return self

    @property
    def confidence_level(self) -> float:
        """Confidence level of the intervals, ``1 - alpha``."""
        return 1.0 - self.alpha

    @property
    def significant(self) -> bool:
        """Whether the null hypothesis is rejected at level ``alpha``."""
        return self.p_value < self.alpha

    @property
    def ci(self) -> tuple[float, float]:
        """Interval for the absolute effect as ``(lower, upper)``."""
        return (self.ci_lower, self.ci_upper)

    @property
    def relative_ci(self) -> tuple[float, float] | None:
        """Interval for the relative lift, or ``None`` if the lift is undefined."""
        if self.relative_ci_lower is None or self.relative_ci_upper is None:
            return None
        return (self.relative_ci_lower, self.relative_ci_upper)

    def summary(self) -> str:
        """One-line, human-readable summary, e.g. for a log line or a memo draft."""
        label = self.metric or "metric"
        level = f"{self.confidence_level:.0%}"
        if self.relative_lift is not None and self.relative_ci is not None:
            lo, hi = self.relative_ci
            effect = f"lift {self.relative_lift:+.2%} ({level} CI {_pct(lo)} to {_pct(hi)})"
        else:
            effect = (
                f"diff {self.absolute_effect:+.4g} "
                f"({level} CI {self.ci_lower:+.4g} to {self.ci_upper:+.4g})"
            )
        verdict = "significant" if self.significant else "not significant"
        return (
            f"{label}: {effect}, p = {self.p_value:.3g} "
            f"[{self.test.value}, {self.alternative.value}, {verdict} at alpha = {self.alpha:g}]"
        )


def _pct(x: float) -> str:
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:+.2%}"
