"""CUPED: variance reduction with a pre-experiment covariate.

CUPED (Controlled-experiment Using Pre-Experiment Data; Deng, Xu, Kohavi and Walker,
2013) replaces each unit's outcome ``Y_i`` with

    Y_i' = Y_i - θ (X_i - X̄)

where ``X_i`` is a covariate measured *before* the experiment (typically the same
metric in a pre-period) and ``X̄`` is its mean over all units in both arms. Because
treatment can't affect a pre-period value, ``E[X̄_t - X̄_c] = 0`` under randomization
and the adjusted difference in means estimates the same effect as the raw one. Its
variance is smallest at

    θ = Cov(Y, X) / Var(X),

the slope of ``Y`` on ``X``, where it equals ``Var(Y)(1 - ρ²)`` with ``ρ`` the
correlation between ``Y`` and ``X``. A covariate with ``ρ = 0.5`` cuts the variance
by 25%, which is worth as much as a third more units.

θ is estimated from both arms pooled (D-019). Estimating it from the same data adds a
bias of order ``1/n``, which is negligible at A/B-test sample sizes; the tests check
this by simulation. With ``θ`` fixed at the within-arm (ANCOVA) slope, the CUPED effect
is exactly the treatment coefficient of the regression ``Y ~ 1 + T + X``.

This module handles metrics that are means over randomization units (for example
completed rides per rider over the test). Ratio metrics with CUPED need the delta
method on the adjusted numerator and denominator and are not covered yet.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from expagent.stats._inference import ArrayLike, as_sample
from expagent.stats.continuous import welch_ttest
from expagent.stats.result import Alternative, TestKind, TestResult


class CUPEDResult(BaseModel):
    """A CUPED-adjusted test together with the unadjusted test on the same units.

    Attributes:
        result: The CUPED-adjusted Welch test (``test`` is ``TestKind.CUPED_WELCH_T``).
            Its arm estimates are the adjusted means, ``Ȳ_arm - θ (X̄_arm - X̄)``.
        unadjusted: Welch's test on the raw outcomes of the same units, for comparison.
        theta: The adjustment coefficient that was used.
        correlation: Pearson correlation between outcome and covariate, both arms pooled.
        variance_reduction: ``1 - se_adjusted² / se_unadjusted²``, the share of the
            effect estimate's variance removed by the adjustment. Negative if the
            covariate made things worse (possible with a supplied ``theta``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    result: TestResult
    unadjusted: TestResult
    theta: float
    correlation: float = Field(ge=-1, le=1)
    variance_reduction: float = Field(le=1)

    @property
    def effective_sample_multiplier(self) -> float:
        """How many times more units the unadjusted test would need for the same precision.

        ``1 / (1 - variance_reduction)``; ``inf`` if the variance was removed entirely.
        """
        remaining = 1.0 - self.variance_reduction
        return math.inf if remaining <= 0.0 else 1.0 / remaining

    def summary(self) -> str:
        """The adjusted result's summary plus the variance reduction and θ."""
        return (
            f"{self.result.summary()} | CUPED: variance -{self.variance_reduction:.1%} "
            f"(theta = {self.theta:.4g}, rho = {self.correlation:.3f})"
        )


def cuped_theta(outcome: ArrayLike, covariate: ArrayLike) -> float:
    """Variance-minimising coefficient ``θ = Cov(Y, X) / Var(X)`` (sample moments).

    This is the OLS slope of ``outcome`` on ``covariate``. Pass both arms together.

    Raises:
        ValueError: on mismatched lengths, NaN/inf, fewer than 2 units or a constant
            covariate (θ is undefined).
    """
    y, x = _paired(outcome, covariate)
    var_x = float(np.var(x, ddof=1))
    if var_x == 0.0:
        raise ValueError("the covariate is constant, so theta is undefined")
    return float(np.cov(y, x, ddof=1)[0, 1]) / var_x


def cuped_adjust(
    outcome: ArrayLike,
    covariate: ArrayLike,
    theta: float,
    covariate_mean: float,
) -> NDArray[np.float64]:
    """Adjusted outcomes ``Y - θ (X - covariate_mean)``.

    Use the same ``theta`` and ``covariate_mean`` (the mean over *both* arms) for every
    unit, otherwise the arms are shifted by different amounts and the estimate is biased.
    """
    if not (math.isfinite(theta) and math.isfinite(covariate_mean)):
        raise ValueError("theta and covariate_mean must be finite")
    y, x = _paired(outcome, covariate, min_size=1)
    return y - theta * (x - covariate_mean)


def cuped_ttest(
    outcome_control: ArrayLike,
    covariate_control: ArrayLike,
    outcome_treatment: ArrayLike,
    covariate_treatment: ArrayLike,
    *,
    theta: float | None = None,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
) -> CUPEDResult:
    """Welch's t-test on CUPED-adjusted outcomes, one value per randomization unit.

    Args:
        outcome_control: Per-unit outcomes in control.
        covariate_control: Per-unit pre-period covariate in control (same order).
        outcome_treatment: Per-unit outcomes in treatment.
        covariate_treatment: Per-unit pre-period covariate in treatment.
        theta: Adjustment coefficient. By default it is estimated from both arms pooled
            with :func:`cuped_theta`. ``theta=0`` reproduces the unadjusted test.
        alpha: Significance level.
        alternative: Alternative hypothesis.
        metric: Optional metric label for the results.

    Returns:
        A :class:`CUPEDResult` with the adjusted and unadjusted tests.

    Raises:
        ValueError: on mismatched lengths, NaN/inf, fewer than 2 units per arm, or a
            constant covariate when ``theta`` must be estimated.
    """
    yc, xc = _paired(outcome_control, covariate_control, min_size=2, arm="control")
    yt, xt = _paired(outcome_treatment, covariate_treatment, min_size=2, arm="treatment")
    y_all = np.concatenate([yc, yt])
    x_all = np.concatenate([xc, xt])
    if theta is None:
        theta = cuped_theta(y_all, x_all)
    x_mean = float(np.mean(x_all))

    unadjusted = welch_ttest(yc, yt, alpha=alpha, alternative=alternative, metric=metric)
    adjusted = welch_ttest(
        cuped_adjust(yc, xc, theta, x_mean),
        cuped_adjust(yt, xt, theta, x_mean),
        alpha=alpha,
        alternative=alternative,
        metric=metric,
    ).model_copy(update={"test": TestKind.CUPED_WELCH_T})

    return CUPEDResult(
        result=adjusted,
        unadjusted=unadjusted,
        theta=float(theta),
        correlation=_correlation(y_all, x_all),
        variance_reduction=1.0 - (adjusted.standard_error / unadjusted.standard_error) ** 2,
    )


def cuped_from_sessions(
    sessions: pd.DataFrame,
    pre_sessions: pd.DataFrame,
    column: str,
    *,
    covariate_column: str | None = None,
    theta: float | None = None,
    alpha: float = 0.05,
    alternative: Alternative | str = Alternative.TWO_SIDED,
    metric: str | None = None,
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> CUPEDResult:
    """CUPED test of a per-unit total, straight from experiment and pre-period sessions.

    The outcome is each unit's total of ``column`` during the experiment (NaN counts as
    0, so ``"fare"`` is total fare). The covariate is the unit's total of
    ``covariate_column`` (default: the same column) in ``pre_sessions``. Units with no
    pre-period sessions get a covariate of 0, which is their true pre-period total; units
    with no experiment sessions aren't in the analysis.

    Args:
        sessions: Experiment sessions with ``unit_id`` and ``variant`` columns, such as
            :attr:`expagent.simulator.SimulationResult.sessions`.
        pre_sessions: Pre-period sessions with a ``unit_id`` column, such as the output
            of :func:`expagent.simulator.simulate_pre_period`.
        column: Experiment column summed into the outcome.
        covariate_column: Pre-period column summed into the covariate.
        theta, alpha, alternative: See :func:`cuped_ttest`.
        metric: Metric label; defaults to ``"<column> per unit"``.
        control_label, treatment_label: Arm labels in ``sessions["variant"]``.

    Raises:
        ValueError: if a column is missing, a unit appears in both arms or an arm is empty.
    """
    covariate_column = covariate_column or column
    for frame, name, cols in (
        (sessions, "sessions", {"unit_id", "variant", column}),
        (pre_sessions, "pre_sessions", {"unit_id", covariate_column}),
    ):
        missing = cols - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing column(s): {sorted(missing)}")
    if sessions.groupby("unit_id")["variant"].nunique().gt(1).any():
        raise ValueError("a unit appears in both arms; aggregate by the randomization unit")

    outcome = (
        sessions.assign(_y=sessions[column].astype("float64").fillna(0.0))
        .groupby("unit_id", sort=True)
        .agg(variant=("variant", "first"), y=("_y", "sum"))
    )
    outcome["variant"] = outcome["variant"].astype(str)
    pre_x = pre_sessions[covariate_column].astype("float64").fillna(0.0)
    covariate = pre_x.groupby(pre_sessions["unit_id"]).sum()
    outcome["x"] = covariate.reindex(outcome.index, fill_value=0.0).to_numpy()

    arms: dict[str, pd.DataFrame] = {}
    for label in (control_label, treatment_label):
        rows = outcome[outcome["variant"] == label]
        if rows.empty:
            raise ValueError(f"no units in the {label!r} arm")
        arms[label] = rows
    c, t = arms[control_label], arms[treatment_label]
    return cuped_ttest(
        c["y"].to_numpy(),
        c["x"].to_numpy(),
        t["y"].to_numpy(),
        t["x"].to_numpy(),
        theta=theta,
        alpha=alpha,
        alternative=alternative,
        metric=metric if metric is not None else f"{column} per unit",
    )


def cuped_planning_sd(sd: float, correlation: float) -> float:
    """Per-unit SD to plan a CUPED-analysed test with: ``sd · sqrt(1 - ρ²)``.

    Plug the result into :func:`~expagent.stats.power.sample_size_means` or
    :func:`~expagent.stats.power.mde_means`. ``correlation`` should come from
    historical data (outcome vs the previous period), not from the test itself.
    """
    if not sd >= 0.0 or not math.isfinite(sd):
        raise ValueError(f"sd must be finite and non-negative, got {sd}")
    if not -1.0 <= correlation <= 1.0:
        raise ValueError(f"correlation must be in [-1, 1], got {correlation}")
    return sd * math.sqrt(1.0 - correlation**2)


def _paired(
    outcome: ArrayLike,
    covariate: ArrayLike,
    min_size: int = 2,
    arm: str | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    prefix = f"{arm} " if arm else ""
    y = as_sample(outcome, f"{prefix}outcome", min_size=min_size)
    x = as_sample(covariate, f"{prefix}covariate", min_size=min_size)
    if y.size != x.size:
        raise ValueError(f"{prefix}outcome and covariate differ in length: {y.size} vs {x.size}")
    return y, x


def _correlation(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    """Pearson correlation, or 0 if either variable is constant."""
    sy, sx = float(np.std(y)), float(np.std(x))
    if sy == 0.0 or sx == 0.0:
        return 0.0
    r = float(np.mean((y - y.mean()) * (x - x.mean()))) / (sy * sx)
    return min(1.0, max(-1.0, r))
