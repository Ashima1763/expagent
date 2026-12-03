"""Sample ratio mismatch (SRM) check.

If units were assigned with a treatment share of 50% but the data shows 52%, something
between assignment and logging is broken (a redirect that drops users, a crash in one
arm, a bot filter that behaves differently by variant). The effect estimate can't be
trusted until the cause is found, however good the p-value looks.

The check is Pearson's chi-square goodness-of-fit test of the observed arm counts
against the planned split, with one degree of freedom:

    χ² = (O_c − E_c)² / E_c + (O_t − E_t)² / E_t,   E_t = n · share,  E_c = n − E_t

The counts must be **randomization units** (riders, drivers or city-days), not sessions:
sessions from one unit are correlated, so a session-level check flags SRM far too often.

The default threshold is p < 0.001, the common industry choice (Fabijan et al., 2019,
"Diagnosing Sample Ratio Mismatch in Online Controlled Experiments", KDD). It is strict
because the check runs on every experiment and a false alarm stops a healthy test.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

#: Default p-value threshold below which an SRM is flagged.
SRM_THRESHOLD = 0.001


class SRMResult(BaseModel):
    """Outcome of a sample ratio mismatch check.

    Attributes:
        n_control: Units observed in control.
        n_treatment: Units observed in treatment.
        expected_treatment_share: Planned share of units in treatment.
        observed_treatment_share: ``n_treatment / (n_control + n_treatment)``.
        statistic: Pearson chi-square statistic (1 degree of freedom).
        p_value: p-value of the chi-square test.
        threshold: An SRM is flagged when ``p_value < threshold``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_control: int = Field(ge=0)
    n_treatment: int = Field(ge=0)
    expected_treatment_share: float = Field(gt=0, lt=1)
    observed_treatment_share: float = Field(ge=0, le=1)
    statistic: float = Field(ge=0)
    p_value: float = Field(ge=0, le=1)
    threshold: float = Field(gt=0, lt=1)

    @property
    def n_total(self) -> int:
        """Total units across both arms."""
        return self.n_control + self.n_treatment

    @property
    def mismatch(self) -> bool:
        """Whether the observed split is inconsistent with the planned one."""
        return self.p_value < self.threshold

    def summary(self) -> str:
        """One-line, human-readable summary."""
        verdict = "SRM DETECTED" if self.mismatch else "no SRM"
        return (
            f"{verdict}: {self.n_control:,} control vs {self.n_treatment:,} treatment "
            f"(treatment share {self.observed_treatment_share:.2%}, expected "
            f"{self.expected_treatment_share:.2%}), chi2 = {self.statistic:.3g}, "
            f"p = {self.p_value:.3g} (threshold {self.threshold:g})"
        )


def srm_check(
    n_control: int,
    n_treatment: int,
    *,
    expected_treatment_share: float = 0.5,
    threshold: float = SRM_THRESHOLD,
) -> SRMResult:
    """Chi-square test of observed arm sizes against the planned split.

    Matches ``scipy.stats.chisquare([n_c, n_t], [n (1 - share), n share])``.

    Raises:
        ValueError: on negative or non-integer counts, an empty experiment, or a share
            or threshold outside ``(0, 1)``.
    """
    for name, n in (("n_control", n_control), ("n_treatment", n_treatment)):
        if int(n) != n or n < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {n}")
    if not 0.0 < expected_treatment_share < 1.0:
        raise ValueError(
            f"expected_treatment_share must be in (0, 1), got {expected_treatment_share}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    n = int(n_control) + int(n_treatment)
    if n == 0:
        raise ValueError("no units in either arm")

    expected_t = n * expected_treatment_share
    expected_c = n - expected_t
    statistic = (n_control - expected_c) ** 2 / expected_c
    statistic += (n_treatment - expected_t) ** 2 / expected_t
    return SRMResult(
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        expected_treatment_share=expected_treatment_share,
        observed_treatment_share=n_treatment / n,
        statistic=float(statistic),
        p_value=float(stats.chi2.sf(statistic, df=1)),
        threshold=threshold,
    )


def srm_check_from_assignments(
    assignments: pd.DataFrame,
    *,
    variant_column: str = "variant",
    expected_treatment_share: float = 0.5,
    threshold: float = SRM_THRESHOLD,
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> SRMResult:
    """SRM check on a table with one row per randomization unit.

    ``assignments`` is typically :attr:`expagent.simulator.SimulationResult.assignments`
    or the result of ``SELECT unit_id, variant FROM assignments``.

    Raises:
        ValueError: if the column is missing, a unit appears twice (when a ``unit_id``
            column is present), or there are labels other than the two arms. An unknown
            label is itself a data problem worth surfacing, not something to drop.
    """
    if variant_column not in assignments.columns:
        raise ValueError(f"assignments has no {variant_column!r} column")
    if "unit_id" in assignments.columns and assignments["unit_id"].duplicated().any():
        raise ValueError("assignments has duplicate unit_id rows; expected one row per unit")
    labels = assignments[variant_column].astype(str)
    unknown = sorted(set(labels) - {control_label, treatment_label})
    if unknown:
        raise ValueError(f"unexpected variant label(s): {unknown}")
    n_treatment = int((labels == treatment_label).sum())
    return srm_check(
        len(labels) - n_treatment,
        n_treatment,
        expected_treatment_share=expected_treatment_share,
        threshold=threshold,
    )
