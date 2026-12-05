"""Multiple-comparison corrections: Bonferroni, Holm and Benjamini–Hochberg.

An experiment readout rarely tests one thing. With a primary metric, a few secondary
metrics, guardrails and segment cuts, the chance that *something* comes up significant
by luck grows quickly: 10 independent tests at alpha 0.05 give at least one false
positive 40% of the time. Two kinds of guarantee are available:

* **Family-wise error rate (FWER)**, the probability of *any* false positive.
  *Bonferroni* tests each hypothesis at ``alpha / m``. *Holm* (1979) is a step-down
  version that is never less powerful and has the same guarantee under any dependence.
  Use these for guardrails and for claims that will be acted on one by one.
* **False discovery rate (FDR)**, the expected share of false positives among the
  rejections. *Benjamini–Hochberg* (1995) rejects the ``k`` smallest p-values, where ``k``
  is the largest ``i`` with ``p_(i) ≤ i · alpha / m``. It controls the FDR for independent
  or positively correlated tests (Benjamini and Yekutieli, 2001), which covers metrics
  from the same experiment, and is much more powerful when many effects are real. Use it
  for exploratory scans such as segment cuts.

Every method returns adjusted p-values (``p_adj ≤ alpha`` exactly when the hypothesis is
rejected), so one table answers the question at any level. The BH adjustment matches
``scipy.stats.false_discovery_control(method="bh")``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from expagent.stats._inference import check_alpha
from expagent.stats.result import TestResult

PValues = Sequence[float | TestResult] | Mapping[str, float | TestResult]


class CorrectionMethod(StrEnum):
    """Multiple-comparison correction."""

    BONFERRONI = "bonferroni"
    HOLM = "holm"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"

    @property
    def controls(self) -> str:
        """The error rate the method controls: ``"FWER"`` or ``"FDR"``."""
        return "FDR" if self is CorrectionMethod.BENJAMINI_HOCHBERG else "FWER"


class MultipleTestingResult(BaseModel):
    """Adjusted p-values and decisions for a family of hypotheses (in input order).

    Attributes:
        method: The correction applied.
        alpha: The FWER or FDR level.
        labels: A label per hypothesis (mapping keys, ``TestResult.metric`` or ``H1..Hm``).
        p_values: The raw p-values.
        adjusted_p_values: Adjusted p-values, each at least the raw one and at most 1.
        rejected: Whether each hypothesis is rejected, i.e. ``adjusted ≤ alpha``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: CorrectionMethod
    alpha: float = Field(gt=0, lt=1)
    labels: tuple[str, ...]
    p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]

    @model_validator(mode="after")
    def _check_lengths(self) -> MultipleTestingResult:
        m = len(self.labels)
        if m == 0:
            raise ValueError("need at least one hypothesis")
        if any(len(v) != m for v in (self.p_values, self.adjusted_p_values, self.rejected)):
            raise ValueError("every field needs one value per hypothesis")
        return self

    @property
    def n_tests(self) -> int:
        """Number of hypotheses in the family."""
        return len(self.labels)

    @property
    def n_rejected(self) -> int:
        """Number of rejected hypotheses."""
        return sum(self.rejected)

    @property
    def rejected_labels(self) -> tuple[str, ...]:
        """Labels of the rejected hypotheses, in input order."""
        return tuple(lbl for lbl, r in zip(self.labels, self.rejected, strict=True) if r)

    def to_frame(self) -> pd.DataFrame:
        """One row per hypothesis: label, raw and adjusted p-value, decision."""
        return pd.DataFrame(
            {
                "label": self.labels,
                "p_value": self.p_values,
                "adjusted_p_value": self.adjusted_p_values,
                "rejected": self.rejected,
            }
        )

    def summary(self) -> str:
        """One-line summary."""
        names = ", ".join(self.rejected_labels) or "none"
        return (
            f"{self.method.value} ({self.method.controls} at {self.alpha:g}): "
            f"{self.n_rejected} of {self.n_tests} rejected ({names})"
        )


def _parse(p_values: PValues) -> tuple[list[str], NDArray[np.float64]]:
    if isinstance(p_values, Mapping):
        items = list(p_values.items())
    else:
        items = [
            (v.metric if isinstance(v, TestResult) and v.metric else f"H{i + 1}", v)
            for i, v in enumerate(p_values)
        ]
    if not items:
        raise ValueError("need at least one p-value")
    labels = [str(label) for label, _ in items]
    raw = np.array(
        [v.p_value if isinstance(v, TestResult) else float(v) for _, v in items],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(raw)) or np.any((raw < 0) | (raw > 1)):
        raise ValueError("p-values must be in [0, 1]")
    return labels, raw


def _adjust(raw: NDArray[np.float64], method: CorrectionMethod) -> NDArray[np.float64]:
    m = raw.size
    if method is CorrectionMethod.BONFERRONI:
        return np.minimum(1.0, raw * m)
    order = np.argsort(raw, kind="stable")
    ranked = raw[order]
    if method is CorrectionMethod.HOLM:
        # Step-down: p_(i) · (m − i + 1), made monotone increasing.
        stepped = np.maximum.accumulate(ranked * (m - np.arange(m)))
    else:
        # Step-up: p_(i) · m / i, made monotone from the largest p-value down.
        stepped = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(1.0, stepped)
    return adjusted


def adjust_p_values(
    p_values: PValues,
    *,
    method: CorrectionMethod | str = CorrectionMethod.HOLM,
    alpha: float = 0.05,
) -> MultipleTestingResult:
    """Apply a multiple-comparison correction to a family of hypotheses.

    Args:
        p_values: Raw p-values or :class:`TestResult` objects, as a sequence or as a
            mapping from label to value. Order is preserved in the result.
        method: Bonferroni, Holm (the default: same guarantee as Bonferroni, never less
            powerful) or Benjamini–Hochberg.
        alpha: FWER level for Bonferroni and Holm, FDR level for Benjamini–Hochberg.

    Raises:
        ValueError: on an empty family or p-values outside ``[0, 1]``.
    """
    check_alpha(alpha)
    method = CorrectionMethod(method)
    labels, raw = _parse(p_values)
    adjusted = _adjust(raw, method)
    return MultipleTestingResult(
        method=method,
        alpha=alpha,
        labels=tuple(labels),
        p_values=tuple(float(p) for p in raw),
        adjusted_p_values=tuple(float(p) for p in adjusted),
        rejected=tuple(bool(p <= alpha) for p in adjusted),
    )


def bonferroni(p_values: PValues, *, alpha: float = 0.05) -> MultipleTestingResult:
    """Bonferroni correction: reject when ``m · p ≤ alpha`` (controls the FWER)."""
    return adjust_p_values(p_values, method=CorrectionMethod.BONFERRONI, alpha=alpha)


def holm(p_values: PValues, *, alpha: float = 0.05) -> MultipleTestingResult:
    """Holm's step-down correction (controls the FWER under any dependence)."""
    return adjust_p_values(p_values, method=CorrectionMethod.HOLM, alpha=alpha)


def benjamini_hochberg(p_values: PValues, *, alpha: float = 0.05) -> MultipleTestingResult:
    """Benjamini–Hochberg step-up procedure (controls the FDR at ``alpha``)."""
    return adjust_p_values(p_values, method=CorrectionMethod.BENJAMINI_HOCHBERG, alpha=alpha)
