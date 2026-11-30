"""Random assignment of experimental units to control or treatment."""

from __future__ import annotations

from enum import StrEnum

import numpy as np


class Variant(StrEnum):
    """Experiment arm."""

    CONTROL = "control"
    TREATMENT = "treatment"


VARIANTS: tuple[str, ...] = (Variant.CONTROL.value, Variant.TREATMENT.value)


def bernoulli_assignment(n_units: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """Assign each unit to treatment independently with probability ``share``.

    This is how hash-based assignment behaves in production: the realised split is
    Binomial(n_units, share), which is the null distribution an SRM check tests against.
    Returns a boolean array where ``True`` means treatment.
    """
    if not 0.0 < share < 1.0:
        raise ValueError(f"share must be in (0, 1), got {share}")
    return rng.random(n_units) < share


def complete_assignment(n_units: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """Assign exactly ``round(share * n_units)`` units to treatment, chosen at random.

    Used for cluster (city-day) designs, where there are few units and a Bernoulli draw
    could leave one arm nearly empty. Both arms always get at least one unit.
    Returns a boolean array where ``True`` means treatment.
    """
    if not 0.0 < share < 1.0:
        raise ValueError(f"share must be in (0, 1), got {share}")
    if n_units < 2:
        raise ValueError("complete randomization needs at least two units")
    n_treated = min(max(round(share * n_units), 1), n_units - 1)
    treated = np.zeros(n_units, dtype=bool)
    treated[rng.choice(n_units, size=n_treated, replace=False)] = True
    return treated
