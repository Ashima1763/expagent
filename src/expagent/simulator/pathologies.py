"""Injected pathologies: SRM, novelty decay, rider–driver spillover and weekly seasonality.

Each pathology is a small, pure, vectorised function that the simulation engine applies
at one stage of the generative model:

* **Seasonality** scales the session rate by weekday (demand side, both arms alike).
* **SRM** corrupts the assignment: a buggy service moves some units into the other arm.
* **Novelty** scales the treatment lift by a factor that decays towards 1 over days.
* **Spillover** shifts control outcomes against the treatment effect, in proportion to
  how much of the control session's city-day is treated (shared driver supply).

The configured ``TreatmentEffect`` lifts stay the ground truth throughout: they are the
long-run effect of shipping the treatment to everyone. Novelty and spillover only change
what a naive A/B comparison *measures*, which is exactly what the agents must notice.
"""

from __future__ import annotations

import numpy as np

from expagent.simulator.config import (
    NoveltyConfig,
    SeasonalityConfig,
    SpilloverConfig,
    SRMConfig,
)

# --- seasonality ----------------------------------------------------------------------


def seasonality_multiplier(weekday: np.ndarray, config: SeasonalityConfig) -> np.ndarray:
    """Weekly multiplier on the session rate: ``1 + A cos(2π (weekday - peak) / 7)``.

    The cosine over seven equally spaced weekdays sums to zero, so the multiplier averages
    exactly 1 over any full week and the configured session rate stays the weekly mean.
    Returns ones when seasonality is disabled.
    """
    weekday = np.asarray(weekday)
    if not config.enabled:
        return np.ones(weekday.shape)
    phase = 2.0 * np.pi * (weekday - config.peak_weekday) / 7.0
    return 1.0 + config.weekly_amplitude * np.cos(phase)


# --- novelty --------------------------------------------------------------------------


def novelty_multiplier(day: np.ndarray, config: NoveltyConfig) -> np.ndarray:
    """Factor applied to every treatment lift on ``day`` (days since the experiment began).

    ``1 + (m0 - 1) * 2 ** (-day / half_life)``: the lift is ``m0`` times its true value on
    day 0, halfway back after one half-life, and converges to the true lift. Returns ones
    when novelty is disabled.
    """
    day = np.asarray(day, dtype=float)
    if not config.enabled:
        return np.ones(day.shape)
    decay = np.exp2(-day / config.half_life_days)
    return 1.0 + (config.initial_multiplier - 1.0) * decay


# --- sample ratio mismatch ------------------------------------------------------------


def misassign(
    treated: np.ndarray,
    planned_share: float,
    config: SRMConfig,
    rng: np.random.Generator,
    *,
    exact: bool = False,
) -> np.ndarray:
    """Apply an assignment bug that moves units between arms.

    Units only ever move in one direction, from the arm the bug drains into the arm it
    inflates; all other units keep their correct assignment. That keeps an SRM scenario
    paired with its clean twin (same seed): the two differ only in the moved units.

    Args:
        treated: Correct assignment, ``True`` for treatment.
        planned_share: The intended treatment share the correct assignment was drawn with.
        config: SRM settings. When disabled, ``treated`` is returned unchanged (as a copy).
        rng: Random stream reserved for the bug.
        exact: ``False`` for Bernoulli designs: each unit in the source arm moves
            independently with the probability that makes the expected treatment share
            equal ``config.actual_treatment_share``. ``True`` for cluster designs: exactly
            enough clusters move to reach ``round(actual_share * n)`` treated clusters
            (at least one moves, and both arms keep at least one cluster).

    Returns:
        The corrupted assignment as a new boolean array.
    """
    out = np.array(treated, dtype=bool, copy=True)
    if not config.enabled:
        return out
    actual = config.actual_treatment_share
    if not 0.0 < planned_share < 1.0:
        raise ValueError(f"planned_share must be in (0, 1), got {planned_share}")
    if np.isclose(actual, planned_share):
        raise ValueError("SRM needs actual_treatment_share to differ from planned_share")
    to_treatment = actual > planned_share
    source = ~out if to_treatment else out

    if exact:
        n, n_treated = out.size, int(out.sum())
        target = round(actual * n)
        if target == n_treated:
            target += 1 if to_treatment else -1
        target = min(max(target, 1), n - 1)
        n_move = abs(target - n_treated)
        if n_move == 0:
            raise ValueError(
                f"cannot inject SRM into {n} clusters with {n_treated} treated while keeping "
                "both arms non-empty"
            )
        moved = rng.choice(np.flatnonzero(source), size=n_move, replace=False)
    else:
        if to_treatment:
            p_move = (actual - planned_share) / (1.0 - planned_share)
        else:
            p_move = (planned_share - actual) / planned_share
        # One draw per unit (not per source unit) keeps the stream aligned across designs.
        moved = np.flatnonzero(source & (rng.random(out.size) < p_move))
    out[moved] = to_treatment
    return out


# --- spillover ------------------------------------------------------------------------


def treated_share_by_cell(cell: np.ndarray, treated: np.ndarray, n_cells: int) -> np.ndarray:
    """Share of treated sessions in each session's cell (for example its city-day).

    Returns a per-session array: element ``k`` is the fraction of sessions in
    ``cell[k]`` that are treated. This is the *exposure* of a control session to the
    treatment through supply it shares with treated sessions.
    """
    cell = np.asarray(cell, dtype=np.int64)
    counts = np.bincount(cell, minlength=n_cells)
    n_treated = np.bincount(cell, weights=np.asarray(treated, dtype=float), minlength=n_cells)
    share = np.divide(
        n_treated, counts, out=np.zeros(n_cells, dtype=float), where=counts > 0
    )
    return share[cell]


def spillover_factor(
    lift: np.ndarray | float,
    exposure: np.ndarray,
    treated: np.ndarray,
    config: SpilloverConfig,
) -> np.ndarray:
    """Multiplier on control outcomes caused by interference.

    A control session whose city-day has treated share ``τ`` gets
    ``1 - c * τ * lift``, where ``c`` is ``control_contamination`` and ``lift`` is the
    treatment lift in force that day. Treated sessions get 1. When the treatment raises
    a metric, control drops (treated riders take drivers away), so a naive A/B
    comparison overstates the effect. Under city-day randomization a control session's
    city-day has no treated sessions, so ``τ = 0`` and the factor is exactly 1.
    Returns ones when spillover is disabled.
    """
    treated = np.asarray(treated, dtype=bool)
    if not config.enabled:
        return np.ones(treated.shape)
    contamination = config.control_contamination * np.asarray(exposure) * np.asarray(lift)
    return np.where(treated, 1.0, 1.0 - contamination)


__all__ = [
    "misassign",
    "novelty_multiplier",
    "seasonality_multiplier",
    "spillover_factor",
    "treated_share_by_cell",
]
