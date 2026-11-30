"""Descriptive per-arm summaries of simulated sessions.

These are plain means and their ratio, used to sanity-check the simulator against its
ground truth. Inference (standard errors, tests, CIs) belongs to the stats toolkit.
"""

from __future__ import annotations

import pandas as pd

from expagent.simulator.assignment import Variant
from expagent.simulator.config import Metric


def variant_summary(sessions: pd.DataFrame) -> pd.DataFrame:
    """Per-arm session counts and metric means.

    ``ride_requested`` and ``ride_completed`` are per-session rates. ``fare`` and
    ``wait_time`` are means over completed rides (NaNs are skipped). The index holds the
    variants present in the data.
    """
    grouped = sessions.groupby("variant", observed=True)
    out = grouped[[m.value for m in Metric]].mean()
    out.insert(0, "n_sessions", grouped.size())
    out.insert(1, "n_completed", grouped["ride_completed"].sum().astype("int64"))
    return out


def realised_lifts(sessions: pd.DataFrame) -> dict[Metric, float]:
    """Realised relative lift ``mean_treatment / mean_control - 1`` for every metric."""
    summary = variant_summary(sessions)
    missing = {Variant.CONTROL, Variant.TREATMENT} - set(summary.index)
    if missing:
        raise ValueError(f"no sessions in arm(s): {sorted(missing)}")
    treatment, control = summary.loc[Variant.TREATMENT], summary.loc[Variant.CONTROL]
    return {m: float(treatment[m.value] / control[m.value] - 1.0) for m in Metric}
