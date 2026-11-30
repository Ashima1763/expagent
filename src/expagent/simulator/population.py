"""Riders and drivers: the two sides of the synthetic marketplace.

Each rider has a home city, an *activity* level (how often they open the app) and a
*request propensity* (how likely a session is to turn into a ride request). Each driver
has a home city and a *speed factor* that scales the wait time of the rides they serve.
All multipliers have mean 1, so the configured marketplace rates remain the averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from expagent.simulator.config import MarketplaceConfig

#: Gamma shape of rider activity. Mean 1, variance 1/shape: some riders are heavy users.
ACTIVITY_GAMMA_SHAPE = 2.0
#: Gamma shape of driver speed factors before they are normalised to mean 1 per city.
SPEED_GAMMA_SHAPE = 8.0
#: Dirichlet concentration for city sizes. Higher means cities are more similar in size.
CITY_SIZE_CONCENTRATION = 4.0


def city_weights(config: MarketplaceConfig, rng: np.random.Generator) -> np.ndarray:
    """Share of riders and drivers living in each city (sums to 1)."""
    if config.n_cities == 1:
        return np.ones(1)
    return rng.dirichlet(np.full(config.n_cities, CITY_SIZE_CONCENTRATION))


def generate_riders(
    config: MarketplaceConfig, weights: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate the rider population.

    Returns a DataFrame with one row per rider and columns ``rider_id``, ``city``,
    ``activity`` (mean-1 multiplier on the session rate) and ``request_propensity``
    (mean-1 multiplier on ``base_request_rate``, bounded on ``[1-h, 1+h]``).
    """
    n = config.n_riders
    h = config.rider_heterogeneity
    activity = rng.gamma(ACTIVITY_GAMMA_SHAPE, 1.0 / ACTIVITY_GAMMA_SHAPE, size=n)
    # Symmetric Beta(2, 2) on [0, 1] -> mean-1, bounded multiplier on [1-h, 1+h].
    propensity = 1.0 + h * (2.0 * rng.beta(2.0, 2.0, size=n) - 1.0)
    return pd.DataFrame(
        {
            "rider_id": np.arange(n, dtype=np.int64),
            "city": rng.choice(config.n_cities, size=n, p=weights).astype(np.int64),
            "activity": activity,
            "request_propensity": propensity,
        }
    )


def generate_drivers(
    config: MarketplaceConfig, weights: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate the driver population.

    The first ``n_cities`` drivers are placed one per city so that every city has supply;
    the rest follow ``weights``. Speed factors are normalised to mean exactly 1 within each
    city, so matching a session to a random local driver leaves the expected wait time at
    ``wait_time_mean_min``.
    """
    n, k = config.n_drivers, config.n_cities
    if n < k:
        raise ValueError(f"need at least one driver per city (n_drivers={n} < n_cities={k})")
    city = np.concatenate([np.arange(k), rng.choice(k, size=n - k, p=weights)]).astype(np.int64)
    speed = rng.gamma(SPEED_GAMMA_SHAPE, 1.0 / SPEED_GAMMA_SHAPE, size=n)
    city_mean = np.bincount(city, weights=speed, minlength=k) / np.bincount(city, minlength=k)
    return pd.DataFrame(
        {
            "driver_id": np.arange(n, dtype=np.int64),
            "city": city,
            "speed_factor": speed / city_mean[city],
        }
    )
