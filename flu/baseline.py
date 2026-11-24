"""Baseline: a flat line with uncertainty taken from each location's past week-to-week changes.

This mirrors the idea of CDC's FluSight-baseline: the median forecast is the last observed
count, and the spread comes from a random walk whose steps are resampled from that location's
historical one-week changes (made symmetric so the walk has no drift).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import N_STEPS, QUANTILES
from .data import FluData


def forecast(data: FluData, counts: pd.DataFrame, n_sims: int = 4000, seed: int = 0) -> np.ndarray:
    """Return quantile forecasts [location, step, quantile] on the count scale."""
    rng = np.random.default_rng(seed)
    X = counts.to_numpy(float)
    out = np.zeros((X.shape[1], N_STEPS, len(QUANTILES)))
    for s in range(X.shape[1]):
        x = X[:, s]
        d = np.diff(x)
        d = d[np.isfinite(d)]
        last = x[np.isfinite(x)][-1]
        steps = np.concatenate([d, -d]) if len(d) else np.zeros(1)
        walk = np.cumsum(rng.choice(steps, size=(n_sims, N_STEPS)), axis=1)
        q = np.quantile(walk, QUANTILES, axis=0).T            # [step, quantile]
        q = q - q[:, [len(QUANTILES) // 2]]                   # centre: median equals last value
        out[s] = np.clip(last + q, 0, None)
    return out
