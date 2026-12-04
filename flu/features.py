"""Lag features shared by the gradient-boosting and neural network models.

Everything is on the model scale (fourth root of the weekly rate per 100k). A sample is one
(week, location) pair; its targets are the changes over the next 1 to 4 weeks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import N_STEPS
from .data import season_id, season_week

N_LAGS = 8       # weekly changes of the location's own series
N_US_LAGS = 3    # weekly changes of the national series
N_ED_LAGS = 3    # weekly changes of the location's ED-visit share
ED_NAMES = ([f"ed_change_lag{j}" for j in range(N_ED_LAGS)] + ["us_ed_change_lag0", "us_ed_change_lag1", "ed_level"])


@dataclass
class Samples:
    diffs: np.ndarray      # [n, N_LAGS] most recent first; NaN where history is missing
    us_diffs: np.ndarray   # [n, N_US_LAGS]
    static: np.ndarray     # [n, 6] level, US level, sin, cos, log-population (centred), gap to season peak
    target: np.ndarray     # [n, N_STEPS] change from the current level; NaN if not yet observed
    ed: np.ndarray         # [n, 6] ED-visit share: own changes (3), national changes (2), level; NaN if unknown
    t_index: np.ndarray    # [n] row of the week in the input table
    loc_index: np.ndarray  # [n] column of the location

    def __len__(self) -> int:
        return len(self.t_index)

    def subset(self, keep: np.ndarray) -> "Samples":
        return Samples(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))


STATIC_NAMES = ["level", "us_level", "week_sin", "week_cos", "log_pop", "gap_to_season_peak"]


def build_samples(y: pd.DataFrame, pop: pd.Series, us_index: int, ed: pd.DataFrame | None = None) -> Samples:
    """Build one sample for every (week, location) whose current level is observed.

    `ed` is the ED-visit share on the model scale with the same weeks and locations as `y`
    (missing values allowed); without it the ED inputs are all missing.
    """
    Y = y.to_numpy(float)
    T, S = Y.shape
    E = np.full_like(Y, np.nan) if ed is None else ed.reindex(index=y.index, columns=y.columns).to_numpy(float)
    DE = np.full_like(E, np.nan)
    DE[1:] = E[1:] - E[:-1]
    D = np.full_like(Y, np.nan)
    D[1:] = Y[1:] - Y[:-1]

    def lagged(a: np.ndarray, j: int) -> np.ndarray:
        out = np.full_like(a, np.nan)
        out[j:] = a[: T - j] if j else a
        return out

    diffs = np.stack([lagged(D, j) for j in range(N_LAGS)], axis=-1)                  # [T, S, L]
    us = np.stack([lagged(D[:, [us_index]], j) for j in range(N_US_LAGS)], axis=-1)   # [T, 1, Lu]
    us = np.broadcast_to(us, (T, S, N_US_LAGS))

    week = season_week(y.index)
    ang = 2 * np.pi * week / 52.18
    seas = season_id(y.index)
    peak = np.full_like(Y, np.nan)   # running maximum within the flu season
    for s_id in np.unique(seas):
        rows = np.where(seas == s_id)[0]
        block = np.where(np.isnan(Y[rows]), -np.inf, Y[rows])
        run = np.maximum.accumulate(block, axis=0)
        peak[rows] = np.where(np.isfinite(run), run, np.nan)
    logpop = np.log(pop.to_numpy(float))
    static = np.stack([
        Y,
        np.broadcast_to(Y[:, [us_index]], (T, S)),
        np.broadcast_to(np.sin(ang)[:, None], (T, S)),
        np.broadcast_to(np.cos(ang)[:, None], (T, S)),
        np.broadcast_to((logpop - 15.0)[None, :], (T, S)),
        peak - Y,
    ], axis=-1)

    target = np.full((T, S, N_STEPS), np.nan)
    for k in range(1, N_STEPS + 1):
        target[: T - k, :, k - 1] = Y[k:] - Y[: T - k]

    ed_feats = np.stack([lagged(DE, j) for j in range(N_ED_LAGS)]
                        + [np.broadcast_to(lagged(DE[:, [us_index]], j), (T, S)) for j in range(2)]
                        + [E], axis=-1)

    ti, si = np.where(np.isfinite(Y))
    return Samples(diffs[ti, si], us[ti, si], static[ti, si], target[ti, si], ed_feats[ti, si], ti, si)
