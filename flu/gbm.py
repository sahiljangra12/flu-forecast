"""Machine learning model: gradient-boosted trees (LightGBM) with a quantile loss.

One model per quantile level. Each is trained on every (week, location, weeks-ahead) example in
the history: the inputs are recent weekly changes, the national trend, time of year, population
and how far the location is below its season peak; the output is the change in the next 1 to 4
weeks. The weeks-ahead number is itself an input, so one model covers all four horizons.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .common import N_STEPS, QUANTILES
from .data import FluData
from .features import ED_NAMES, STATIC_NAMES, N_LAGS, N_US_LAGS, Samples, build_samples

FEATURES = ([f"change_lag{j}" for j in range(N_LAGS)] + [f"us_change_lag{j}" for j in range(N_US_LAGS)]
            + STATIC_NAMES + ["mean_change_4wk"] + ED_NAMES + ["weeks_ahead"])


def _base(s: Samples) -> np.ndarray:
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean4 = np.nanmean(np.where(np.isfinite(s.diffs[:, :4]), s.diffs[:, :4], np.nan), axis=1, keepdims=True)
    return np.hstack([s.diffs, s.us_diffs, s.static, mean4, s.ed])


class GBMModel:
    def __init__(self, data: FluData, n_estimators: int = 200, learning_rate: float = 0.05,
                 num_leaves: int = 15, min_child_samples: int = 40, seed: int = 0):
        self.data = data
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=1, verbose=-1)
        self.models = []
        self.diagnostics = {}

    def fit(self, y: pd.DataFrame, ed: pd.DataFrame | None = None) -> None:
        import lightgbm as lgb
        s = build_samples(y, self.data.pop, self.data.us_index, ed)
        base = _base(s)
        X, t = [], []
        for k in range(N_STEPS):
            ok = np.isfinite(s.target[:, k])
            X.append(np.hstack([base[ok], np.full((ok.sum(), 1), k + 1.0)]))
            t.append(s.target[ok, k])
        X, t = np.vstack(X), np.concatenate(t)
        self.models = [lgb.LGBMRegressor(objective="quantile", alpha=float(q), **self.params).fit(X, t)
                       for q in QUANTILES]
        self.diagnostics = {"train_rows": int(len(t))}

    def forecast(self, y: pd.DataFrame, ed: pd.DataFrame | None = None) -> np.ndarray:
        """Quantile forecasts [location, step, quantile] on the count scale."""
        s = build_samples(y, self.data.pop, self.data.us_index, ed)
        s = s.subset(s.t_index == len(y) - 1)
        base = _base(s)
        S = y.shape[1]
        out = np.full((S, N_STEPS, len(QUANTILES)), np.nan)
        level = s.static[:, 0]
        for k in range(N_STEPS):
            X = np.hstack([base, np.full((len(s), 1), k + 1.0)])
            change = np.sort(np.column_stack([m.predict(X) for m in self.models]), axis=1)
            paths = np.full((len(QUANTILES), S), np.nan)
            paths[:, s.loc_index] = (level[:, None] + change).T
            out[:, k, :] = self.data.to_counts(paths).T
        return out
