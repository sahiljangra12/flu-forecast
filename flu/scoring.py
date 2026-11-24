"""Forecast scoring: weighted interval score (WIS) and interval coverage."""
import numpy as np
import pandas as pd

from .common import QUANTILES


def wis(q_values: np.ndarray, truth: np.ndarray, quantiles: np.ndarray = QUANTILES) -> np.ndarray:
    """Weighted interval score for forecasts given as quantiles. Lower is better.

    q_values: [n, K] predicted quantiles, truth: [n]. Uses the identity
    WIS = 2 * mean pinball loss over the quantile levels (Bracher et al. 2021).
    """
    y = truth[:, None]
    tau = quantiles[None, :]
    pinball = np.where(y >= q_values, tau * (y - q_values), (1 - tau) * (q_values - y))
    return 2 * pinball.mean(axis=1)


def score_table(fc: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Score a long forecast table.

    fc: columns model, reference_date, location, horizon, quantile, value.
    truth: columns target_end_date, location, truth.
    Returns one row per model/reference_date/location/horizon with WIS on the count scale,
    WIS on the log(1 + count) scale, absolute error of the median and 50%/95% coverage.
    """
    wide = fc.pivot_table(index=["model", "reference_date", "location", "horizon"],
                          columns="quantile", values="value").reset_index()
    wide["target_end_date"] = wide["reference_date"] + pd.to_timedelta(7 * wide["horizon"], unit="D")
    wide = wide.merge(truth, on=["target_end_date", "location"], how="inner").dropna(subset=["truth"])
    qcols = [c for c in wide.columns if isinstance(c, float)]
    q = np.array(sorted(qcols))
    assert len(q) == len(QUANTILES) and np.allclose(q, QUANTILES), "forecast is missing quantile levels"
    v = np.sort(wide[list(q)].to_numpy(float), axis=1)
    y = wide["truth"].to_numpy(float)
    out = wide[["model", "reference_date", "location", "horizon", "target_end_date", "truth"]].copy()
    out["wis"] = wis(v, y, q)
    out["log_wis"] = wis(np.log1p(np.clip(v, 0, None)), np.log1p(y), q)
    col = {round(float(a), 3): i for i, a in enumerate(q)}
    out["abs_err"] = np.abs(v[:, col[0.5]] - y)
    out["cov50"] = (y >= v[:, col[0.25]]) & (y <= v[:, col[0.75]])
    out["cov95"] = (y >= v[:, col[0.025]]) & (y <= v[:, col[0.975]])
    return out
