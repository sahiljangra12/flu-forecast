"""Blend the three models and set the width of the forecast range, using past forecasts.

Two things are learned, separately for each forecast horizon:

  weights    how much each model counts (they sum to 1; no model drops below MIN_WEIGHT).
             Learned from every scored forecast of earlier seasons (`learn_weights`).
  spread     one number that widens (or narrows) the range around the median.
             Chosen afresh every week (`choose_spread`).

    blended    = sum of weights x model quantiles                (on the log(1 + count) scale)
    calibrated = median + spread x (blended - median)

How the spread is chosen. The right width is not the same all year: in a steady autumn the raw
ranges are too wide, in a December surge they are too narrow, and one fixed factor learned from
past seasons was wrong for the first two months of 2026-27 (it widened ranges that were already
too wide). So each week the spread is the value that would have scored best on

  - this season's forecasts that can already be scored, recent weeks counting more
    (their weight halves every HALF_LIFE weeks), and
  - past seasons' forecasts from the same time of year (within WINDOW weeks), counted as
    PRIOR_WEEKS weeks of evidence.

Early in a season the past seasons decide; as the season goes on, its own record takes over.
The score is the weighted interval score on the log scale, which is what the CDC ranks models by.

Everything here uses only forecasts whose answers were already known at the time, so a replay
of past seasons (`walk_forward`) is an honest test of it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HORIZONS, QUANTILES
from .data import season_id, season_week
from .scoring import wis

MODELS = ("bayes", "gbm", "nn")
MIN_WEIGHT = 0.10
LOG_SPREADS = np.linspace(-0.6, 0.8, 29)   # candidate spreads, x0.55 to x2.2
PRIOR_WEEKS = 4.0
HALF_LIFE = 12.0
WINDOW = 4
_MED = int(np.searchsorted(QUANTILES, 0.5))


# ---------------------------------------------------------------- tables <-> arrays
def to_cube(fc: pd.DataFrame, dates: pd.DatetimeIndex, locations: list[str]) -> np.ndarray:
    """Long forecasts (reference_date, location, horizon, quantile, value) as
    [dates, locations, horizons, quantiles]; NaN where missing."""
    d = fc[fc["reference_date"].isin(dates) & fc["location"].isin(locations)]
    out = np.full((len(dates), len(locations), len(HORIZONS), len(QUANTILES)), np.nan)
    di, li = {x: i for i, x in enumerate(dates)}, {x: i for i, x in enumerate(locations)}
    qi = np.searchsorted(QUANTILES, d["quantile"].to_numpy(float).round(3))
    out[d["reference_date"].map(di).to_numpy(), d["location"].map(li).to_numpy(), d["horizon"].to_numpy(int), qi] = d["value"].to_numpy(float)
    return np.sort(out, axis=-1)


def from_cube(cube: np.ndarray, model: str, dates: pd.DatetimeIndex, locations: list[str]) -> pd.DataFrame:
    D, S, H, K = cube.shape
    d, s, h, k = np.meshgrid(np.arange(D), np.arange(S), np.arange(H), np.arange(K), indexing="ij")
    out = pd.DataFrame({"model": model, "reference_date": dates[d.ravel()], "location": np.array(locations)[s.ravel()],
                        "horizon": np.array(HORIZONS)[h.ravel()], "quantile": QUANTILES[k.ravel()].round(3),
                        "value": cube.ravel()})
    return out.dropna(subset=["value"])


def truth_cube(table: pd.DataFrame, dates: pd.DatetimeIndex, locations: list[str]) -> np.ndarray:
    """What was reported for each forecast target, [dates, locations, horizons], from a table of
    weeks x locations. NaN where the target week is not in the table yet."""
    t = table.reindex(columns=locations)
    return np.stack([t.reindex(dates + pd.Timedelta(days=7 * h)).to_numpy(float) for h in HORIZONS], axis=-1)


# ---------------------------------------------------------------- weights
def _weights(logits: np.ndarray) -> np.ndarray:
    w = np.exp(logits - logits.max())
    return MIN_WEIGHT + (1 - MIN_WEIGHT * len(w)) * w / w.sum()


def equal_weights() -> list[np.ndarray]:
    return [np.full(len(MODELS), 1 / len(MODELS)) for _ in HORIZONS]


def learn_weights(forecasts: dict[str, np.ndarray], truth: np.ndarray, baseline: np.ndarray) -> list[np.ndarray]:
    """Model weights for every horizon.

    forecasts[model]: [dates, locations, horizons, quantiles] counts; truth: [dates, locations,
    horizons], NaN where not scored; baseline: the CDC baseline's forecasts, used only to put
    log-scale and count-scale scores on a common footing. The weights minimise the average of
    the two relative scores; one spread factor is fitted alongside so that a model is not
    preferred just for having wider ranges.
    """
    from scipy.optimize import minimize

    out = []
    for h in range(len(HORIZONS)):
        z = np.stack([np.log1p(np.clip(forecasts[m][:, :, h, :], 0, None)) for m in MODELS])
        t = truth[:, :, h]
        b = baseline[:, :, h, :]
        ok = np.isfinite(t) & np.isfinite(z).all(axis=(0, 3)) & np.isfinite(b).all(axis=2)
        if ok.sum() < 200:
            out.append(equal_weights()[0])
            continue
        z, t, b = z[:, ok, :], t[ok], b[ok]
        lt = np.log1p(t)
        base_log = wis(np.log1p(np.clip(b, 0, None)), lt).mean()
        base_cnt = wis(b, t).mean()

        def loss(p):
            c = np.tensordot(_weights(np.array([0.0, p[0], p[1]])), z, axes=1)
            m = c[:, [_MED]]
            c = m + np.exp(np.clip(p[2], -0.6, 0.8)) * (c - m)
            return 0.5 * wis(c, lt).mean() / base_log + 0.5 * wis(np.expm1(c), t).mean() / base_cnt

        best = minimize(loss, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 6000})
        out.append(_weights(np.array([0.0, best.x[0], best.x[1]])))
    return out


def blend(forecasts: dict[str, np.ndarray], weights: list[np.ndarray]) -> np.ndarray:
    """Weighted average of the models' quantiles on the log(1 + count) scale: [..., horizons, quantiles]."""
    first = forecasts[MODELS[0]]
    out = np.full(first.shape, np.nan)
    for h, w in enumerate(weights):
        z = np.stack([np.log1p(np.clip(forecasts[m][..., h, :], 0, None)) for m in MODELS])
        out[..., h, :] = np.tensordot(np.asarray(w, float), z, axes=1)
    return out


# ---------------------------------------------------------------- spread
def _curves(z: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Mean log-scale WIS over locations for every date, horizon and candidate spread: [dates, horizons, spreads]."""
    D, S, H, K = z.shape
    out = np.full((D, H, len(LOG_SPREADS)), np.nan)
    lt = np.log1p(truth)
    for h in range(H):
        zh = z[:, :, h, :]
        m = zh[..., [_MED]]
        ok = np.isfinite(lt[:, :, h]) & np.isfinite(zh).all(axis=-1)
        n = ok.sum(axis=1)
        for g, ls in enumerate(LOG_SPREADS):
            w = np.zeros((D, S))
            w[ok] = wis((m + np.exp(ls) * (zh - m))[ok], lt[:, :, h][ok])
            out[:, h, g] = np.where(n > 0, w.sum(axis=1) / np.maximum(n, 1), np.nan)
    return out


def choose_spread(z_hist: np.ndarray, truth_hist: np.ndarray, dates_hist: pd.DatetimeIndex, ref) -> np.ndarray:
    """Log spread for each horizon of the forecast made for reference date `ref`.

    z_hist: blended past forecasts on the log scale; truth_hist: what is known *now* about their
    targets (NaN where the target week has not been reported); dates_hist: their reference dates.
    """
    ref = pd.Timestamp(ref)
    out = np.zeros(len(HORIZONS))
    if len(dates_hist) == 0:
        return out
    curves = _curves(z_hist, truth_hist)
    seasons, weeks = np.asarray(season_id(dates_hist)), np.asarray(season_week(dates_hist))
    ref_season = int(season_id(pd.DatetimeIndex([ref]))[0])
    ref_week = int(season_week(pd.DatetimeIndex([ref]))[0])
    age = np.asarray((ref - dates_hist).days, float) / 7.0
    for h in range(len(HORIZONS)):
        scored = np.isfinite(curves[:, h, 0]) & (age > 0)
        past = scored & (seasons < ref_season) & (np.abs(weeks - ref_week) <= WINDOW)
        cur = scored & (seasons == ref_season)
        total = np.zeros(len(LOG_SPREADS))
        if past.any():
            total += PRIOR_WEEKS * curves[past, h, :].mean(axis=0)
        if cur.any():
            total += ((0.5 ** (age[cur] / HALF_LIFE))[:, None] * curves[cur, h, :]).sum(axis=0)
        if past.any() or cur.any():
            out[h] = LOG_SPREADS[int(np.argmin(total))]
    return out


def widen(z: np.ndarray, log_spread: np.ndarray) -> np.ndarray:
    """Apply the spread to blended log-scale quantiles [..., horizons, quantiles]; returns counts."""
    m = z[..., [_MED]]
    s = np.exp(np.asarray(log_spread, float))[:, None]
    return np.sort(np.clip(np.expm1(m + s * (z - m)), 0, None), axis=-1)


# ---------------------------------------------------------------- the two ways it is used
def combine_now(parts: dict[str, np.ndarray], weights: list[np.ndarray], hist: dict[str, np.ndarray],
                truth_hist: np.ndarray, dates_hist: pd.DatetimeIndex, ref) -> tuple[np.ndarray, np.ndarray]:
    """This week's forecast. parts[model]: [locations, horizons, quantiles] counts; hist[model]:
    past forecasts [dates, ...] with their currently known truth. Returns (counts, spreads used)."""
    ls = choose_spread(blend(hist, weights), truth_hist, dates_hist, ref) if len(dates_hist) else np.zeros(len(HORIZONS))
    return widen(blend(parts, weights), ls), np.exp(ls)


def walk_forward(forecasts: dict[str, np.ndarray], dates: pd.DatetimeIndex, truth_final: np.ndarray,
                 baseline: np.ndarray, truth_known) -> tuple[np.ndarray, dict]:
    """Replay: every forecast is blended with weights learned from earlier seasons and a spread
    chosen from forecasts that could already be scored that week.

    truth_known(i) -> [dates, locations, horizons]: the targets as they were known when the
    forecast for dates[i] was made. The first season has no earlier season, so it is the plain
    average. Returns the forecasts and what was used.
    """
    seasons = np.asarray(season_id(dates))
    weights = {}
    for s in sorted(set(seasons.tolist())):
        earlier = seasons < s
        weights[int(s)] = (learn_weights({m: forecasts[m][earlier] for m in MODELS}, truth_final[earlier], baseline[earlier])
                           if earlier.any() else equal_weights())
    out = np.full(forecasts[MODELS[0]].shape, np.nan)
    spreads = np.ones((len(dates), len(HORIZONS)))
    for i, ref in enumerate(dates):
        w = weights[int(seasons[i])]
        z = blend({m: forecasts[m][: i + 1] for m in MODELS}, w)
        ls = choose_spread(z[:i], truth_known(i)[:i], dates[:i], ref) if i else np.zeros(len(HORIZONS))
        out[i] = widen(z[i], ls)
        spreads[i] = np.exp(ls)
    return out, {"weights": weights, "spreads": spreads}


def history(results: Path, locations: list[str], before) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex]:
    """Each model's past forecasts for reference dates before `before`: the stored replay
    (results/forecasts_<model>.parquet) and, for weeks after it, the weekly
    results/submissions/<date>-all-models.csv files."""
    before = pd.Timestamp(before)
    frames = []
    for m in MODELS:
        p = Path(results) / f"forecasts_{m}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            d["model"] = m
            frames.append(d[["model", "reference_date", "location", "horizon", "quantile", "value"]])
    replay = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["model", "reference_date"])
    newest = replay["reference_date"].max() if len(replay) else pd.Timestamp("1900-01-01")
    for f in sorted((Path(results) / "submissions").glob("*-all-models.csv")):
        ref = pd.Timestamp(f.name[:10])
        if ref <= newest:
            continue
        d = pd.read_csv(f, dtype={"location": str})
        d = d[d["model"].isin(MODELS) & (d["target"] == "wk inc flu hosp") & (d["output_type"] == "quantile")]
        d = d.rename(columns={"output_type_id": "quantile"})
        d["reference_date"] = pd.to_datetime(d["reference_date"])
        frames.append(d[["model", "reference_date", "location", "horizon", "quantile", "value"]])
    if not frames:
        return {m: np.zeros((0, len(locations), len(HORIZONS), len(QUANTILES))) for m in MODELS}, pd.DatetimeIndex([])
    fc = pd.concat(frames, ignore_index=True)
    fc["reference_date"] = pd.to_datetime(fc["reference_date"])
    fc = fc[fc["reference_date"] < before]
    counts = fc.groupby("reference_date")["model"].nunique()
    dates = pd.DatetimeIndex(sorted(counts[counts == len(MODELS)].index))
    return {m: to_cube(fc[fc["model"] == m], dates, locations) for m in MODELS}, dates


# ---------------------------------------------------------------- stored weights
def save(weights: list[np.ndarray], path: Path, **info) -> None:
    rows = [{"horizon": h, "weights": {m: round(float(x), 4) for m, x in zip(MODELS, w)}} for h, w in zip(HORIZONS, weights)]
    settings = {"min_weight": MIN_WEIGHT, "prior_weeks": PRIOR_WEEKS, "half_life_weeks": HALF_LIFE, "window_weeks": WINDOW}
    Path(path).write_text(json.dumps({**info, "spread": settings, "horizons": rows}, indent=1) + "\n")


def load(path: Path) -> list[np.ndarray]:
    d = json.loads(Path(path).read_text())
    rows = sorted(d["horizons"], key=lambda r: r["horizon"])
    assert [r["horizon"] for r in rows] == list(HORIZONS), "calibration file does not cover every horizon"
    return [np.array([r["weights"][m] for m in MODELS], float) for r in rows]
