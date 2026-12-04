"""Blend the three models and set the width of the forecast range, using past forecasts.

For each forecast horizon the blend has two things, both learned from scored past forecasts:

  weights    how much each model counts (they sum to 1; no model drops below MIN_WEIGHT)
  spread     one number that widens (or narrows) the range around the median

    blended    = sum of weights x model quantiles                (on the log(1 + count) scale)
    calibrated = median + spread x (blended - median)

They are chosen to minimise the weighted interval score of past forecasts, averaging the
log-scale score (what the CDC ranks models by) and the count-scale score, each relative to the
CDC baseline. Working on the log scale makes the widening proportional, so one number suits
both Wyoming and California.

Two things were tried and left out because they did not hold up from one season to the next: a
correction to the centre of the forecast (the size of the bias changed with the CDC's reporting
schedule, which flu/nowcast.py now tracks directly) and separate widening of the lower and upper
halves.

Honest testing: `expanding()` calibrates every season with parameters learned only from earlier
seasons. The weekly forecast uses parameters learned from every scored season (`fit`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import HORIZONS, QUANTILES
from .scoring import wis

MODELS = ("bayes", "gbm", "nn")
MIN_WEIGHT = 0.10
SPREAD_RANGE = (0.8, 2.0)
_MED = int(np.searchsorted(QUANTILES, 0.5))


def _weights(logits: np.ndarray) -> np.ndarray:
    w = np.exp(logits - logits.max())
    return MIN_WEIGHT + (1 - MIN_WEIGHT * len(w)) * w / w.sum()


def _unpack(p: np.ndarray) -> dict:
    return {"weights": _weights(np.array([0.0, p[0], p[1]])),
            "spread": float(np.clip(np.exp(p[2]), *SPREAD_RANGE))}


def _blend(z: np.ndarray, par: dict) -> np.ndarray:
    """z: [models, n, quantiles] on the log scale -> calibrated [n, quantiles] on the log scale."""
    b = np.tensordot(np.asarray(par["weights"]), z, axes=1)
    m = b[:, [_MED]]
    return m + par["spread"] * (b - m)


def equal_weights() -> list[dict]:
    """The plain average of the three models (of their log-scale quantiles), not widened."""
    return [{"weights": np.full(len(MODELS), 1 / len(MODELS)), "spread": 1.0} for _ in HORIZONS]


def fit(forecasts: dict[str, np.ndarray], truth: np.ndarray, baseline: np.ndarray) -> list[dict]:
    """Learn the blend for every horizon.

    forecasts[model]: [dates, locations, horizons, quantiles] counts; truth: [dates, locations,
    horizons] with NaN where not scored; baseline: the CDC baseline's forecasts, same shape as
    one model, used only to put the two scores on a common footing.
    """
    from scipy.optimize import minimize

    params = []
    for h in range(len(HORIZONS)):
        z = np.stack([np.log1p(np.clip(forecasts[m][:, :, h, :], 0, None)) for m in MODELS])
        t = truth[:, :, h]
        b = baseline[:, :, h, :]
        ok = np.isfinite(t) & np.isfinite(z).all(axis=(0, 3)) & np.isfinite(b).all(axis=2)
        z, t, b = z[:, ok, :], t[ok], b[ok]
        lt = np.log1p(t)
        base_log = wis(np.log1p(np.clip(b, 0, None)), lt).mean()
        base_cnt = wis(b, t).mean()

        def loss(p):
            c = _blend(z, _unpack(p))
            return 0.5 * wis(c, lt).mean() / base_log + 0.5 * wis(np.expm1(c), t).mean() / base_cnt

        best = minimize(loss, np.zeros(3), method="Nelder-Mead",
                        options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 6000})
        par = _unpack(best.x)
        par["n"] = int(ok.sum())
        params.append(par)
    return params


def apply(forecasts: dict[str, np.ndarray], params: list[dict]) -> np.ndarray:
    """Blend and calibrate. forecasts[model]: [..., horizons, quantiles] counts -> same shape."""
    first = forecasts[MODELS[0]]
    out = np.full(first.shape, np.nan)
    for h, par in enumerate(params):
        z = np.stack([np.log1p(np.clip(forecasts[m][..., h, :], 0, None)) for m in MODELS])
        flat = z.reshape(len(MODELS), -1, z.shape[-1])
        out[..., h, :] = np.expm1(_blend(flat, par)).reshape(first[..., h, :].shape)
    return np.sort(np.clip(out, 0, None), axis=-1)


def expanding(forecasts: dict[str, np.ndarray], truth: np.ndarray, baseline: np.ndarray,
              seasons: np.ndarray) -> tuple[np.ndarray, dict]:
    """Blend and calibrate each season with parameters learned from the seasons before it.

    The first season has no earlier season to learn from, so it is the plain average.
    Returns the forecasts and the parameters used for each season.
    """
    out = apply(forecasts, equal_weights())
    used = {}
    for s in sorted(set(seasons.tolist()))[1:]:
        earlier, this = seasons < s, seasons == s
        par = fit({m: forecasts[m][earlier] for m in MODELS}, truth[earlier], baseline[earlier])
        out[this] = apply({m: forecasts[m][this] for m in MODELS}, par)
        used[int(s)] = par
    return out, used


def save(params: list[dict], path: Path, **info) -> None:
    rows = [{"horizon": h, "weights": {m: round(float(w), 4) for m, w in zip(MODELS, p["weights"])},
             "spread": round(p["spread"], 4), "n": p.get("n")} for h, p in zip(HORIZONS, params)]
    Path(path).write_text(json.dumps({**info, "horizons": rows}, indent=1) + "\n")


def load(path: Path) -> list[dict]:
    d = json.loads(Path(path).read_text())
    rows = sorted(d["horizons"], key=lambda r: r["horizon"])
    assert [r["horizon"] for r in rows] == list(HORIZONS), "calibration file does not cover every horizon"
    return [{"weights": np.array([r["weights"][m] for m in MODELS]), "spread": r["spread"]} for r in rows]
