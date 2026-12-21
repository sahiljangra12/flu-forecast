"""Tests for the pieces every weekly CDC submission depends on: scoring, blending, spread and the submission checker."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from flu.common import QUANTILES  # noqa: E402
from flu.scoring import wis  # noqa: E402
from flu import calibrate  # noqa: E402
from flu.data import season_week, season_id  # noqa: E402


def interval_wis(q, y, quantiles):
    """WIS from its interval definition (Bracher et al. 2021), to check the pinball identity used in flu.scoring."""
    med = q[np.isclose(quantiles, 0.5)][0]
    total = 0.5 * abs(y - med)
    k = 0
    for i, a in enumerate(quantiles):
        if a >= 0.5:
            break
        alpha = 2 * a
        lo, hi = q[i], q[len(quantiles) - 1 - i]
        score = (hi - lo) + 2 / alpha * max(lo - y, 0) + 2 / alpha * max(y - hi, 0)
        total += alpha / 2 * score
        k += 1
    return total / (k + 0.5)


def test_quantile_levels_are_the_23_flusight_levels():
    assert len(QUANTILES) == 23
    assert np.all(np.diff(QUANTILES) > 0)
    assert np.isclose(QUANTILES[11], 0.5)
    assert np.allclose(QUANTILES + QUANTILES[::-1], 1.0)


@pytest.mark.parametrize("seed", range(5))
def test_wis_matches_interval_definition(seed):
    rng = np.random.default_rng(seed)
    q = np.sort(rng.gamma(3, 50, size=(30, len(QUANTILES))), axis=1)
    y = rng.gamma(3, 50, size=30)
    got = wis(q, y)
    want = np.array([interval_wis(q[i], y[i], QUANTILES) for i in range(30)])
    assert np.allclose(got, want, rtol=1e-10)


def test_wis_is_zero_for_a_perfect_point_forecast_and_grows_with_error():
    y = np.array([100.0, 100.0])
    q = np.tile(np.array([100.0]), (2, len(QUANTILES)))
    assert np.allclose(wis(q, y), 0)
    assert wis(q + 10, y)[0] < wis(q + 50, y)[0]


def test_blend_with_one_hot_weights_returns_that_model():
    shape = (4, 3, 4, len(QUANTILES))  # dates, locations, horizons, quantiles
    rng = np.random.default_rng(1)
    fc = {m: np.sort(rng.gamma(2, 40, size=shape), axis=-1) for m in calibrate.MODELS}
    for j, m in enumerate(calibrate.MODELS):
        w = [np.eye(len(calibrate.MODELS))[j] for _ in calibrate.HORIZONS]
        out = calibrate.blend(fc, w)
        assert np.allclose(np.expm1(out), fc[m])


def test_learned_weights_respect_the_floor_and_sum_to_one():
    w = calibrate._weights(np.array([5.0, -3.0, 0.0]))
    assert np.isclose(w.sum(), 1)
    assert w.min() >= calibrate.MIN_WEIGHT - 1e-12


def test_widen_keeps_median_and_order():
    rng = np.random.default_rng(2)
    z = np.sort(np.log1p(rng.gamma(2, 40, size=(5, 4, len(QUANTILES)))), axis=-1)
    out = calibrate.widen(z, np.log(np.array([1.0, 1.2, 1.5, 2.0])))
    assert np.all(np.diff(out, axis=-1) >= 0)
    assert np.all(out >= 0)
    assert np.allclose(out[..., 11], np.expm1(z[..., 11]))


def test_season_helpers():
    d = pd.DatetimeIndex(["2025-06-28", "2025-07-05", "2026-01-03", "2026-06-27"])
    assert list(season_id(d)) == [2024, 2025, 2025, 2025]
    assert season_week(d)[1] == 0


def test_every_saved_submission_passes_the_hub_checks():
    import check_submission
    subs = sorted((ROOT / "results" / "submissions").glob("*-SahilLab-Trio.csv"))
    if not subs:
        pytest.skip("no saved submissions")
    for p in subs:
        problems = [x for x in check_submission.check(p) if "window" not in x]
        assert not problems, f"{p.name}: {problems}"
