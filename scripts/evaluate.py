"""Score every saved backtest against what actually happened and write the result tables.

Usage:  python scripts/evaluate.py [--models baseline bayes gbm nn]

Two combinations of the three models are scored:
  ensemble  the forecast that is submitted: blended and calibrated (flu/calibrate.py). In this
            replay each season is calibrated with parameters learned only from earlier seasons,
            so its score is an honest test; the first season is the plain average.
  average   the plain average of the three models, for comparison.

Outputs in results/: scores.parquet (every forecast scored), summary_overall.csv,
summary_by_season.csv, summary_by_horizon.csv, summary_by_location_type.csv, forecasts_ensemble.parquet
(the calibrated replay forecasts) and calibration.json (parameters learned from every scored
season, used by scripts/forecast.py for the weekly forecast).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu import calibrate  # noqa: E402
from flu.common import DATA, HORIZONS, QUANTILES, RESULTS  # noqa: E402
from flu.data import FluData, season_id  # noqa: E402
from flu.scoring import score_table  # noqa: E402

KEYS = ["reference_date", "location", "horizon", "quantile"]
FIRST_FAIR_DATE = pd.Timestamp("2023-11-04")


def load(models: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(RESULTS / f"forecasts_{m}.parquet") for m in models]
    fc = pd.concat(frames, ignore_index=True)
    fc["quantile"] = fc["quantile"].round(3)
    off = pd.read_parquet(DATA / "official_forecasts.parquet")
    off = off[off["reference_date"].isin(fc["reference_date"].unique())]
    return pd.concat([fc, off[fc.columns]], ignore_index=True)


def to_cube(fc: pd.DataFrame, model: str, dates: pd.DatetimeIndex, locations: list[str]) -> np.ndarray:
    """One model's forecasts as [dates, locations, horizons, quantiles]; NaN where missing."""
    d = fc[fc["model"] == model]
    out = np.full((len(dates), len(locations), len(HORIZONS), len(QUANTILES)), np.nan)
    di, li = {x: i for i, x in enumerate(dates)}, {x: i for i, x in enumerate(locations)}
    qi = np.searchsorted(QUANTILES, d["quantile"].to_numpy())
    out[d["reference_date"].map(di).to_numpy(), d["location"].map(li).to_numpy(), d["horizon"].to_numpy(), qi] = d["value"].to_numpy()
    return np.sort(out, axis=-1)


def from_cube(cube: np.ndarray, model: str, dates: pd.DatetimeIndex, locations: list[str]) -> pd.DataFrame:
    D, S, H, K = cube.shape
    d, s, h, k = np.meshgrid(np.arange(D), np.arange(S), np.arange(H), np.arange(K), indexing="ij")
    out = pd.DataFrame({"model": model, "reference_date": dates[d.ravel()], "location": np.array(locations)[s.ravel()],
                        "horizon": np.array(HORIZONS)[h.ravel()], "quantile": QUANTILES[k.ravel()].round(3),
                        "value": cube.ravel()})
    return out.dropna(subset=["value"])


def combine(fc: pd.DataFrame, truth: pd.DataFrame, data: FluData) -> tuple[pd.DataFrame, list[dict], dict]:
    """Add the calibrated `ensemble` (out of sample by season) and the plain `average`."""
    dates = pd.DatetimeIndex(sorted(fc["reference_date"].unique()))
    locs = data.locations
    cubes = {m: to_cube(fc, m, dates, locs) for m in calibrate.MODELS}
    base = to_cube(fc, "FluSight-baseline", dates, locs)
    tw = truth.pivot(index="target_end_date", columns="location", values="truth").reindex(columns=locs)
    T = np.stack([tw.reindex(dates + pd.Timedelta(days=7 * h)).to_numpy(float) for h in HORIZONS], axis=-1)
    seasons = np.asarray(season_id(dates))
    ens, used = calibrate.expanding(cubes, T, base, seasons)
    avg = calibrate.apply(cubes, calibrate.equal_weights())
    final = calibrate.fit(cubes, T, base)
    extra = pd.concat([from_cube(ens, "ensemble", dates, locs), from_cube(avg, "average", dates, locs)], ignore_index=True)
    return pd.concat([fc, extra[fc.columns]], ignore_index=True), final, used


def summarise(sc: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = sc.groupby(by + ["model"])
    out = g.agg(n=("wis", "size"), wis=("wis", "mean"), log_wis=("log_wis", "mean"), abs_err=("abs_err", "mean"),
                cov50=("cov50", "mean"), cov95=("cov95", "mean")).reset_index()
    base = out[out["model"] == "FluSight-baseline"]
    if by:
        ref = out[by].merge(base[by + ["wis", "log_wis"]], on=by, how="left")
        out["rel_wis"] = out["wis"].values / ref["wis"].values
        out["rel_log_wis"] = out["log_wis"].values / ref["log_wis"].values
    else:
        out["rel_wis"] = out["wis"] / base["wis"].iloc[0]
        out["rel_log_wis"] = out["log_wis"] / base["log_wis"].iloc[0]
    return out.sort_values(by + ["log_wis"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["baseline", "bayes", "gbm", "nn"])
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    data = FluData()
    truth = data.final.stack().rename("truth").reset_index()
    truth.columns = ["target_end_date", "location", "truth"]
    fc = load(args.models)
    # Fairness filters. (1) Before 2023-11-04 forecasters only had data up to two weeks before the
    # reference date; this replay always uses one week, so those dates would flatter our models.
    # (2) On a few dates no data snapshot was archived; the stand-in already contains a week of
    # revisions that nobody had at the time. Both sets are left out of the scores.
    dates = pd.DatetimeIndex(sorted(fc["reference_date"].unique()))
    exact = pd.Series([data.as_of(d)[1] for d in dates], index=dates)
    keep = exact.index[exact & (exact.index >= FIRST_FAIR_DATE)]
    print(f"forecast dates: {len(dates)} run, {len(keep)} scored "
          f"({(~exact).sum()} without an archived snapshot, {(dates < FIRST_FAIR_DATE).sum()} before {FIRST_FAIR_DATE.date()})")
    fc = fc[fc["reference_date"].isin(keep)]
    if all(m in args.models for m in calibrate.MODELS):
        fc, final, used = combine(fc, truth, data)
        fc[fc["model"] == "ensemble"].to_parquet(RESULTS / f"forecasts_ensemble{args.out_tag}.parquet", index=False)
        calibrate.save(final, RESULTS / f"calibration{args.out_tag}.json",
                       fitted_on=f"{len(keep)} forecast dates, {keep.min().date()} to {keep.max().date()}",
                       note="weights and spread act on the log(1 + count) scale; see flu/calibrate.py")
        for season, pars in used.items():
            print(f"blend used for the {season}-{str(season + 1)[2:]} replay (learned from earlier seasons):")
            for h, p in zip(HORIZONS, pars):
                print(f"   horizon {h}: weights {np.round(p['weights'], 2)} spread {p['spread']:.2f}")
        print("blend for the weekly forecast (learned from every scored date):")
        for h, p in zip(HORIZONS, final):
            print(f"   horizon {h}: weights {np.round(p['weights'], 2)} spread {p['spread']:.2f}")
    sc = score_table(fc, truth)
    # keep only forecast tasks that every model answered, so the comparison is like for like
    task = ["reference_date", "location", "horizon"]
    n_models = sc["model"].nunique()
    full = sc.groupby(task)["model"].transform("nunique") == n_models
    sc = sc[full].copy()
    sc["season"] = [f"{y}-{str(y + 1)[2:]}" for y in season_id(pd.DatetimeIndex(sc["reference_date"]))]
    sc.to_parquet(RESULTS / f"scores{args.out_tag}.parquet", index=False)

    pd.set_option("display.width", 200)
    sc["location_type"] = np.where(sc["location"] == "US", "national", "states")
    for name, by in [("overall", []), ("by_season", ["season"]), ("by_horizon", ["horizon"]), ("by_location_type", ["location_type"])]:
        s = summarise(sc, by)
        s.to_csv(RESULTS / f"summary_{name}{args.out_tag}.csv", index=False)
        print(f"\n== {name} ==")
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
