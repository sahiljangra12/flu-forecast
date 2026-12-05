"""Score every saved backtest against what actually happened and write the result tables.

Usage:  python scripts/evaluate.py [--models baseline bayes gbm nn]

Two combinations of the three models are scored:
  ensemble  the forecast that is submitted (flu/calibrate.py). In this replay the model weights
            for each season are learned from earlier seasons only, and the width of the range
            for each week is chosen from forecasts that could already be scored that week, so
            its score is an honest test. The first season uses equal weights.
  average   the plain average of the three models, for comparison.

Outputs in results/: scores.parquet (every forecast scored), summary_overall.csv,
summary_by_season.csv, summary_by_horizon.csv, summary_by_location_type.csv,
forecasts_ensemble.parquet (the replayed ensemble forecasts), spreads.csv (the range width used
each week) and calibration.json (model weights learned from every scored forecast, used by
scripts/forecast.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu import calibrate  # noqa: E402
from flu.common import DATA, HORIZONS, RESULTS  # noqa: E402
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


def combine(fc: pd.DataFrame, data: FluData) -> tuple[pd.DataFrame, list, dict, pd.DatetimeIndex]:
    """Add the `ensemble` (weights from earlier seasons, spread from forecasts already scored at
    the time) and the plain `average`. Also returns the weights for the weekly forecast."""
    dates = pd.DatetimeIndex(sorted(fc["reference_date"].unique()))
    locs = data.locations
    cubes = {m: calibrate.to_cube(fc[fc["model"] == m], dates, locs) for m in calibrate.MODELS}
    base = calibrate.to_cube(fc[fc["model"] == "FluSight-baseline"], dates, locs)
    final = calibrate.truth_cube(data.final, dates, locs)

    def known(i: int) -> np.ndarray:   # the targets as known when the forecast for dates[i] was made
        return calibrate.truth_cube(data.nowcast(data.as_of(dates[i])[0]), dates, locs)

    ens, used = calibrate.walk_forward(cubes, dates, final, base, known)
    avg = calibrate.widen(calibrate.blend(cubes, calibrate.equal_weights()), np.zeros(len(HORIZONS)))
    weights = calibrate.learn_weights(cubes, final, base)
    extra = pd.concat([calibrate.from_cube(ens, "ensemble", dates, locs), calibrate.from_cube(avg, "average", dates, locs)],
                      ignore_index=True)
    return pd.concat([fc, extra[fc.columns]], ignore_index=True), weights, used, dates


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
        fc, weights, used, dates = combine(fc, data)
        fc[fc["model"] == "ensemble"].to_parquet(RESULTS / f"forecasts_ensemble{args.out_tag}.parquet", index=False)
        calibrate.save(weights, RESULTS / f"calibration{args.out_tag}.json",
                       fitted_on=f"{len(keep)} forecast dates, {keep.min().date()} to {keep.max().date()}",
                       note="model weights per horizon; the spread is chosen each week, see flu/calibrate.py")
        for season, w in used["weights"].items():
            print(f"weights used for the {season}-{str(season + 1)[2:]} replay (bayes/gbm/nn, learned from earlier seasons): "
                  + "; ".join(f"h{h} " + "/".join(f"{x:.2f}" for x in ww) for h, ww in zip(HORIZONS, w)))
        print("weights for the weekly forecast: " + "; ".join(f"h{h} " + "/".join(f"{x:.2f}" for x in ww) for h, ww in zip(HORIZONS, weights)))
        sp = pd.DataFrame(used["spreads"], index=dates, columns=[f"h{h}" for h in HORIZONS])
        sp.round(3).to_csv(RESULTS / f"spreads{args.out_tag}.csv", index_label="reference_date")
        print("spread chosen, average by season and month:")
        print(sp.groupby([season_id(sp.index), sp.index.month]).mean().round(2).to_string())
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
