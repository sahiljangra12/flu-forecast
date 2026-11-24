"""Score every saved backtest against what actually happened and write the result tables.

Usage:  python scripts/evaluate.py [--models baseline bayes gbm nn] [--no-ensemble]

Outputs in results/: scores.parquet (every forecast scored), summary_overall.csv,
summary_by_season.csv, summary_by_horizon.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu.common import DATA, RESULTS  # noqa: E402
from flu.data import FluData, season_id  # noqa: E402
from flu.scoring import score_table  # noqa: E402

KEYS = ["reference_date", "location", "horizon", "quantile"]
FIRST_FAIR_DATE = pd.Timestamp("2023-11-04")


def load(models: list[str], ensemble_of: list[str] | None) -> pd.DataFrame:
    frames = [pd.read_parquet(RESULTS / f"forecasts_{m}.parquet") for m in models]
    fc = pd.concat(frames, ignore_index=True)
    fc["quantile"] = fc["quantile"].round(3)
    if ensemble_of:
        parts = fc[fc["model"].isin(ensemble_of)]
        ens = parts.groupby(KEYS)["value"].agg(["mean", "count"]).reset_index()
        ens = ens[ens["count"] == len(ensemble_of)].rename(columns={"mean": "value"}).drop(columns="count")
        ens.insert(0, "model", "ensemble")
        fc = pd.concat([fc, ens], ignore_index=True)
    off = pd.read_parquet(DATA / "official_forecasts.parquet")
    off = off[off["reference_date"].isin(fc["reference_date"].unique())]
    return pd.concat([fc, off[fc.columns]], ignore_index=True)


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
    ap.add_argument("--ensemble-of", nargs="*", default=["bayes", "gbm", "nn"])
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    data = FluData()
    truth = data.final.stack().rename("truth").reset_index()
    truth.columns = ["target_end_date", "location", "truth"]
    ens = [m for m in args.ensemble_of if m in args.models]
    fc = load(args.models, ens if len(ens) > 1 else None)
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
