"""Draw the result charts from the scored backtest (run scripts/evaluate.py first).

Usage:  python scripts/make_figures.py

Writes results/figures/: scores_overall.png, one chart per season, and two examples of a past
forecast set against what then happened.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu.common import RESULTS  # noqa: E402
from flu.data import FluData  # noqa: E402
from flu.plots import plot_fan, plot_scores  # noqa: E402

# One hard case (the late-December surge, which the models missed) and one ordinary week.
EXAMPLE_DATES = ["2025-12-20", "2026-02-14"]
SHOW = ["US", "24", "06", "48", "12", "36"]   # US, Maryland, California, Texas, Florida, New York


def main() -> None:
    fig = RESULTS / "figures"
    fig.mkdir(exist_ok=True)
    overall = pd.read_csv(RESULTS / "summary_overall.csv")
    overall = overall[overall["model"] != "baseline"]
    n_dates = pd.read_parquet(RESULTS / "scores.parquet", columns=["reference_date"])["reference_date"].nunique()
    plot_scores(overall, fig / "scores_overall.png", f"Forecast error over three flu seasons ({n_dates} forecast dates)")
    by = pd.read_csv(RESULTS / "summary_by_season.csv")
    for season, g in by[by["model"] != "baseline"].groupby("season"):
        plot_scores(g, fig / f"scores_{season}.png", f"Season {season}")

    data = FluData()
    parts = pd.concat([pd.read_parquet(RESULTS / f"forecasts_{m}.parquet") for m in ("bayes", "gbm", "nn")])
    for date in EXAMPLE_DATES:
        ens = parts[parts["reference_date"] == date]
        ens = ens.groupby(["reference_date", "location", "horizon", "quantile"], as_index=False)["value"].mean()
        history, _ = data.as_of(date)
        plot_fan(history, ens, SHOW, data.names, fig / f"example_forecast_{date}.png",
                 f"Ensemble forecast made for {date}, with what happened next", later=data.final)
    print("figures written to", fig)


if __name__ == "__main__":
    main()
