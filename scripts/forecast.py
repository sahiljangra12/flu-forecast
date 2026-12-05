"""Make this week's forecast with all three models and write a FluSight-format submission file.

Usage:  python scripts/forecast.py [--team SahilLab] [--model Trio] [--reference-date YYYY-MM-DD]
                                   [--out-dir DIR]

Uses the newest data in data/ (run scripts/fetch_data.py first). The reference date is the
Saturday after the newest week of data, which is what FluSight expects when you forecast on a
Wednesday. Outputs go to results/submissions/ unless --out-dir says otherwise (use that for a
trial run, so the record of what was submitted is not overwritten).

Steps: correct the newest weeks for late reporting (flu/nowcast.py), fit the three models (the
gradient boosting and neural network models also read the ED-visit series), then blend them
with the weights in results/calibration.json and set the width of the range from how past
forecasts did (flu/calibrate.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu import calibrate  # noqa: E402
from flu.common import HORIZONS, QUANTILES, RESULTS  # noqa: E402
from flu.data import FluData, season_id  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="SahilLab")
    ap.add_argument("--model", default="Trio")
    ap.add_argument("--reference-date", default=None)
    ap.add_argument("--out-dir", default=None, help="write the outputs here instead of results/submissions")
    args = ap.parse_args()

    data = FluData()
    counts = data.final
    last = counts.index[-1]
    ref = last + pd.Timedelta(days=7)
    if args.reference_date and pd.Timestamp(args.reference_date) != ref:
        raise SystemExit(f"Newest data is the week ending {last.date()}, so the reference date must be "
                         f"{ref.date()}. Run scripts/fetch_data.py after CDC's Wednesday update.")
    adjusted = data.nowcast(counts)
    y = data.to_model_scale(adjusted)
    ed = data.ed_as_of(last, y.index)
    print(f"data through {last.date()} -> reference date {ref.date()}")
    print(f"late-reporting correction: newest US week {counts['US'].iloc[-1]:,.0f} -> {adjusted['US'].iloc[-1]:,.0f}")
    if ed is None:
        print("no ED-visit data found: the gradient boosting and neural network models run without it")
    elif not np.isfinite(ed.iloc[-1]).any():
        print("warning: the ED-visit data does not reach the newest week; its latest change is treated as unknown")

    from flu.bayes import BayesModel
    from flu.gbm import GBMModel
    from flu.nn import NNModel
    parts = {}
    for name, m in [("bayes", BayesModel(data, warmup=500, samples=500)), ("gbm", GBMModel(data)), ("nn", NNModel(data))]:
        extra = () if name == "bayes" else (ed,)
        m.fit(y, *extra)
        parts[name] = m.forecast(y, *extra)
        print(name, "done", m.diagnostics)
    cal_path = RESULTS / "calibration.json"
    if cal_path.exists():
        weights = calibrate.load(cal_path)
    else:
        weights = calibrate.equal_weights()
        print("warning: results/calibration.json is missing, using equal weights for the three models")
    # past forecasts of the three models and what is now known about their targets: the range
    # width is set from how those ranges actually did (flu/calibrate.py)
    hist, hist_dates = calibrate.history(RESULTS, data.locations, before=ref)
    truth_hist = calibrate.truth_cube(adjusted, hist_dates, data.locations)
    parts["ensemble"], spreads = calibrate.combine_now({k: parts[k] for k in calibrate.MODELS}, weights,
                                                       hist, truth_hist, hist_dates, ref)
    this_season = season_id(hist_dates) == season_id(pd.DatetimeIndex([ref]))[0] if len(hist_dates) else np.zeros(0, bool)
    scored = int(np.isfinite(truth_hist[this_season]).any(axis=(1, 2)).sum())
    print("blend (bayes/gbm/nn weights, range width):",
          "; ".join(f"h{h} " + "/".join(f"{x:.2f}" for x in w) + f" x{s:.2f}" for h, w, s in zip(HORIZONS, weights, spreads)),
          f"| width set from {scored} scored forecast dates this season and the same weeks of past seasons")

    rows = []
    for name, arr in parts.items():
        for s, loc in enumerate(data.locations):
            if not np.isfinite(arr[s]).all():
                continue
            for k, h in enumerate(HORIZONS):
                v = np.maximum.accumulate(np.rint(np.clip(arr[s, k], 0, None)))
                for q, val in zip(QUANTILES, v):
                    rows.append((name, ref.date().isoformat(), h, "wk inc flu hosp",
                                 (ref + pd.Timedelta(days=7 * h)).date().isoformat(), loc, "quantile", f"{q:g}", int(val)))
    cols = ["model", "reference_date", "horizon", "target", "target_end_date", "location", "output_type", "output_type_id", "value"]
    allf = pd.DataFrame(rows, columns=cols)
    out = Path(args.out_dir) if args.out_dir else RESULTS / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    sub = allf[allf["model"] == "ensemble"].drop(columns="model")
    sub_path = out / f"{ref.date()}-{args.team}-{args.model}.csv"
    sub.to_csv(sub_path, index=False)
    allf.to_csv(out / f"{ref.date()}-all-models.csv", index=False)

    from flu.plots import plot_fan
    fc = sub.rename(columns={"output_type_id": "quantile"}).assign(quantile=lambda d: d["quantile"].astype(float))
    biggest = data.pop.drop("US").sort_values(ascending=False).index[:4].tolist()
    show = ["US", "24"] + [b for b in biggest if b != "24"][:4]
    plot_fan(counts, fc, show, data.names, out / f"{ref.date()}-forecast.png",
             f"Ensemble forecast of weekly flu hospital admissions, made for {ref.date()}")
    print("wrote", sub_path)


if __name__ == "__main__":
    main()
