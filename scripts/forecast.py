"""Make this week's forecast with all three models and write a FluSight-format submission file.

Usage:  python scripts/forecast.py [--team SahilLab] [--model Trio] [--reference-date YYYY-MM-DD]

Uses the newest data in data/hosp_final.csv (run scripts/fetch_data.py first). The reference
date is the Saturday after the newest week of data, which is what FluSight expects when you
forecast on a Wednesday. Outputs go to results/submissions/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu.common import HORIZONS, QUANTILES, RESULTS  # noqa: E402
from flu.data import FluData  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="SahilLab")
    ap.add_argument("--model", default="Trio")
    ap.add_argument("--reference-date", default=None)
    args = ap.parse_args()

    data = FluData()
    counts = data.final
    last = counts.index[-1]
    ref = last + pd.Timedelta(days=7)
    if args.reference_date and pd.Timestamp(args.reference_date) != ref:
        raise SystemExit(f"Newest data is the week ending {last.date()}, so the reference date must be "
                         f"{ref.date()}. Run scripts/fetch_data.py after CDC's Wednesday update.")
    y = data.to_model_scale(counts)
    print(f"data through {last.date()} -> reference date {ref.date()}")

    from flu.bayes import BayesModel
    from flu.gbm import GBMModel
    from flu.nn import NNModel
    parts = {}
    for name, m in [("bayes", BayesModel(data, warmup=500, samples=500)), ("gbm", GBMModel(data)), ("nn", NNModel(data))]:
        m.fit(y)
        parts[name] = m.forecast(y)
        print(name, "done", m.diagnostics)
    parts["ensemble"] = np.mean([parts[k] for k in ("bayes", "gbm", "nn")], axis=0)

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
    out = RESULTS / "submissions"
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
