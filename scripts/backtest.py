"""Replay past seasons: at each past forecast date, give a model only the data that existed
then, collect its forecasts, and save them for scoring.

Usage:  python scripts/backtest.py --model bayes [--refit-every 2] [--start 2023-10-14] [--end 2026-05-30] [--append]

Models: baseline, bayes, gbm, nn. Forecast dates are the ones CDC's own baseline was issued for,
so results can be compared like for like with the official FluSight baseline and ensemble.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flu.common import DATA, HORIZONS, QUANTILES, RESULTS  # noqa: E402
from flu.data import FluData, season_id  # noqa: E402


def make_model(name: str, data: FluData, **kw):
    if name == "baseline":
        from flu import baseline

        class _B:
            diagnostics = {}
            def fit(self, counts): pass
            def forecast(self, counts): return baseline.forecast(data, counts)
        return _B()
    if name == "bayes":
        from flu.bayes import BayesModel
        m = BayesModel(data, **kw)
    elif name == "gbm":
        from flu.gbm import GBMModel
        m = GBMModel(data, **kw)
    elif name == "nn":
        from flu.nn import NNModel
        m = NNModel(data, **kw)
    else:
        raise SystemExit(f"unknown model {name}")

    takes_ed = name in ("gbm", "nn")

    class _Wrap:
        use_ed = True
        @property
        def diagnostics(self): return getattr(m, "diagnostics", {})
        def _args(self, counts):
            y = data.to_model_scale(counts)
            if not takes_ed:
                return (y,)
            return (y, data.ed_as_of(y.index[-1], y.index) if self.use_ed else None)
        def fit(self, counts): m.fit(*self._args(counts))
        def forecast(self, counts): return m.forecast(*self._args(counts))
    return _Wrap()


def reference_dates(start: str, end: str) -> pd.DatetimeIndex:
    off = pd.read_parquet(DATA / "official_forecasts.parquet", columns=["model", "reference_date"]).drop_duplicates()
    n = off.groupby("reference_date")["model"].nunique()
    dates = n[n == 2].index
    return dates[(dates >= start) & (dates <= end)].sort_values()


def to_long(arr: np.ndarray, data: FluData, ref: pd.Timestamp) -> pd.DataFrame:
    S, K, Q = arr.shape
    loc, hor, qq = np.meshgrid(np.arange(S), np.arange(K), np.arange(Q), indexing="ij")
    return pd.DataFrame({
        "reference_date": ref,
        "location": np.array(data.locations)[loc.ravel()],
        "horizon": np.array(HORIZONS)[hor.ravel()],
        "quantile": QUANTILES[qq.ravel()],
        "value": arr.ravel(),
    }).dropna(subset=["value"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--refit-every", type=int, default=1, help="re-estimate the model every N forecast dates")
    ap.add_argument("--start", default="2023-10-14", help="first forecast date to replay")
    ap.add_argument("--end", default="2026-05-30")
    ap.add_argument("--tag", default="", help="suffix for the output name, e.g. to keep a variant apart")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override model settings")
    ap.add_argument("--no-ed", action="store_true", help="leave the ED-visit inputs out of the gbm and nn models")
    ap.add_argument("--append", action="store_true",
                    help="add these dates to the saved forecasts and log instead of replacing them")
    ap.add_argument("--no-nowcast", action="store_true",
                    help="feed the models the data exactly as first published (no late-reporting correction)")
    args = ap.parse_args()

    data = FluData()
    kw = {k: (float(v) if "." in v or "e" in v else int(v)) for k, v in (kv.split("=") for kv in args.set)}
    model = make_model(args.model, data, **kw)
    if args.no_ed:
        model.use_ed = False
    dates = reference_dates(args.start, args.end)
    seasons = season_id(dates)
    name = args.model + args.tag
    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / f"backtest_log_{name}.jsonl"
    out_path = RESULTS / f"forecasts_{name}.parquet"
    replayed = {str(d.date()) for d in dates}
    kept = None
    if args.append and out_path.exists():
        kept = pd.read_parquet(out_path)
        kept = kept[~kept["reference_date"].isin(dates)]
        old_log = [ln for ln in log_path.read_text().splitlines() if ln and json.loads(ln)["reference_date"] not in replayed]
        log_path.write_text("".join(ln + "\n" for ln in old_log))
    else:
        log_path.write_text("")
    frames, since_fit, prev_season = [], None, None
    for ref, seas in zip(dates, seasons):
        counts, exact = data.as_of(ref)
        if not args.no_nowcast:
            counts = data.nowcast(counts)
        t0 = time.time()
        refit = since_fit is None or seas != prev_season or since_fit >= args.refit_every
        if refit:
            model.fit(counts)
            since_fit = 0
        since_fit += 1
        prev_season = seas
        fc = model.forecast(counts)
        frames.append(to_long(fc, data, ref))
        rec = {"reference_date": str(ref.date()), "refit": bool(refit), "exact_snapshot": bool(exact),
               "seconds": round(time.time() - t0, 1), **{k: v for k, v in model.diagnostics.items()}}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "model", name)
    if kept is not None:
        out = pd.concat([kept, out], ignore_index=True).sort_values("reference_date", kind="stable").reset_index(drop=True)
    out.to_parquet(out_path, index=False)
    print("saved", len(out), "rows")


if __name__ == "__main__":
    main()
