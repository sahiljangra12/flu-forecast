"""Build the JSON data behind the project website (docs/).

Usage:  python scripts/build_site.py

Reads data/ and results/ and writes docs/data/. Run it after each weekly forecast and commit
docs/ together with the forecast files; GitHub Pages then serves the updated site.
The site also reads the newest CDC data and hub submissions live in the browser, so it stays
current between rebuilds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from flu.common import DATA, RESULTS  # noqa: E402

from flu.weekly import LABELS, selected_model  # noqa: E402

OUT = ROOT / "docs" / "data"
# Quantiles the site draws: 95%, 80%, 50% ranges and the median.
SITE_Q = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]
MODEL_NAMES = {
    "ensemble": "Trio ensemble",
    "average": "Plain average of the three",
    "bayes": "Bayesian",
    "gbm": "Gradient boosting",
    "nn": "Neural network",
    "FluSight-ensemble": "CDC ensemble",
    "FluSight-baseline": "CDC baseline",
    "baseline": "Baseline (this repo)",
}


def r(x, nd=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), nd)


def quantile_block(df: pd.DataFrame) -> dict:
    """{horizon: [values at SITE_Q]} from rows with columns horizon, quantile, value."""
    out = {}
    for h, g in df.groupby("horizon"):
        g = g.set_index("quantile")["value"]
        out[int(h)] = [r(g.get(q, np.nan)) for q in SITE_Q]
    return out


def read_weekly(path):
    """Resolve the submitted version without replacing v2 in calibration history."""
    ref = path.name[:10]
    d = pd.read_csv(path, dtype={"location": str})
    model = selected_model(d.model)
    version = "v1" if ref in {"2026-11-28", "2026-12-05"} else LABELS[model]
    expected = pd.read_csv(path.with_name(f"{ref}-SahilLab-Trio.csv"), dtype={"location": str})
    chosen = d[d.model == model].drop(columns="model").reset_index(drop=True)
    if set(chosen.reference_date) != {ref} or not chosen.equals(expected):
        raise ValueError(f"Submission and selected model disagree for {ref}")
    if model != "ensemble":
        d["model"] = d["model"].replace({"ensemble": "v2_control", model: "ensemble"})
    d = d.rename(columns={"output_type_id": "quantile"})
    d["quantile"] = d["quantile"].astype(float).round(3)
    return d, version


def main() -> None:
    (OUT / "loc").mkdir(parents=True, exist_ok=True)
    locs = pd.read_csv(DATA / "locations.csv", dtype=str)
    locs["population"] = locs["population"].astype(int)
    hosp = pd.read_csv(DATA / "hosp_final.csv", dtype={"location": str}, parse_dates=["date"])

    # ---- live submissions ----------------------------------------------------------
    subs = sorted((RESULTS / "submissions").glob("*-all-models.csv"))
    submissions, versions = {}, {}
    for f in subs:
        ref = f.name[:10]
        submissions[ref], versions[ref] = read_weekly(f)
    latest_ref = max(submissions) if submissions else None

    # ---- back-test forecasts: the calibrated blend, each season calibrated on earlier seasons
    # only (written by scripts/evaluate.py)
    bt = pd.read_parquet(RESULTS / "forecasts_ensemble.parquet")
    bt["quantile"] = bt["quantile"].round(3)
    bt = bt[bt["quantile"].isin(SITE_Q)]
    scores = pd.read_parquet(RESULTS / "scores.parquet")
    scored_dates = set(scores.loc[scores["model"] == "ensemble", "reference_date"]
                       .dt.strftime("%Y-%m-%d"))
    if not scored_dates:  # scores.parquet stores ensemble rows only after evaluate.py
        scored_dates = set(scores["reference_date"].dt.strftime("%Y-%m-%d"))
    off = pd.read_parquet(DATA / "official_forecasts.parquet")
    off["quantile"] = off["quantile"].round(3)
    off = off[(off["model"] == "FluSight-ensemble") & off["quantile"].isin(SITE_Q)]

    # ---- per-location files ---------------------------------------------------------
    map_rows = []
    sub_q = {}  # Trio forecasts for every submission, all locations (for live scoring)
    for _, L in locs.iterrows():
        code = L["location"]
        h = hosp[hosp["location"] == code].sort_values("date")
        history = [[d.strftime("%Y-%m-%d"), r(v, 0)] for d, v in zip(h["date"], h["value"])]

        fc = {}
        for ref, d in submissions.items():
            dl = d[d["location"] == code]
            fc[ref] = {m: quantile_block(g) for m, g in dl.groupby("model")}

        b = bt[bt["location"] == code]
        replay = {}
        for ref, g in b.groupby("reference_date"):
            key = ref.strftime("%Y-%m-%d")
            if key in scored_dates:
                replay[key] = quantile_block(g)
        o = off[off["location"] == code]
        cdc = {}
        for ref, g in o.groupby("reference_date"):
            key = ref.strftime("%Y-%m-%d")
            if key in replay:
                cdc[key] = quantile_block(g)

        (OUT / "loc" / f"{code}.json").write_text(json.dumps({
            "code": code, "abbr": L["abbreviation"], "name": L["location_name"],
            "population": int(L["population"]), "history": history,
            "forecasts": fc, "replay": replay, "replay_cdc": cdc,
        }, separators=(",", ":")))

        # summary numbers for the map
        last = h.iloc[-1] if len(h) else None
        row = {"code": code, "abbr": L["abbreviation"], "name": L["location_name"],
               "population": int(L["population"])}
        if last is not None:
            row["last_date"] = last["date"].strftime("%Y-%m-%d")
            row["last"] = r(last["value"], 0)
            prev = h.iloc[-2]["value"] if len(h) > 1 else np.nan
            row["prev"] = r(prev, 0)
        if latest_ref and "ensemble" in fc.get(latest_ref, {}):
            e = fc[latest_ref]["ensemble"]
            row["median"] = [e[k][3] for k in sorted(e)]
            row["lo95"] = [e[k][0] for k in sorted(e)]
            row["hi95"] = [e[k][6] for k in sorted(e)]
        map_rows.append(row)
        for ref in fc:
            if "ensemble" in fc[ref]:
                sub_q.setdefault(ref, {})[code] = fc[ref]["ensemble"]

    # ---- scores ---------------------------------------------------------------------
    def table(name):
        t = pd.read_csv(RESULTS / f"summary_{name}.csv")
        return t.round(4).to_dict(orient="records")

    sc = scores.copy()
    ens = sc[sc["model"] == "ensemble"].groupby("location")["wis"].mean()
    cdc_s = sc[sc["model"] == "FluSight-ensemble"].groupby("location")["wis"].mean()
    base = sc[sc["model"] == "FluSight-baseline"].groupby("location")["wis"].mean()
    by_loc = {}
    for code in ens.index:
        by_loc[code] = {"vs_cdc": r(ens[code] / cdc_s.get(code, np.nan), 3),
                        "vs_baseline": r(ens[code] / base.get(code, np.nan), 3)}

    meta = {
        "built": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M %Z"),
        "data_through": hosp["date"].max().strftime("%Y-%m-%d"),
        "latest_reference_date": latest_ref,
        "submissions": sorted(submissions),
        "versions": versions,
        "quantiles": SITE_Q,
        "model_names": MODEL_NAMES,
        "locations": map_rows,
        "forecasts": sub_q,
        "scores": {"overall": table("overall"), "by_horizon": table("by_horizon"),
                   "by_season": table("by_season"), "by_location_type": table("by_location_type"),
                   "by_location": by_loc,
                   "n_dates": int(scores["reference_date"].nunique())},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    size = sum(p.stat().st_size for p in OUT.rglob("*.json"))
    print(f"wrote {len(map_rows)} locations, {len(submissions)} submission(s), "
          f"{size / 1e6:.1f} MB to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
