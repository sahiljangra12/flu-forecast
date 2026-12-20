"""Download the newest CDC data (updated every Wednesday).

Usage:  python scripts/fetch_data.py

Refreshes, from the CDC FluSight hub:
  data/hosp_final.csv         weekly flu hospital admissions, latest table
  data/ed_final.csv           flu's share of emergency-department visits, latest table
  data/hosp_vintages.parquet  every weekly snapshot of the admissions (what was known when)
  data/ed_vintages.parquet    every weekly snapshot of the ED shares
  data/locations.csv          location codes and populations

The snapshots are what the late-reporting correction learns from (flu/nowcast.py). They come from
the hub's time-series.parquet (the CDC stopped updating time-series.csv after the snapshot of
9 December 2026). If that download fails, or the hub's archive does not reach this week's tables
yet, this week's tables are added to the archives as one more snapshot, which is all the
correction needs to keep learning.
The CDC benchmark forecasts used by the backtest are only rebuilt by scripts/prepare_data.py.
"""
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main/"
DATA = Path(__file__).resolve().parent.parent / "data"
SERIES = {"wk inc flu hosp": "hosp_vintages.parquet", "wk inc flu prop ed visits": "ed_vintages.parquet"}


def get(path: str, timeout: int = 60) -> pd.DataFrame:
    with urllib.request.urlopen(RAW + path, timeout=timeout) as r:
        raw = io.BytesIO(r.read())
    if path.endswith(".parquet"):
        d = pd.read_parquet(raw)
        d["location"] = d["location"].astype(str)
        return d
    return pd.read_csv(raw, dtype={"location": str})


def snapshots_from_hub() -> dict[str, pd.DataFrame]:
    """All archived snapshots of both series, from the hub's time-series.parquet."""
    ts = get("target-data/time-series.parquet", timeout=900)
    out = {}
    for target, name in SERIES.items():
        d = ts[ts["target"] == target][["as_of", "target_end_date", "location", "observation"]]
        d = d.rename(columns={"target_end_date": "date", "observation": "value"})
        d = d.drop_duplicates(["as_of", "date", "location"], keep="last")
        d["as_of"], d["date"] = pd.to_datetime(d["as_of"]), pd.to_datetime(d["date"])
        if d.empty:
            raise ValueError(f"no rows for {target} in time-series.parquet")
        out[name] = d
    return out


def add_snapshot(name: str, table: pd.DataFrame) -> str:
    """Append this week's table to an archive as a snapshot dated the Wednesday it was published."""
    path = DATA / name
    snap = table.copy()
    snap["date"] = pd.to_datetime(snap["date"])
    as_of = snap["date"].max() + pd.Timedelta(days=4)
    snap.insert(0, "as_of", as_of)
    old = pd.read_parquet(path) if path.exists() else snap.iloc[:0]
    if (old["as_of"] == as_of).any():
        return f"{name}: snapshot {as_of.date()} already there"
    pd.concat([old, snap[["as_of", "date", "location", "value"]]], ignore_index=True).to_parquet(path, index=False)
    return f"{name}: added snapshot {as_of.date()}"


def main() -> None:
    final = get("target-data/target-hospital-admissions.csv")[["date", "location", "value"]]
    final.sort_values(["date", "location"]).to_csv(DATA / "hosp_final.csv", index=False)
    loc = get("auxiliary-data/locations.csv")
    loc[["abbreviation", "location", "location_name", "population"]].to_csv(DATA / "locations.csv", index=False)

    ed = None
    try:
        ed = get("target-data/target-ed-visits-prop.csv")[["date", "location", "value"]]
        ed.sort_values(["date", "location"]).to_csv(DATA / "ed_final.csv", index=False)
        if ed["date"].max() != final["date"].max():
            print(f"note: ED data ends {ed['date'].max()}, admissions end {final['date'].max()}")
    except Exception as e:  # the forecast still runs; the ED inputs are then a week old
        print(f"warning: could not refresh the ED-visit data ({e}); keeping the previous file")

    try:
        for name, d in snapshots_from_hub().items():
            d.to_parquet(DATA / name, index=False)
            print(f"{name}: {d['as_of'].nunique()} snapshots, newest {d['as_of'].max().date()}")
            table = final if name == "hosp_vintages.parquet" else ed
            if table is not None and d["date"].max() < pd.Timestamp(table["date"].max()):
                print(f"warning: the hub's snapshot archive ends {d['date'].max().date()}, "
                      f"before this week's table ({table['date'].max()}); adding this week's table")
                print(add_snapshot(name, table))
    except Exception as e:
        print(f"warning: could not download the snapshot archive ({e}); adding this week's tables instead")
        print(add_snapshot("hosp_vintages.parquet", final))
        if ed is not None:
            print(add_snapshot("ed_vintages.parquet", ed))

    print("newest week of data ends", final["date"].max())


if __name__ == "__main__":
    sys.exit(main())
