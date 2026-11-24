"""Download the newest CDC flu hospital admission table (updated every Wednesday).

Usage:  python scripts/fetch_data.py

This refreshes data/hosp_final.csv and data/locations.csv, which is all the weekly forecast
needs. The archived snapshots and CDC benchmark forecasts used by the backtest are only rebuilt
by scripts/prepare_data.py from a full copy of the hub (see README).
"""
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main/"
DATA = Path(__file__).resolve().parent.parent / "data"


def get(path: str) -> pd.DataFrame:
    with urllib.request.urlopen(RAW + path, timeout=60) as r:
        return pd.read_csv(io.BytesIO(r.read()), dtype={"location": str})


def main() -> None:
    final = get("target-data/target-hospital-admissions.csv")[["date", "location", "value"]]
    final.sort_values(["date", "location"]).to_csv(DATA / "hosp_final.csv", index=False)
    loc = get("auxiliary-data/locations.csv")
    loc[["abbreviation", "location", "location_name", "population"]].to_csv(DATA / "locations.csv", index=False)
    print("newest week of data ends", final["date"].max())


if __name__ == "__main__":
    sys.exit(main())
