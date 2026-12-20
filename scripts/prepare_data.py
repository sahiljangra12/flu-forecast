"""Turn a local copy of the CDC FluSight-forecast-hub into the compact files this project uses.

Usage:  python scripts/prepare_data.py /path/to/FluSight-forecast-hub

Writes into data/:
  hosp_final.csv            latest reported weekly flu hospital admissions
  hosp_vintages.parquet     every weekly snapshot of that series (what was known when)
  locations.csv             location codes and populations
  official_forecasts.parquet  CDC's FluSight-baseline and FluSight-ensemble forecasts (benchmarks)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
TARGET = "wk inc flu hosp"


def main(hub: Path) -> None:
    OUT.mkdir(exist_ok=True)

    final = pd.read_csv(hub / "target-data" / "target-hospital-admissions.csv", dtype={"location": str})
    final = final[["date", "location", "value"]].sort_values(["date", "location"])
    final.to_csv(OUT / "hosp_final.csv", index=False)

    ts = pd.read_parquet(hub / "target-data" / "time-series.parquet")
    ts["location"] = ts["location"].astype(str)
    ts = ts[ts["target"] == TARGET][["as_of", "target_end_date", "location", "observation"]]
    ts = ts.rename(columns={"target_end_date": "date", "observation": "value"})
    ts = ts.drop_duplicates(["as_of", "date", "location"], keep="last")
    ts["as_of"] = pd.to_datetime(ts["as_of"])
    ts["date"] = pd.to_datetime(ts["date"])
    ts.to_parquet(OUT / "hosp_vintages.parquet", index=False)

    loc = pd.read_csv(hub / "auxiliary-data" / "locations.csv", dtype={"location": str})
    loc[["abbreviation", "location", "location_name", "population"]].to_csv(OUT / "locations.csv", index=False)

    frames = []
    for model in ["FluSight-baseline", "FluSight-ensemble"]:
        for f in sorted((hub / "model-output" / model).glob("*")):
            if f.suffix == ".csv":
                d = pd.read_csv(f, dtype={"location": str, "output_type_id": str})
            elif f.suffix == ".parquet":
                d = pd.read_parquet(f)
                d["location"] = d["location"].astype(str)
                d["output_type_id"] = d["output_type_id"].astype(str)
            else:
                continue
            d = d[(d["target"] == TARGET) & (d["output_type"] == "quantile") & (d["horizon"].isin([0, 1, 2, 3]))]
            d = d[["reference_date", "location", "horizon", "output_type_id", "value"]].copy()
            d["quantile"] = d.pop("output_type_id").astype(float).round(3)
            d["model"] = model
            frames.append(d)
    off = pd.concat(frames, ignore_index=True)
    off["reference_date"] = pd.to_datetime(off["reference_date"])
    off["horizon"] = off["horizon"].astype(int)
    off["value"] = off["value"].astype(float)
    off.to_parquet(OUT / "official_forecasts.parquet", index=False)

    print("final rows", len(final), "| vintage rows", len(ts), "snapshots", ts["as_of"].nunique(),
          "| official forecast rows", len(off))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
