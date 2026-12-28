"""Check a submission file against the FluSight format rules before sending it.

Usage:  python scripts/check_submission.py results/submissions/2026-11-28-SahilLab-Trio.csv

Mirrors the main checks the hub runs on a pull request: file name, columns, the 23 quantile
levels for every location and horizon, whole non-negative non-decreasing counts, dates that
line up, the 30%-of-population ceiling, and whether today is inside the submission window.
"""
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUANTILES = [0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99]
COLUMNS = ["reference_date", "horizon", "target", "target_end_date", "location", "output_type", "output_type_id", "value"]


def check(path: Path, *, check_window: bool = True) -> list[str]:
    problems = []
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})-([A-Za-z0-9_+]{1,15})-([A-Za-z0-9_+]{1,15})\.csv", path.name)
    if not m:
        return [f"file name {path.name} is not YYYY-MM-DD-team-model.csv"]
    ref = pd.Timestamp(m.group(1))
    d = pd.read_csv(path, dtype={"location": str})
    if list(d.columns) != COLUMNS:
        problems.append(f"columns are {list(d.columns)}, expected {COLUMNS}")
        return problems
    if ref.dayofweek != 5:
        problems.append("reference date is not a Saturday")
    if set(d["reference_date"]) != {m.group(1)}:
        problems.append("reference_date column does not match the file name")
    if set(d["target"]) != {"wk inc flu hosp"} or set(d["output_type"]) != {"quantile"}:
        problems.append("unexpected target or output_type")
    if not set(d["horizon"]).issubset({-1, 0, 1, 2, 3}):
        problems.append("horizon outside -1..3")
    want_end = (pd.to_datetime(d["reference_date"]) + pd.to_timedelta(7 * d["horizon"], unit="D")).dt.strftime("%Y-%m-%d")
    if not (want_end == d["target_end_date"]).all():
        problems.append("target_end_date is not reference_date + 7 * horizon")
    pop = pd.read_csv(ROOT / "data" / "locations.csv", dtype={"location": str}).set_index("location")["population"]
    if set(d["location"]) != set(pop.index) or set(d["horizon"]) != {0, 1, 2, 3}:
        problems.append("Trio requires all 53 locations and all four horizons")
    if (len(d) != len(pop) * 4 * len(QUANTILES) or d[["location", "horizon", "output_type_id"]].isna().any().any()
            or d.duplicated(["location", "horizon", "output_type_id"]).any()):
        problems.append("incomplete or duplicate forecast grid")
    if d["value"].isna().any() or (d["value"] < 0).any() or (d["value"] % 1 != 0).any():
        problems.append("values must be whole numbers, zero or above")
    if (d["value"] > 0.3 * d["location"].map(pop)).any():
        problems.append("a value is above 30% of the location's population")
    for (loc, h), g in d.groupby(["location", "horizon"]):
        g = g.sort_values("output_type_id")
        if len(g) != len(QUANTILES) or not np.array_equal(g["output_type_id"].to_numpy(float), QUANTILES):
            problems.append(f"location {loc} horizon {h}: quantile levels are not the required 23")
            break
        if (np.diff(g["value"].to_numpy(float)) < 0).any():
            problems.append(f"location {loc} horizon {h}: quantiles decrease")
            break
    now = datetime.now(ZoneInfo("US/Eastern"))
    opens = datetime.combine((ref - timedelta(days=6)).date(), datetime.min.time(), ZoneInfo("US/Eastern"))
    closes = datetime.combine((ref - timedelta(days=3)).date(), datetime.min.time(), ZoneInfo("US/Eastern")).replace(hour=23)
    if check_window and not (opens <= now <= closes):
        problems.append(f"now ({now:%a %Y-%m-%d %H:%M} ET) is outside the window {opens:%a %m-%d} to {closes:%a %m-%d %H:%M} ET")
    print(f"{path.name}: {len(d)} rows, {d['location'].nunique()} locations, horizons {sorted(int(h) for h in d['horizon'].unique())}")
    return problems


if __name__ == "__main__":
    issues = check(Path(sys.argv[1]))
    print("OK" if not issues else "PROBLEMS:\n- " + "\n- ".join(issues))
    sys.exit(1 if issues else 0)
