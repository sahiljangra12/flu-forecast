"""Loading the hospital admission data, including what was known at each past forecast date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import COUNT_OFFSET, DATA, GAP_END, GAP_START, POWER


def load_locations() -> pd.DataFrame:
    return pd.read_csv(DATA / "locations.csv", dtype={"location": str})


def _wide(long: pd.DataFrame, locations: list[str]) -> pd.DataFrame:
    w = long.pivot(index="date", columns="location", values="value")
    idx = pd.date_range(w.index.min(), w.index.max(), freq="7D")
    return w.reindex(index=idx, columns=locations)


class FluData:
    """Weekly flu hospital admissions for 50 states, DC, Puerto Rico and the US.

    `final` is the latest reported table (weeks x locations). `as_of(reference_date)` returns
    the table a forecaster actually had for that reference date, using the archived weekly
    snapshots, so backtests do not peek at later revisions.
    """

    def __init__(self) -> None:
        loc = load_locations()
        self.locations = loc["location"].tolist()
        self.names = dict(zip(loc["location"], loc["location_name"]))
        self.pop = loc.set_index("location")["population"].astype(float)
        self.us_index = self.locations.index("US")

        fin = pd.read_csv(DATA / "hosp_final.csv", dtype={"location": str}, parse_dates=["date"])
        self.final = _wide(fin, self.locations)

        vin = pd.read_parquet(DATA / "hosp_vintages.parquet")
        self._snapshots = {a: g for a, g in vin.groupby("as_of")}
        self._through = pd.Series({a: g["date"].max() for a, g in self._snapshots.items()}).sort_index()

    def as_of(self, reference_date) -> tuple[pd.DataFrame, bool]:
        """Counts known when forecasting for `reference_date` (data through the previous Saturday).

        Returns (table, exact). `exact` is False when no snapshot was archived for that week and
        the next later snapshot (cut off at the same week) had to stand in.
        """
        last = pd.Timestamp(reference_date) - pd.Timedelta(days=7)
        ok = self._through[self._through >= last]
        if len(ok) == 0:
            table, exact = self.final, True  # live use: the latest table is the snapshot
        else:
            through = ok.min()
            first_as_of = ok[ok == through].index.min()
            table = _wide(self._snapshots[first_as_of], self.locations)
            exact = bool(through == last)
        table = table.loc[:last]
        return table, bool(exact and table.index[-1] == last)

    def to_model_scale(self, counts: pd.DataFrame) -> pd.DataFrame:
        """Fourth root of the weekly rate per 100k; the voluntary-reporting gap becomes missing.

        Half a count is added first so that zero weeks in small states do not create huge jumps.
        """
        y = ((counts.clip(lower=0) + COUNT_OFFSET) / self.pop * 1e5) ** POWER
        y[(y.index >= GAP_START) & (y.index <= GAP_END)] = np.nan
        return y

    def to_counts(self, y: np.ndarray) -> np.ndarray:
        """Inverse of `to_model_scale` for an array whose last axis is location."""
        return np.clip(np.clip(y, 0, None) ** (1 / POWER) * self.pop.values / 1e5 - COUNT_OFFSET, 0, None)


def season_week(dates: pd.DatetimeIndex) -> np.ndarray:
    """Week of the flu year, 0 = first week of July, so a season is one unbroken stretch."""
    doy = np.asarray(dates.dayofyear)
    return ((doy - 183) % 365) // 7


def season_id(dates: pd.DatetimeIndex) -> np.ndarray:
    """Starting calendar year of the flu season each date belongs to (July to June)."""
    return np.where(dates.month >= 7, dates.year, dates.year - 1)
