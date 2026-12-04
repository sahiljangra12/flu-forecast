"""Loading the hospital admission data, including what was known at each past forecast date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import COUNT_OFFSET, DATA, ED_OFFSET, GAP_END, GAP_START, POWER
from .nowcast import RevisionModel

ED_PRIOR = 0.5   # pull towards the all-state revision factor, in summed ED share (a fraction of visits)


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

        # Revision history for the late-reporting correction (scripts/fetch_data.py keeps the
        # snapshot archive up to date every week).
        self.revisions = RevisionModel(vin, self.locations)

        # Emergency-department visits: share of all ED visits that were for flu (NSSP), the
        # FluSight hub's second target series. It turns before hospital admissions do.
        self.ed_final = None
        self._ed_noise = None
        self._ed_snapshots, self._ed_through, self.ed_revisions = {}, pd.Series(dtype="datetime64[ns]"), None
        if (DATA / "ed_final.csv").exists():
            ed = pd.read_csv(DATA / "ed_final.csv", dtype={"location": str}, parse_dates=["date"])
            self.ed_final = _wide(ed, self.locations)
            ev = pd.read_parquet(DATA / "ed_vintages.parquet") if (DATA / "ed_vintages.parquet").exists() else None
            if ev is not None and len(ev):
                self._ed_snapshots = {a: g for a, g in ev.groupby("as_of")}
                self._ed_through = pd.Series({a: g["date"].max() for a, g in self._ed_snapshots.items()}).sort_index()
                self.ed_revisions = RevisionModel(ev, self.locations, prior_count=ED_PRIOR)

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

    def nowcast(self, counts: pd.DataFrame) -> pd.DataFrame:
        """The table with its newest weeks scaled up to their expected final values.

        Uses only revisions published by the time the table's newest week came out (see
        flu/nowcast.py), so it is safe to use in a replay of past seasons.
        """
        return self.revisions.adjust(counts)

    def ed_as_of(self, last_week, index: pd.DatetimeIndex | None = None) -> pd.DataFrame | None:
        """ED-visit shares known when `last_week` was the newest week of data, on the model scale.

        Uses the snapshot published that week when one was archived, corrected for late
        reporting like the admissions. Snapshots only exist from December 2025; for earlier
        weeks the final table cut off at `last_week` stands in, with realistic first-release
        errors added to its two newest weeks. Returns None when the ED files are not present.
        """
        if self.ed_final is None:
            return None
        last = pd.Timestamp(last_week)
        exact = self._ed_through[self._ed_through == last]
        if len(exact):
            table = _wide(self._ed_snapshots[exact.index.min()], self.locations).loc[:last]
            table = self.ed_revisions.adjust(table)
        elif last >= self.ed_final.index[-1]:
            # live use: the latest table is this week's snapshot (it may lag the admissions by a
            # week if the ED file was not updated, in which case the newest ED change is missing)
            table = self.ed_final if self.ed_revisions is None else self.ed_revisions.adjust(self.ed_final)
        else:
            table = self._ed_first_release_noise(self.ed_final.loc[:last])
        e = (table.clip(lower=0) * 100 + ED_OFFSET) ** POWER
        return e if index is None else e.reindex(index)

    def _ed_first_release_noise(self, table: pd.DataFrame) -> pd.DataFrame:
        """Make a cut-off final ED table look like a first release.

        Before December 2025 no ED snapshots were archived, so a replay can only use final
        values, which are cleaner than what a forecaster had. To keep the replay honest, the
        two newest weeks are given errors drawn from the errors the corrected first releases
        actually had once snapshots exist (each location draws from its own). The draw is
        fixed by the date, so results are reproducible.
        """
        if self._ed_noise is None:
            self._ed_noise = self._measure_ed_noise()
        if not self._ed_noise:
            return table
        rng = np.random.default_rng(int(table.index[-1].strftime("%Y%m%d")))
        out = table.copy()
        for a in (0, 1):
            if len(out) <= a:
                break
            row = out.iloc[-1 - a].to_numpy(float).copy()
            for j, loc in enumerate(out.columns):
                pool = self._ed_noise.get((loc, a))
                if pool is not None and np.isfinite(row[j]):
                    row[j] *= np.exp(rng.choice(pool))
            out.iloc[-1 - a] = row
        return out

    def _measure_ed_noise(self) -> dict:
        """log(corrected first release / final) for the two newest weeks of every archived ED snapshot."""
        if not self._ed_snapshots:
            return {}
        settled = self._ed_through.max() - pd.Timedelta(days=28)   # newer weeks are not final yet
        pools: dict = {}
        for a_of, snap in self._ed_snapshots.items():
            last = self._ed_through[a_of]
            if last > settled:
                continue
            adj = self.ed_revisions.adjust(_wide(snap, self.locations).loc[:last])
            for a in (0, 1):
                week = adj.index[-1 - a]
                fin = self.ed_final.loc[week]
                ok = np.isfinite(fin.values) & (fin.values > 0) & np.isfinite(adj.iloc[-1 - a].values) & (adj.iloc[-1 - a].values > 0)
                for loc in adj.columns[ok]:
                    pools.setdefault((loc, a), []).append(float(np.log(adj.iloc[-1 - a][loc] / fin[loc])))
        return {k: np.clip(np.array(v), -0.5, 0.5) for k, v in pools.items() if len(v) >= 10}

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
