"""Correct the newest weeks of data for late reporting.

Hospitals keep sending reports after the CDC first publishes a week, so the newest week is
usually revised upwards over the following weeks (by about 10% in 2024-25 and 2025-26). A model
that takes the first-published number at face value starts every forecast too low and also
under-reads the latest weekly change.

This module learns, from the archived weekly snapshots, how much a value typically grows between
being `a` and `a + 1` weeks old (a "development factor", the chain-ladder method used for
insurance claims). The product of the factors from age `a` onwards is how much a value of that
age is still expected to grow. Only revisions that had already been published by the forecast
date are used, so a replay of past seasons cannot peek at later revisions.

Factors are ratios of sums, so busy weeks count for more than quiet ones. Recent weeks count
for more than old ones (weights halve every HALF_LIFE weeks). Each location has its own
factors, pulled towards the all-state factor when the location has few admissions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_AGE = 8          # a value this many weeks old is treated as settled
HALF_LIFE = 8.0      # weeks: how quickly older revisions lose weight
PRIOR_COUNT = 500.0  # admissions: strength of the pull towards the all-state factor
MAX_FACTOR = 1.5     # no single location-week is scaled by more than this (or less than 1/this)


def age_in_weeks(as_of: pd.Timestamp, date: pd.Timestamp) -> int:
    """0 for the snapshot in which a week first appears (published 4 to 7 days after it ends)."""
    return ((as_of - date).days - 1) // 7


class RevisionModel:
    """Development factors estimated from archived snapshots."""

    def __init__(self, vintages: pd.DataFrame, locations: list[str], us: str = "US",
                 max_age: int = MAX_AGE, half_life: float = HALF_LIFE, prior_count: float = PRIOR_COUNT):
        self.locations = list(locations)
        self.max_age, self.half_life, self.prior_count = max_age, half_life, prior_count
        v = vintages[vintages["location"].isin(self.locations)].copy()
        v["age"] = ((v["as_of"] - v["date"]).dt.days - 1) // 7
        v = v[(v["age"] >= 0) & (v["age"] <= max_age)]
        # if two snapshots show a week at the same age, keep the earlier one
        v = v.sort_values("as_of").drop_duplicates(["date", "location", "age"], keep="first")
        self.dates = pd.DatetimeIndex(sorted(v["date"].unique()))
        di = {d: i for i, d in enumerate(self.dates)}
        li = {l: i for i, l in enumerate(self.locations)}
        W, S, A = len(self.dates), len(self.locations), max_age + 1
        self.values = np.full((W, S, A), np.nan)
        self.seen = np.full((W, A), np.datetime64("NaT"), dtype="datetime64[ns]")
        w, s, a = v["date"].map(di).to_numpy(), v["location"].map(li).to_numpy(), v["age"].to_numpy()
        self.values[w, s, a] = v["value"].to_numpy(float)
        self.seen[w, a] = v["as_of"].to_numpy("datetime64[ns]")
        self.states = np.array([l != us for l in self.locations])

    def factors(self, as_of: pd.Timestamp, last_week: pd.Timestamp) -> np.ndarray:
        """Expected remaining growth [max_age, locations]: row a applies to a value of age a.

        `as_of` is the publication date of the newest snapshot the forecaster has and
        `last_week` the newest week in it.
        """
        as_of64 = np.datetime64(pd.Timestamp(as_of), "ns")
        weeks_back = (pd.Timestamp(last_week) - self.dates).days.to_numpy() / 7.0
        weight = np.where(weeks_back >= 0, 0.5 ** (weeks_back / self.half_life), 0.0)
        step = np.ones((self.max_age, len(self.locations)))
        for a in range(self.max_age):
            known = (self.seen[:, a + 1] <= as_of64) & ~np.isnat(self.seen[:, a]) & (weight > 0)
            v0, v1 = self.values[known, :, a], self.values[known, :, a + 1]
            ok = np.isfinite(v0) & np.isfinite(v1)
            wgt = weight[known][:, None] * ok
            n0, n1 = np.nansum(wgt * np.where(ok, v0, 0), axis=0), np.nansum(wgt * np.where(ok, v1, 0), axis=0)
            p0, p1 = n0[self.states].sum(), n1[self.states].sum()
            pooled = p1 / p0 if p0 > 0 else 1.0
            step[a] = (n1 + self.prior_count * pooled) / (n0 + self.prior_count)
        remaining = np.cumprod(step[::-1], axis=0)[::-1]
        return np.clip(remaining, 1 / MAX_FACTOR, MAX_FACTOR)

    def adjust(self, counts: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
        """Scale the newest `max_age` weeks of a table (weeks x locations) to their expected final values."""
        last = counts.index[-1]
        if as_of is None:
            as_of = last + pd.Timedelta(days=7)   # any snapshot published before the next one is fair
        f = self.factors(as_of, last)
        cols = [self.locations.index(c) for c in counts.columns]
        out = counts.copy()
        for a in range(min(self.max_age, len(out))):
            out.iloc[-1 - a] = out.iloc[-1 - a].to_numpy(float) * f[a, cols]
        return out
