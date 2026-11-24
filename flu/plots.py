"""Charts: model comparison bars and forecast fan charts (matplotlib, static PNG)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from .common import QUANTILES

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, BLUE_50, BLUE_95, NEUTRAL = "#2a78d6", "#9ec5f4", "#cde2fb", "#898781"

LABELS = {"FluSight-ensemble": "CDC ensemble (all teams)", "FluSight-baseline": "CDC baseline",
          "ensemble": "Our ensemble", "nn": "Neural network", "gbm": "Gradient boosting",
          "bayes": "Bayesian", "baseline": "Our baseline"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _compact(v, _):
    return f"{v / 1000:.0f}K" if abs(v) >= 10000 else f"{v:,.0f}"


def plot_scores(summary: pd.DataFrame, path, title: str, column: str = "rel_log_wis") -> None:
    """Horizontal bars of error relative to CDC's baseline (1.0 = same as baseline, lower is better)."""
    s = summary.sort_values(column, ascending=False)
    ours = ~s["model"].str.startswith("FluSight")
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(s) + 1.9), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    y = np.arange(len(s))
    ax.barh(y, s[column], height=0.46, color=np.where(ours, BLUE, NEUTRAL))
    ax.axvline(1.0, color=AXIS, linewidth=1)
    for yi, v in zip(y, s[column]):
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", ha="left", fontsize=9, color=INK2)
    ax.set_yticks(y, [LABELS.get(m, m) for m in s["model"]], color=INK, fontsize=10)
    ax.set_xlim(0, max(1.12, s[column].max() * 1.1))
    ax.set_xlabel("Forecast error (log-scale WIS) relative to CDC baseline; lower is better", color=INK2, fontsize=9)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    handles = [Patch(color=BLUE, label="Models in this project"), Patch(color=NEUTRAL, label="CDC benchmarks")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", ncols=2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_fan(history: pd.DataFrame, fc: pd.DataFrame, locations: list[str], names: dict, path, title: str,
             weeks_back: int = 30, later: pd.DataFrame | None = None) -> None:
    """Small multiples: recent admissions plus the forecast median and 50% / 95% ranges.

    fc: long table for one model and one reference date (location, horizon, quantile, value).
    later: optional table of values observed after the forecast was made (for backtest pictures).
    """
    n = len(locations)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.9 * rows), facecolor=SURFACE, squeeze=False)
    ref = pd.Timestamp(fc["reference_date"].iloc[0])
    q = fc.assign(quantile=fc["quantile"].round(3)).pivot_table(index=["location", "horizon"], columns="quantile", values="value")
    for ax, loc in zip(axes.ravel(), locations):
        _style(ax)
        h = history[loc].dropna().iloc[-weeks_back:]
        ax.plot(h.index, h.values, color=INK, linewidth=2, solid_capstyle="round", label="Reported")
        d = q.loc[loc]
        dates = [ref + pd.Timedelta(days=7 * int(k)) for k in d.index]
        x = [h.index[-1]] + dates
        last = h.values[-1]
        ax.fill_between(x, [last] + d[0.025].tolist(), [last] + d[0.975].tolist(), color=BLUE_95, linewidth=0, label="95% range")
        ax.fill_between(x, [last] + d[0.25].tolist(), [last] + d[0.75].tolist(), color=BLUE_50, linewidth=0, label="50% range")
        ax.plot(x, [last] + d[0.5].tolist(), color=BLUE, linewidth=2, solid_capstyle="round", label="Forecast median")
        ax.scatter(dates[-1:], d[0.5].tolist()[-1:], s=36, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        if later is not None and loc in later:
            a = later[loc].dropna()
            a = a[(a.index > h.index[-1]) & (a.index <= dates[-1])]
            ax.scatter(a.index, a.values, s=30, color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=4, label="What happened")
        ax.set_title(names.get(loc, loc), loc="left", color=INK, fontsize=10, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(_compact))
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", ncols=len(labels))
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
