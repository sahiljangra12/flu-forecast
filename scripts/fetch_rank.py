"""Read Trio's standing from the CDC FluSight weekly evaluation report.

Usage:
    python scripts/fetch_rank.py                 # download the newest report from the CDC hub
    python scripts/fetch_rank.py REPORT.html     # or read a report that is already on disk
    python scripts/fetch_rank.py REPORT.html --name "Flu_Hospitalizations_Forecasts_WIS_02 December 2026.html"

Every Friday the CDC FluSight team publishes an HTML report in the hub's reports/ folder
(Flu_Hospitalizations_Forecasts_WIS_<day month year>.html). Its "Forecast Accuracy" tables list
every model, ordered by weighted interval score relative to the CDC baseline (lower is better).
This script takes Trio's row from those tables and writes docs/data/cdc_rank.json, which the
website shows in its Live record section. It keeps one line of history per report.

The rank is Trio's position in the CDC's season table, exactly as the CDC orders it.
Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data" / "cdc_rank.json"
MODEL = "SahilLab-Trio"
HUB = "cdcepi/FluSight-forecast-hub"
API = f"https://api.github.com/repos/{HUB}/contents/reports"
RAW = f"https://raw.githubusercontent.com/{HUB}/main/reports/"
REPORTS_URL = f"https://github.com/{HUB}/tree/main/reports"
PREFIX = "Flu_Hospitalizations_Forecasts_WIS_"


def report_date(name: str) -> dt.date | None:
    """Date in a report file name such as '..._WIS_02 December 2026.html'."""
    m = re.search(r"WIS_(\d{1,2})[ _]([A-Za-z]+)[ _](\d{4})", name)
    if not m:
        return None
    try:
        return dt.datetime.strptime(" ".join(m.groups()), "%d %B %Y").date()
    except ValueError:
        return None


def _open(url: str, timeout: int, method: str = "GET"):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "flu-forecast"}, method=method),
                                  timeout=timeout)


def newest_name() -> str:
    """File name of the newest hospital-admissions WIS report in the hub."""
    try:  # the folder listing, when the GitHub API is reachable
        with _open(API, 60) as r:
            names = [f["name"] for f in json.load(r)
                     if f["name"].startswith(PREFIX) and f["name"].endswith(".html") and report_date(f["name"])]
        if names:
            return max(names, key=report_date)
    except OSError:
        pass
    # otherwise try the file name for each of the last few weeks of dates, newest first
    today = dt.date.today()
    for back in range(0, 29):
        name = f"{PREFIX}{(today - dt.timedelta(days=back)).strftime('%d %B %Y')}.html"
        try:
            with _open(RAW + urllib.parse.quote(name), 30, method="HEAD"):
                return name
        except urllib.error.HTTPError:
            continue
    sys.exit("No hospital-admissions WIS report from the last four weeks found in the hub's reports/ folder.")


def download_latest() -> tuple[str, str]:
    """Newest hospital-admissions WIS report in the hub: (file name, html)."""
    name = newest_name()
    with _open(RAW + urllib.parse.quote(name), 300) as r:
        return name, r.read().decode("utf-8", errors="replace")


def strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(s))).strip()


def accuracy_tables(page: str) -> list[dict]:
    """Every 'Forecast Accuracy' table in the report as {label, columns, rows}."""
    heads = [(m.start(), m.group(1), strip_tags(m.group(2)))
             for m in re.finditer(r"<h([1-4])[^>]*>(.*?)</h\1>", page, flags=re.S)]

    def section(pos: int) -> tuple[str, str]:
        window = sub = ""
        for p, level, name in heads:
            if p > pos:
                break
            if level in ("1", "2"):
                window, sub = name, ""
            else:
                sub = name
        return window, sub

    tables = []
    for m in re.finditer(r'<script type="application/json" data-for="[^"]+">(.*?)</script>', page, flags=re.S):
        try:
            x = json.loads(m.group(1)).get("x", {})
        except json.JSONDecodeError:
            continue
        if not isinstance(x, dict) or "data" not in x or "container" not in x:
            continue
        window, sub = section(m.start())
        if sub != "Forecast Accuracy":
            continue
        cols = [strip_tags(c) for c in re.findall(r"<th[^>]*>(.*?)</th>", x["container"], flags=re.S)]
        data = x["data"]
        if len(cols) != len(data) or not data:
            continue
        rows = [dict(zip(cols, vals)) for vals in zip(*data)]
        tables.append({"label": window, "columns": cols, "rows": rows})
    return tables


def summarise(table: dict) -> dict | None:
    """Trio's line in one table, plus the CDC ensemble, the CDC baseline and the leader."""
    rows = table["rows"]
    names = [r.get("Model") for r in rows]
    if MODEL not in names:
        return None
    key = "Log Relative WIS"
    i = names.index(MODEL)
    me = rows[i]

    def num(row, col):
        v = row.get(col)
        return float(v) if isinstance(v, (int, float)) else None

    def ref(name):
        if name not in names:
            return None
        j = names.index(name)
        return {"rank": j + 1, "rel_wis": num(rows[j], "Relative WIS")}

    locdate = next((c for c in table["columns"] if c.startswith("Number of Forecasts Submitted (Location")), None)
    count_col = locdate or "Number of Forecasts Submitted"
    out = {
        "label": table["label"],
        "rank": i + 1,
        "models": len(rows),
        "rel_wis": num(me, "Relative WIS"),
        "log_rel_wis": num(me, key),
        "cov50": num(me, "50% Coverage (%)"),
        "cov95": num(me, "95% Coverage (%)"),
        "ensemble": ref("FluSight-ensemble"),
        "baseline": ref("FluSight-baseline"),
        "best": {"model": names[0], "rel_wis": num(rows[0], "Relative WIS")},
        "beat_baseline": sum(1 for r in rows if (num(r, "Relative WIS") or 9) < 1),
    }
    mine = num(me, key)
    if mine is not None:
        vals = [num(r, key) for r in rows]
        out["better"] = sum(1 for v in vals if v is not None and v < mine)
        out["tied"] = sum(1 for v in vals if v == mine) - 1
    weeks = re.search(r"EW\s*(\d+)\s*-\s*EW\s*(\d+)", table["label"])
    if weeks:
        out["epiweeks"] = [int(weeks.group(1)), int(weeks.group(2))]
    # weeks counted: forecasts per location and reference date, divided by locations
    n, locs = num(me, count_col), num(me, "Number of Locations Submitted")
    if locdate and n and locs:
        out["weeks_scored"] = round(n / locs)
        if "FluSight-ensemble" in names:
            e = rows[names.index("FluSight-ensemble")]
            en, el = num(e, count_col), num(e, "Number of Locations Submitted")
            if en and el:
                out["weeks_total"] = round(en / el)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", nargs="?", help="report HTML on disk (default: download the newest)")
    ap.add_argument("--name", help="original file name of the report, when the file on disk was renamed")
    args = ap.parse_args()

    if args.report:
        name = args.name or Path(args.report).name
        page = Path(args.report).read_text(encoding="utf-8", errors="replace")
    else:
        try:
            name, page = download_latest()
        except OSError as e:
            sys.exit(f"Could not download the report from the CDC hub ({e}). "
                     "Save the newest reports/Flu_Hospitalizations_Forecasts_WIS_*.html and pass its path.")

    date = report_date(name)
    if date is None:  # fall back to the date printed in the report's title block
        m = re.search(r'<h4 class="date">(.*?)</h4>', page, flags=re.S)
        try:
            date = dt.datetime.strptime(strip_tags(m.group(1)), "%B %d, %Y").date() if m else None
        except ValueError:
            date = None
    if date is None:
        sys.exit(f"Could not read the report date from '{name}'. Pass --name with the hub file name.")

    tables = [s for s in map(summarise, accuracy_tables(page)) if s]
    season = next((t for t in tables if t["label"].lower().startswith("season")), None)
    if season is None:
        sys.exit(f"{MODEL} is not in the season table of {name}; nothing written.")

    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    history = {h["report_date"]: h for h in old.get("history", [])}
    history[date.isoformat()] = {"report_date": date.isoformat(), "rank": season["rank"],
                                 "models": season["models"], "rel_wis": season["rel_wis"]}
    out = {
        "model": MODEL,
        "report_date": date.isoformat(),
        "report_file": name,
        "reports_url": REPORTS_URL,
        "checked": dt.date.today().isoformat(),
        "season": season,
        "windows": [{k: t.get(k) for k in ("label", "rank", "models", "rel_wis")}
                    for t in tables if t is not season],
        "history": [history[k] for k in sorted(history)],
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{MODEL}: rank {season['rank']} of {season['models']} in '{season['label']}', "
          f"relative WIS {season['rel_wis']} (CDC report of {date.isoformat()}). "
          f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
