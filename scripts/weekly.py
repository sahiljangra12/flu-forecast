"""Run the Wednesday forecast and local checks, leaving hub publication to the team."""
import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flu.weekly import install_private


def current_reference(now):
    today = now.date()
    if (today.weekday() != 2 or not "2026-10-07" <= str(today) <= "2027-05-26"
            or now >= now.replace(hour=23, minute=0, second=0, microsecond=0)):
        raise ValueError("Use the weekly command on a season Wednesday before 11 pm Eastern.")
    return today + timedelta(days=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=["full", "lite", "v2"], default="full")
    ap.add_argument("--v31-home", type=Path, default=os.getenv("TRIO_V31_HOME"))
    args = ap.parse_args()
    ref = current_reference(datetime.now(ZoneInfo("America/New_York")))
    out = ROOT / "results" / "submissions"
    if list(out.glob(f"{ref}-*")):
        raise SystemExit(f"Existing files for {ref}. Check the archive before retrying.")
    if not (ROOT / "results" / "calibration.json").is_file():
        raise SystemExit("Missing calibration.json")
    forecast_args = ["--reference-date", str(ref), "--engine", args.engine]
    if args.engine != "v2":
        if not args.v31_home:
            args.v31_home = Path.home() / "Downloads" / "SahilLab-Trio-v3.1.zip"
            if not args.v31_home.exists():
                args.v31_home = args.v31_home.with_name("Trio-v3.1")
        if not args.v31_home.exists():
            ap.error("Pass --v31-home with the v3.1 ZIP or extracted folder. Use --engine v2 for the original blend.")
        with TemporaryDirectory() as folder:
            install_private(args.v31_home, Path(folder))
        forecast_args += ["--v31-home", str(args.v31_home.resolve())]

    def run(name, *params):
        subprocess.run([sys.executable, str(ROOT / "scripts" / name), *params], cwd=ROOT, check=True)

    run("fetch_data.py")
    last = pd.read_csv(ROOT / "data" / "hosp_final.csv", usecols=["date"]).date.max()
    if last != str(ref - timedelta(days=7)):
        raise SystemExit(f"CDC data end on {last}. Wait for the Wednesday release.")
    run("forecast.py", *forecast_args)
    target = out / f"{ref}-SahilLab-Trio.csv"
    run("check_submission.py", str(target))
    print(f"Ready for review: {target}. No files sent to the CDC. See WEEKLY.md.")


if __name__ == "__main__":
    main()
