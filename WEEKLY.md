# Weekly submission routine

Every Wednesday during the season (last due date 26 May 2027). The CDC posts the new week of
data around midday Eastern; forecasts are due by 11 PM Eastern and late ones are not accepted.

1. `pip install -r requirements.txt`
2. `python scripts/fetch_data.py`. The newest week must end on the Saturday just gone. If it
   does not, the CDC has not posted yet: wait and try again. It also refreshes the ED-visit table
   and the archive of weekly snapshots (a 100 MB download; if that fails it says so and carries on).
3. `python scripts/forecast.py`. The reference date is the coming Saturday. This writes
   `results/submissions/<date>-SahilLab-Trio.csv`, `<date>-all-models.csv` and `<date>-forecast.png`.
   It prints the late-reporting correction it applied, the model weights and the range width it
   chose from this season's record; it must not print a warning that `results/calibration.json`
   is missing. The width is read from the stored replay in `results/` and from the
   `<date>-all-models.csv` files of earlier weeks, so keep committing those files.
4. `python scripts/check_submission.py results/submissions/<date>-SahilLab-Trio.csv` must print `OK`.
5. In the fork `sahiljangra12/FluSight-forecast-hub`, make a branch `SahilLab-Trio-<date>` from
   `main`, add the file as `model-output/SahilLab-Trio/<date>-SahilLab-Trio.csv` and push it.
6. Open a pull request from that branch to `cdcepi/FluSight-forecast-hub` `main`, titled
   `Add SahilLab-Trio forecast for <date>`.
7. Wait for the hub's "Hub Submission Validation" check on the pull request. Fix and push again
   if it fails. A CDC maintainer merges it afterwards.
8. `python scripts/build_site.py` to refresh the website data in `docs/data/`.
9. Commit the three output files, the refreshed `data/hosp_final.csv` and `docs/` to this repo.
   GitHub Pages republishes https://sahiljangra12.github.io/flu-forecast/ within a minute or two.

To stay in the CDC's end-of-season evaluation a model must submit at least 75% of the season's
weeks. The first seven weeks of 2026-27 were missed, so at most one more can be.

## Friday: CDC ranking

Every Friday afternoon (Eastern) the CDC FluSight team updates the hub's `reports/` folder with
its weekly evaluation. `python scripts/fetch_rank.py` downloads the newest
`Flu_Hospitalizations_Forecasts_WIS_*.html`, takes Trio's row from the season table and writes
`docs/data/cdc_rank.json`. Commit that file and the site's Live record section shows the new rank.
The rank is Trio's position in the CDC's season table, which is ordered by weighted interval
score relative to the CDC baseline (lower is better).
