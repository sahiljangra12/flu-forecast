# Trio weekly workflow

## Local setup

Use Python 3.13 in an environment with the repository requirements installed. Keep the private SahilLab-Trio-v3.1.zip in Downloads, or extract its Trio-v3.1 directory there. For another location, set TRIO_V31_HOME to the absolute path of the ZIP or folder. No upload to GitHub or API token is needed to run the model. The loader verifies the three model modules against the release hashes.

## Wednesday

Run from the repository root after the CDC posts the new data. The scheduled season ends May 26, 2027. The deadline is 11 pm US Eastern. Leave time for the model fits and hub validation.

```bash
python scripts/weekly.py
```

This command selects **v3.1 Full**, refreshes the data, checks the reference week, fits the original three components, computes the v2 control and runs the v3.1 adjustments locally. It verifies all 53 locations, four horizons, 23 quantiles and the submission window. It stops if the model is missing, an output already exists, or validation fails. It never posts forecasts or pushes code.

- Select Lite explicitly with `python scripts/weekly.py --engine lite`.
- Select the original v2 blend explicitly with `python scripts/weekly.py --engine v2`. Review the problem before falling back. Never replace an existing submission.
- If the CDC data are stale, wait for the release and rerun. Inspect any warnings from fetch_data.py. A missing Wednesday admissions snapshot stops v3.1.
- The older `python scripts/forecast.py` command assumes that data were refreshed first. It retains v2 by default unless a private path is provided through TRIO_V31_HOME or --v31-home. Specify --engine full, lite or v2 to require that exact release.

## Review and submit

1. Inspect the selected version, plot and CDC file in results/submissions/. The all-models table retains the upstream **ensemble** as the v2 control. A v3.1 run also contains either **trio_v31** or **trio_v31_lite**. Only the corresponding selected forecast goes in the team CSV. To compare medians, open the all-models table at the [local preview](https://sahillab.com/flu-forecast/#compare). The browser reads it locally.
2. On a method change, review current CDC guidance and update the hub metadata for the actual version, methods and effective reference date before submitting. The existing hub_metadata file describes v2. Keep the registered SahilLab-Trio identifier. Confirm any open method-change questions with the FluSight coordinators.
3. Run `python scripts/check_submission.py results/submissions/<date>-SahilLab-Trio.csv` immediately before sending. Require OK. In sahiljangra12/FluSight-forecast-hub create the branch `SahilLab-Trio-<date>` from current main. Add the single team CSV as `model-output/SahilLab-Trio/<date>-SahilLab-Trio.csv`. Send the usual pull request to cdcepi/FluSight-forecast-hub main. Follow the hub validation check. Never send the all-models CSV, test runs or private package.
4. After submitting, run `python scripts/build_site.py`. Check that the correct week and version appear. The build verifies the selected stream against the team CSV, and leaves the v2 replay separate. Commit the team's three weekly outputs, refreshed data including dated snapshots, and docs/data to this project. Inspect the staged paths before pushing. Keep the original archive intact.

## Offline rehearsal

The following uses the existing weekly components on a checkout whose latest observation is December 19, 2026. For later checkouts substitute the current saved component date. Change the trial directory on repeated runs. This check does not train the three upstream models or send files. The live submission clock is checked separately.

```bash
python scripts/forecast.py --engine full --v31-home "$HOME/Downloads/SahilLab-Trio-v3.1.zip" \
  --reuse-components results/submissions/2026-12-26-all-models.csv \
  --out-dir .trio-trials/full
```

Use the [hub calendar](https://github.com/cdcepi/FluSight-forecast-hub) and [submission guidance](https://github.com/cdcepi/FluSight-forecast-hub/blob/main/model-output/README.md) for dates and eligibility. The 75% rule applies to available hospital admission quantile targets excluding horizon −1.

## Friday

Run `python scripts/fetch_rank.py` after CDC publishes the new hospitalization report. Verify the report date and commit docs/data/cdc_rank.json. Scores on the website come from the saved week and the CDC report. Local previews do not change them.
