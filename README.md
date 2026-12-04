# Flu hospital admission forecasting

Weekly forecasts of confirmed influenza hospital admissions for the 50 US states, DC, Puerto Rico
and the US as a whole, one to four weeks ahead, in the format used by the CDC's
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub) forecasting challenge.

**Live site: https://sahiljangra12.github.io/flu-forecast/** (current forecast for every state,
model comparison, track record, season replays and a live score of each week's submission).

Three different kinds of model make the forecast, and a weighted blend of them is the final answer:

| Step | Technique | File |
|---|---|---|
| Late-reporting correction | Chain-ladder development factors learned from archived data snapshots | `flu/nowcast.py` |
| Bayesian | Hierarchical time-series model, fitted with NUTS (Hamiltonian Monte Carlo) in NumPyro | `flu/bayes.py` |
| Gradient boosting | LightGBM trees with a quantile loss, one model per quantile; reads ED visits | `flu/gbm.py` |
| Neural network | GRU recurrent network with a non-crossing quantile output, in JAX + Optax; reads ED visits | `flu/nn.py` |
| Ensemble | Weighted blend of the three, with the range width calibrated on past errors | `flu/calibrate.py` |

This is version 2 (December 2026). Version 1, submitted for reference dates 2026-11-28 and
2026-12-05, was the plain average of the three models on uncorrected data, without ED visits.
Its code is the git tag `trio-v1` and its scores are kept in `results/v1/`.

A forecast here is not one number. For every state and week it gives 23 quantiles (1% to 99%), so it
says both what is most likely and how unsure the model is.

## Results

Each model was replayed over three past seasons (2023-24, 2024-25, 2025-26). At every past forecast
date it was given only the data that existed that week, and its forecast was then scored against
what was eventually reported. Scores use the weighted interval score (WIS), the standard FluSight
measure; lower is better. "Relative" means divided by the CDC baseline's score, so 1.00 is the
baseline and 0.65 is 35% less error.

78 forecast dates, 16,530 scored forecasts (53 locations x 4 horizons):

| Model | WIS | Relative WIS | Relative WIS, log scale | 50% interval coverage | 95% interval coverage |
|---|---|---|---|---|---|
| **Ensemble (this project)** | 91.1 | 0.55 | 0.56 | 48% | 93% |
| Neural network | 90.3 | 0.54 | 0.56 | 42% | 89% |
| Gradient boosting | 98.5 | 0.59 | 0.59 | 39% | 84% |
| Plain average of the three | 99.7 | 0.60 | 0.58 | 45% | 89% |
| CDC ensemble of all teams | 110.0 | 0.66 | 0.65 | 52% | 89% |
| Bayesian | 131.6 | 0.79 | 0.72 | 45% | 86% |
| CDC baseline | 166.4 | 1.00 | 1.00 | 34% | 84% |

The ensemble row is an out-of-sample test: each season is blended and calibrated with parameters
learned only from earlier seasons, and the first season (2023-24) is the plain average.

How to read this:

- Version 2 has 18% less error than version 1 on plain WIS and 11% less on log-scale WIS, on the
  same forecasts. The CDC ranks models on the log scale.
- Against the CDC's own ensemble of every participating team, the ensemble here has 17% less
  error on plain WIS and 14% less on the log scale. Resampling the forecast dates puts the ratio
  of the two scores between 0.77 and 0.89 on plain WIS and between 0.81 and 0.91 on the log scale.
  It was ahead on 73% of forecast dates.
- The strictest test is the 24 forecast dates from 2025-12-20 on, where real snapshots of the ED
  data exist (see "Keeping the replay fair"). There the ratio is 0.88 on plain WIS (0.80 to 0.99)
  and 0.94 on the log scale (0.86 to 1.01), so the lead is smaller and on the log scale not yet
  beyond doubt.
- Most of the gain comes from the ED-visit inputs. On the 2024-25 and 2025-26 seasons the
  late-reporting correction alone cut log-scale error by about 3%; adding ED visits cut it by a
  further 6%, and the blend and calibration by a further 6%.
- The neural network alone is as accurate as the ensemble. The ensemble's advantage is honest
  ranges: 48% and 93% coverage against 42% and 89%.
- The Bayesian model does not read ED visits and is now clearly the weakest. The blend keeps it
  at its minimum weight of 10%.

Full tables are in `results/summary_*.csv`; charts are in `results/figures/`.

![Forecast error by model, relative to the CDC baseline](results/figures/scores_overall.png)

### Why this is not yet proof

This is a replay, not a live record. The CDC ensemble made its forecasts in real time; these models
were designed afterwards by someone who could see the whole history. Specific points:

- Version 2 was designed after seeing version 1's errors on these same seasons. The ED inputs,
  the correction and the form of the blend were each settled in one attempt rather than tuned
  against the scores, and the blend's numbers are learned out of sample, but the choice of what to
  build was informed by the test seasons.
- Two ideas were tried on the scores and dropped: a correction to the centre of the forecast and
  separate widening of the lower and upper halves of the range. Both helped in 2024-25 and hurt
  in 2025-26.
- Before December 2025 the replay's ED data is reconstructed (see below), which may flatter the
  scores for 2023-24, 2024-25 and early 2025-26.
- The neural network's size and training length were chosen on the 2023-24 season with the
  version 1 inputs and were not changed. Gradient boosting was not tuned.
- Models were re-estimated every second forecast date in the replay to save computing time. The
  weekly script re-estimates every time.
- 7 of 85 forecast dates are left out of the scores because the replay would have had an unfair
  advantage on them (see "Keeping the replay fair").

The real test is submitting forecasts each week and seeing the CDC's own evaluation. The site
shows the model's place in the CDC's season table (`scripts/fetch_rank.py`).

## Running it

Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a Mac, LightGBM may also need `brew install libomp`.

Each week, after the CDC updates its data on Wednesday (the full routine is in `WEEKLY.md`):

```
python scripts/fetch_data.py                      # newest admissions and ED tables, and all snapshots
python scripts/forecast.py                        # team SahilLab, model Trio by default
python scripts/check_submission.py results/submissions/<date>-SahilLab-Trio.csv
```

This writes to `results/submissions/`:

- `<date>-SahilLab-Trio.csv`, the file in FluSight's format (integer counts, 23 quantiles, horizons 0 to 3)
- `<date>-all-models.csv`, the same forecast from each model separately
- `<date>-forecast.png`, a chart for the US, Maryland and the four largest states

`scripts/forecast.py --out-dir some/folder` makes a trial forecast without touching the record of
what was submitted.

To repeat the replay and scoring (about 45 minutes on a laptop, mostly the Bayesian model):

```
python scripts/backtest.py --model baseline --no-nowcast
python scripts/backtest.py --model gbm   --refit-every 2
python scripts/backtest.py --model nn    --refit-every 2
python scripts/backtest.py --model bayes --refit-every 2
python scripts/evaluate.py        # scores, the out-of-sample ensemble and results/calibration.json
python scripts/make_figures.py
```

`--no-nowcast` and `--no-ed` switch off the late-reporting correction and the ED inputs, to
measure what each adds.

To rebuild the archived snapshots and CDC benchmark forecasts in `data/` from scratch:

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/cdcepi/FluSight-forecast-hub.git
cd FluSight-forecast-hub
git sparse-checkout set target-data auxiliary-data model-output/FluSight-baseline model-output/FluSight-ensemble
cd ..
python scripts/prepare_data.py FluSight-forecast-hub
```

## How the models work

All models work on the fourth root of the weekly admission rate per 100,000 people (with half an
admission added first). This keeps the noise at a similar size in large and small states. Forecasts
are turned back into counts at the end.

**Late-reporting correction (`flu/nowcast.py`).** Hospitals keep reporting after the CDC first
publishes a week. Since the CDC moved publication to Wednesdays, the newest week has been revised
up by about 10% on average, and by 2% to 27% depending on the state. From the archived snapshots
the code learns how much a value grows between being `a` and `a + 1` weeks old (chain-ladder
development factors), with recent weeks weighted more and small states pulled towards the
all-state factor. The newest eight weeks are scaled up by what is still expected to arrive before
any model sees them. The same is done for the ED series.

**ED visits.** The second input series is flu's share of all emergency-department visits (NSSP),
which the FluSight hub publishes for every state except Puerto Rico. It turns before admissions
do: on final data, in season, the admissions' own recent changes explain about 10% of next week's
change in admissions, and about 40% once this week's change in the ED share is added.

**Bayesian (`flu/bayes.py`).** Each location's week-to-week change depends on its own last two
changes, last week's national change, a seasonal pattern shared by all locations, and a shock
shared by all locations in that week. The momentum, national-link and noise parameters differ by
location but are drawn from common distributions whose centre and spread are learned, so small
noisy states borrow strength from the rest. Noise is Student-t. Forecasts are simulated forward
from every posterior draw, so they include both parameter uncertainty and future noise.

**Gradient boosting (`flu/gbm.py`).** Inputs are the last eight weekly changes, the last three
national changes, the current level, time of year, population, how far the location is below its
season peak, the last three changes and the level of the location's ED share, the last two
national ED changes, and the number of weeks ahead. The target is the change over that many weeks. One
model is trained for each of the 23 quantiles, on every location and week in the history.

**Neural network (`flu/nn.py`).** A GRU reads the last eight weekly changes in order. Its summary
is joined with the same extra inputs as above, passed through two dense layers with dropout, and
mapped to 23 quantiles for each of the four weeks. The output is a median plus positive steps
outward, so quantiles can never cross. Five networks are trained from different random starts and
averaged.

**Ensemble (`flu/calibrate.py`).** For each horizon the three models' quantiles are averaged on
the log scale with weights learned from past forecasts (no model below 10%), and the range around
the median is widened by one learned factor. The weights and factors minimise past WIS, averaging
the log-scale and count-scale scores. Learned from all three seasons, the neural network gets 72%
to 80% of the weight and the ranges are widened by 21% to 39%; these numbers are in
`results/calibration.json`.

**Baseline (`flu/baseline.py`).** Flat line at the last value, with uncertainty from each
location's past week-to-week changes. It reproduces the CDC baseline's score to within 2%, which
is a check that the data and scoring here match the CDC's.

## Keeping the replay fair

- **Only data that existed.** Hospital counts are revised after first release. The replay uses the
  hub's archived weekly snapshots, so each forecast sees the preliminary numbers a forecaster had,
  and the late-reporting correction at each date learns only from revisions published by then.
- **ED data before December 2025.** The hub archived ED snapshots only from 2025-12-17. For earlier
  forecast dates the replay takes the final ED table cut off at that week and gives its two newest
  weeks errors drawn from the errors that corrected first releases actually had once snapshots
  exist (each location draws from its own). This is a reconstruction, not the real first release,
  which is why the scores from 2025-12-20 on are reported separately.
- **Dates dropped.** On four dates no snapshot was archived and the stand-in already contained a
  week of revisions; on those dates the replay beat the CDC ensemble by a wide margin, which is the
  sign of an unfair advantage. Before 2023-11-04 forecasters had data only up to two weeks before the reference
  date, while this replay always uses one. All seven dates are excluded from the scores.
- **Voluntary reporting gap.** Hospitals were not required to report between May and October 2024,
  so those weeks are treated as missing.
- **Same questions for every model.** Only forecast tasks answered by every model are scored.

## Known weaknesses and next steps

1. **Turning points.** The ED signal helps, but the median forecast still ran below the
   late-December 2025 surge (see `results/figures/example_forecast_2025-12-20.png`). Lab
   positivity or wastewater data could give earlier warning.
2. **The Bayesian model.** It does not use ED visits and its forecasts cannot be driven by an
   outside series without also forecasting that series. Adding ED visits as a regressor, with a
   simple model for their path, is the clearest way to make all three models pull their weight.
3. **Season-to-season bias.** In 2024-25 every model ran low all season; in 2025-26 none did. A
   correction that adapts within a season was not attempted.
4. **More history.** The models learn from 2022 onwards only. Other flu surveillance series go
   back much further and could be used to pre-train the boosting and neural models.
5. **Calibration.** Coverage is 48% and 93% against targets of 50% and 95%; national forecasts
   are less well calibrated than state forecasts (37% and 91%).

## Entering FluSight

The 2026-27 challenge runs from 7 October 2026 to 26 May 2027. Forecasts are due by 11 PM Eastern
every Wednesday and are submitted as a pull request to the hub on GitHub. Late forecasts are not
accepted, and the window for a given Saturday reference date opens the Sunday before.

This project enters as team `SahilLab`, model `Trio`:

1. `hub_metadata/SahilLab-Trio.yml` goes into the hub's `model-metadata/` folder, first with the
   first forecast and again whenever the method changes. It is public and lists the contributor's
   name, affiliation and email.
2. Each week the forecast file goes into `model-output/SahilLab-Trio/`.
3. The hub checks every pull request automatically; `scripts/check_submission.py` runs the main
   checks beforehand.

A model needs to submit at least 75% of the season's hospital admission targets to be included
in the CDC's end-of-season evaluation.

## Website

`docs/` is the project website, served by GitHub Pages from the `main` branch. `scripts/build_site.py`
writes its data to `docs/data/` from `data/` and `results/`. In the browser the site also reads the
newest CDC admissions data, the SahilLab-Trio submissions and the CDC ensemble straight from the
FluSight hub, so new data is shown and submissions are scored as soon as the CDC posts them.

## Data

All data comes from the [CDC FluSight forecast hub](https://github.com/cdcepi/FluSight-forecast-hub)
(admissions originally from the NHSN Hospital Respiratory Dataset). `data/official_forecasts.parquet`
holds the hub's FluSight-baseline and FluSight-ensemble forecasts, which the CDC FluSight team
publishes under CC-BY-4.0; they are used here only as benchmarks. The hub asks anyone using its
forecast data in research or publications to contact flusight@cdc.gov about attribution.
