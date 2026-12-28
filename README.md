# Flu hospital admission forecasting

Weekly forecasts of confirmed influenza hospital admissions for the 50 US states, DC, Puerto Rico
and the US as a whole, one to four weeks ahead, in the format used by the CDC's
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub) forecasting challenge.

**Live site: https://sahillab.com/flu-forecast/** (current forecast for every state,
model comparison, track record, season replays and a live score of each week's submission).

## Trio v3.1 weekly workflow

The [Wednesday workflow](WEEKLY.md) now supports Full and Lite through the private v3.1 package. The public repository includes the integration and validation code. It keeps v2 available independently. The website labels each actual forecast by version and can [preview a local CSV](https://sahillab.com/flu-forecast/#compare) without publishing it.

With dependencies installed and the private ZIP in Downloads, run `python scripts/weekly.py` on Wednesday after the CDC update. Full is the default for this command. Use `--engine lite` or `--engine v2` for an explicit alternative. Review the file and model metadata before the usual manual hub submission. Existing v1 and v2 records remain attributed to their original versions.

## Base forecasts

The three original models and their v2 blend supply the upstream forecasts.

| Step | Technique | File |
|---|---|---|
| Late-reporting correction | Chain-ladder development factors learned from archived data snapshots | `flu/nowcast.py` |
| Bayesian | Hierarchical time-series model, fitted with NUTS (Hamiltonian Monte Carlo) in NumPyro | `flu/bayes.py` |
| Gradient boosting | LightGBM trees with a quantile loss, one model per quantile; reads ED visits | `flu/gbm.py` |
| Neural network | GRU recurrent network with a non-crossing quantile output, in JAX + Optax; reads ED visits | `flu/nn.py` |
| Ensemble | Weighted blend of the three; the width of the range is set each week from how past ranges did | `flu/calibrate.py` |

The original calibrated blend is version 2 (December 2026). Version 1, submitted for reference dates 2026-11-28 and
2026-12-05, was the plain average of the three models on uncorrected data, without ED visits.
Its code is commit `cbffbdb` and its scores are kept in `results/v1/`.

A forecast here is not one number. For every state and week it gives 23 quantiles (1% to 99%), so it
says both what is most likely and how unsure the model is.

## Version 2 replay results

Each model was replayed over three past seasons (2023-24, 2024-25, 2025-26). At every past forecast
date it was given only the data that existed that week, and its forecast was then scored against
what was eventually reported. Scores use the weighted interval score (WIS), the standard FluSight
measure; lower is better. "Relative" means divided by the CDC baseline's score, so 1.00 is the
baseline and 0.65 is 35% less error.

87 forecast dates, 17,908 scored forecasts (53 locations x 4 horizons). This is the three past
seasons plus the first eight weeks of 2026-27, replayed the same way:

| Model | WIS | Relative WIS | Relative WIS, log scale | 50% interval coverage | 95% interval coverage |
|---|---|---|---|---|---|
| **Ensemble (this project)** | 88.2 | 0.54 | 0.55 | 51% | 93% |
| Neural network | 86.4 | 0.53 | 0.55 | 44% | 89% |
| Gradient boosting | 95.5 | 0.59 | 0.58 | 39% | 85% |
| Plain average of the three | 95.4 | 0.59 | 0.57 | 46% | 90% |
| CDC ensemble of all teams | 104.9 | 0.65 | 0.64 | 53% | 90% |
| Bayesian | 125.1 | 0.77 | 0.70 | 46% | 87% |
| CDC baseline | 162.1 | 1.00 | 1.00 | 33% | 85% |

The ensemble row is an out-of-sample test: the model weights for each season are learned only
from earlier seasons, the width of the range for each week is set only from forecasts that could
already be scored that week, and the first season (2023-24) uses equal weights.

How to read this:

- Against the CDC's own ensemble of every participating team, the ensemble here has 16% less
  error on plain WIS and 13% less on the log scale, which is what the CDC ranks models by.
  Resampling the forecast dates puts the ratio of the two scores between 0.78 and 0.90 on plain
  WIS and between 0.82 and 0.92 on the log scale. It was ahead on 73% of forecast dates.
- The strictest test is the 32 forecast dates from 2025-12-20 on, where real snapshots of the ED
  data exist (see "Keeping the replay fair"). There the ratio is 0.88 on plain WIS (0.80 to 0.98)
  and 0.93 on the log scale (0.86 to 1.00).
- **This season.** On the eight forecast dates of 2026-27 that can be scored so far (10 October
  to 28 November), counting states only as the CDC's weekly table does, the replayed ensemble
  scores 0.37 on the log scale and 0.47 on plain WIS. The CDC ensemble scores 0.41 and 0.50 on
  the same forecasts; in the CDC's table of 2 December the leading model had 0.35 and the next
  three 0.39. These are replays of version 2. The forecasts actually submitted for 2026-11-28
  and 2026-12-05 were version 1, which scored 0.48 in that table.
- Most of the gain over version 1 comes from the ED-visit inputs. On the 2024-25 and 2025-26
  seasons the late-reporting correction alone cut log-scale error by about 3% and adding ED
  visits by a further 6%.
- The neural network alone is as accurate as the ensemble. What the ensemble adds is honest
  ranges: 51% and 93% coverage against 44% and 89%.
- The Bayesian model does not read ED visits and is the weakest. The blend keeps it at its
  minimum weight of 10%.

Full tables are in `results/summary_*.csv`; charts are in `results/figures/`.

![Forecast error by model, relative to the CDC baseline](results/figures/scores_overall.png)

### Why this is not yet proof

This is a replay, not a live record. The CDC ensemble made its forecasts in real time; these models
were designed afterwards by someone who could see the whole history. Specific points:

- Version 2 was designed after seeing version 1's errors on these same seasons. The ED inputs
  and the correction were each settled in one attempt rather than tuned against the scores, but
  the choice of what to build was informed by the test seasons.
- The rule for the width of the range was changed after a first attempt failed. One fixed
  widening factor per horizon, learned from past seasons, looked good on 2024-25 and 2025-26 and
  then made things worse in October and November 2026, when the ranges were already too wide
  (0.41 instead of 0.37 on the log scale). The present rule, which looks at how this season's
  ranges are doing, was written in response. Its three settings (4 weeks of prior evidence, a
  12-week half-life, a window of 4 weeks either side) are round values from the middle of a small
  grid tried on these seasons.
- Ideas tried on the scores and dropped because they did not hold up from one season to the
  next: a fixed correction to the centre of the forecast; a correction to the centre learned
  from the last few weeks; separate widening of the lower and upper halves of the range;
  training the two machine-learning models on inputs as first published instead of revised
  history; weighting training examples to match log-scale scoring; averaging 15 networks
  instead of 5.
- Before December 2025 the replay's ED data is reconstructed (see below), which may flatter the
  scores for 2023-24, 2024-25 and early 2025-26.
- The neural network's size and training length were chosen on the 2023-24 season with the
  version 1 inputs and were not changed. Gradient boosting was not tuned.
- Models were re-estimated every second forecast date in the replay of the three past seasons to
  save computing time, and every date for 2026-27. The weekly script re-estimates every time.
- 7 of 94 forecast dates are left out of the scores because the replay would have had an unfair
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

For the full weekly routine see [WEEKLY.md](WEEKLY.md). To run the original v2 steps manually after the CDC posts data on Wednesday, use the following commands.

```
python scripts/fetch_data.py                      # newest admissions and ED tables, and all snapshots
python scripts/forecast.py --engine v2             # original blend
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
# the weeks of 2026-27 replayed so far, added to the same files
for m in gbm nn bayes; do python scripts/backtest.py --model $m --start 2026-10-10 --end 2026-12-05 --append; done
python scripts/backtest.py --model baseline --no-nowcast --start 2026-10-10 --end 2026-12-05 --append
python scripts/evaluate.py        # scores, the out-of-sample ensemble, results/calibration.json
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
the log scale with weights learned from past forecasts (no model below 10%; at present 10%
Bayesian, 10% gradient boosting, 80% neural network, in `results/calibration.json`). The range
around the median is then multiplied by one factor per horizon, chosen afresh every week: the
factor that would have scored best on this season's forecasts that can already be scored (recent
weeks counting more) together with past seasons' forecasts from the same time of year (counting
as four weeks of evidence). In a steady autumn the factor falls below 1 and the ranges narrow; in
a December surge it rises. `results/spreads.csv` lists the factor used on every replayed date;
`scripts/forecast.py` prints the one it uses.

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
5. **Calibration.** Coverage is 51% and 93% against targets of 50% and 95%. The width of the
   range follows this season's record with a delay, so it will be too narrow in the first weeks
   of a sudden surge.
6. **The ensemble adds little accuracy.** Its error is the same as the neural network's alone;
   a second model as good as the network but built differently is what would lower it.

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
