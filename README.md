# Flu hospital admission forecasting

Weekly forecasts of confirmed influenza hospital admissions for the 50 US states, DC, Puerto Rico
and the US as a whole, one to four weeks ahead, in the format used by the CDC's
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub) forecasting challenge.

**Live site: https://sahiljangra12.github.io/flu-forecast/** (current forecast for every state,
model comparison, track record, season replays and a live score of each week's submission).

Three different kinds of model make the forecast, and their average is the final answer:

| Model | Technique | File |
|---|---|---|
| Bayesian | Hierarchical time-series model, fitted with NUTS (Hamiltonian Monte Carlo) in NumPyro | `flu/bayes.py` |
| Gradient boosting | LightGBM trees with a quantile loss, one model per quantile | `flu/gbm.py` |
| Neural network | GRU recurrent network with a non-crossing quantile output, in JAX + Optax | `flu/nn.py` |
| Ensemble | Plain average of the three models' quantiles | `scripts/forecast.py` |

A forecast here is not one number. For every state and week it gives 23 quantiles (1% to 99%), so it
says both what is most likely and how unsure the model is.

## Results

Each model was replayed over three past seasons (2023-24, 2024-25, 2025-26). At every past forecast
date it was given only the data that existed that week, and its forecast was then scored against
what was eventually reported. Scores use the weighted interval score (WIS), the standard FluSight
measure; lower is better. "Relative" means divided by the CDC baseline's score, so 1.00 is the
baseline and 0.65 is 35% less error.

78 forecast dates, 16,522 scored forecasts (53 locations x 4 horizons):

| Model | WIS | Relative WIS | Relative WIS, log scale | 50% interval coverage | 95% interval coverage |
|---|---|---|---|---|---|
| **Ensemble (this project)** | 111.6 | 0.67 | 0.63 | 44% | 88% |
| CDC ensemble of all teams | 110.0 | 0.66 | 0.65 | 52% | 89% |
| Neural network | 114.3 | 0.69 | 0.65 | 41% | 87% |
| Gradient boosting | 116.0 | 0.70 | 0.65 | 37% | 83% |
| Bayesian | 128.8 | 0.77 | 0.73 | 45% | 86% |
| CDC baseline | 166.5 | 1.00 | 1.00 | 34% | 84% |

How to read this:

- The ensemble is about level with the CDC's own ensemble of every participating team. It is 1.4%
  worse on plain WIS and 3.5% better on log-scale WIS. Resampling the forecast dates puts the ratio
  of the two scores between 0.93 and 1.11 on plain WIS and between 0.91 and 1.03 on the log scale,
  so the two cannot be told apart.
- The neural network and gradient boosting are close to each other. The Bayesian model is clearly
  the weakest of the three, but still beats the baseline by about a quarter. Adding it to the
  ensemble leaves accuracy about the same and improves the ensemble's coverage.
- All three models are overconfident: their 50% ranges contain the truth about 37-45% of the time
  and their 95% ranges about 83-88%.
- Against the CDC ensemble, the ensemble here is weakest in the first week (horizon 0, 9% worse on
  WIS) and strongest three weeks ahead (4% better). It also misses sharp turns such as the
  late-December surge (see `results/figures/example_forecast_2025-12-20.png`).

Full tables are in `results/summary_*.csv`; charts are in `results/figures/`.

![Forecast error by model, relative to the CDC baseline](results/figures/scores_overall.png)

### Why this is not yet proof

This is a replay, not a live record. The CDC ensemble made its forecasts in real time; these models
were designed afterwards by someone who could see the whole history. Specific points:

- The neural network's size and training length were chosen on the 2023-24 season, so only 2024-25
  and 2025-26 are clean tests for it. Gradient boosting was not tuned.
- The Bayesian model was changed once after its first full replay: one fit had failed to converge,
  so the priors on two scale parameters were tightened away from zero and a failed fit is now
  re-run automatically. Its scores on the other dates changed little.
- Models were re-estimated every second forecast date in the replay to save computing time. The
  weekly script re-estimates every time.
- 7 of 85 forecast dates are left out of the scores because the replay would have had an unfair
  advantage on them (see "Keeping the replay fair").

The real test is submitting forecasts each week and seeing the CDC's own evaluation.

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
python scripts/fetch_data.py                      # newest admissions table
python scripts/forecast.py                        # team SahilLab, model Trio by default
python scripts/check_submission.py results/submissions/<date>-SahilLab-Trio.csv
```

This writes to `results/submissions/`:

- `<date>-SahilLab-Trio.csv`, the file in FluSight's format (integer counts, 23 quantiles, horizons 0 to 3)
- `<date>-all-models.csv`, the same forecast from each model separately
- `<date>-forecast.png`, a chart for the US, Maryland and the four largest states

To repeat the replay and scoring (about 45 minutes on a laptop, mostly the Bayesian model):

```
python scripts/backtest.py --model baseline
python scripts/backtest.py --model gbm   --refit-every 2
python scripts/backtest.py --model nn    --refit-every 2
python scripts/backtest.py --model bayes --refit-every 2
python scripts/evaluate.py
python scripts/make_figures.py
```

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

**Bayesian (`flu/bayes.py`).** Each location's week-to-week change depends on its own last two
changes, last week's national change, a seasonal pattern shared by all locations, and a shock
shared by all locations in that week. The momentum, national-link and noise parameters differ by
location but are drawn from common distributions whose centre and spread are learned, so small
noisy states borrow strength from the rest. Noise is Student-t. Forecasts are simulated forward
from every posterior draw, so they include both parameter uncertainty and future noise.

**Gradient boosting (`flu/gbm.py`).** Inputs are the last eight weekly changes, the last three
national changes, the current level, time of year, population, how far the location is below its
season peak, and the number of weeks ahead. The target is the change over that many weeks. One
model is trained for each of the 23 quantiles, on every location and week in the history.

**Neural network (`flu/nn.py`).** A GRU reads the last eight weekly changes in order. Its summary
is joined with the same extra inputs as above, passed through two dense layers with dropout, and
mapped to 23 quantiles for each of the four weeks. The output is a median plus positive steps
outward, so quantiles can never cross. Five networks are trained from different random starts and
averaged.

**Baseline (`flu/baseline.py`).** Flat line at the last value, with uncertainty from each
location's past week-to-week changes. It reproduces the CDC baseline's score to within 2%, which
is a check that the data and scoring here match the CDC's.

## Keeping the replay fair

- **Only data that existed.** Hospital counts are revised after first release; the newest week is
  typically about 5% too low at first and sometimes much more. The replay uses the
  hub's archived weekly snapshots, so each forecast sees the preliminary numbers a forecaster had.
- **Dates dropped.** On four dates no snapshot was archived and the stand-in already contained a
  week of revisions; on those dates the replay beat the CDC ensemble by a wide margin, which is the
  sign of an unfair advantage. Before 2023-11-04 forecasters had data only up to two weeks before the reference
  date, while this replay always uses one. All seven dates are excluded from the scores.
- **Voluntary reporting gap.** Hospitals were not required to report between May and October 2024,
  so those weeks are treated as missing.
- **Same questions for every model.** Only forecast tasks answered by every model are scored.

## Known weaknesses and next steps

1. **First-week accuracy.** The CDC ensemble is about 9% better on WIS at horizon 0. The newest week of
   data is under-reported when first released; a correction for that is the most obvious gain.
2. **Calibration.** Ranges are too narrow. Widening them with a correction learned from past
   forecast errors (conformal calibration) is the standard fix.
3. **Turning points.** None of the models sees a peak coming. Extra signals that lead hospital
   admissions (emergency department visits, which are in the hub, or lab positivity) should help.
4. **More history.** The models learn from 2022 onwards only. Other flu surveillance series go
   back much further and could be used to pre-train the boosting and neural models.
5. **Ensemble weights.** The three models are averaged equally. Weights learned from recent
   performance may do better, particularly given the Bayesian model's weaker scores.

## Entering FluSight

The 2026-27 challenge runs from 7 October 2026 to 26 May 2027. Forecasts are due by 11 PM Eastern
every Wednesday and are submitted as a pull request to the hub on GitHub. Late forecasts are not
accepted, and the window for a given Saturday reference date opens the Sunday before.

This project enters as team `SahilLab`, model `Trio`:

1. `hub_metadata/SahilLab-Trio.yml` goes into the hub's `model-metadata/` folder once, with the
   first forecast. It is public and lists the contributor's name, affiliation and email.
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
