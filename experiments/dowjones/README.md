# Dow Jones, one month ahead: a fit that is not a forecast

One Predictable Professor run on the monthly Dow Jones index, 1914 to 1968, asking how
well next month's price can be predicted from features built on the index's
own past. The run was made on 2026-12-11. Its result is provisional until
phase 1 closes (D86).

**Verdict.** The chosen model has a holdout R² of 0.80 and still does far
worse than repeating last month's price: 4.83 times the squared error, skill
−3.83. Read it as no evidence of predictability, and as a weak test of the
question, for the reasons under "Why this is a weak test".

## Open the dashboard

`reports/dowjones_regression_dashboard.html` is one self-contained file
(4.7 MB, the charting library is inside it). GitHub does not run it in the
browser: download it and open it locally. It needs no network.

Every section of it is shown as a picture, with the two long tables in full,
on the repo's front page (`README.md`, "Experiments"). The pictures are in
`reports/img/`, one for each section:

![01 Overview](reports/img/01_overview.png)

![02 Forecast](reports/img/02_forecast.png)

![03 Diagnostics](reports/img/03_diagnostics.png)

![04 Model selection](reports/img/04_model_selection.png)

![05 Features](reports/img/05_features.png)

![06 Data and validation](reports/img/06_data_validation.png)

![07 Records](reports/img/07_records.png)

In the pictures the short tables are shown whole and the limitations list is
open; nothing else was changed from how the page opens.

The dashboard is an offline report built from the run's output files. It fits
nothing itself. Its date filter recomputes the holdout figures for the months
selected; the intervals are the run's own and are not recomputed.

## The data

| | |
|---|---|
| Source | `https://www.timestored.com/data/sample/dowjones.csv` |
| Raw series | 649 monthly prices, December 1914 to December 1968 |
| Warm-up | the first 254 months, used up by the longest feature windows |
| Table profiled | 395 rows, February 1936 to December 1968, 187 columns |
| Columns | `date`, the target, and 185 predictors |

The predictors are lagged prices and returns, moving averages, momentum,
volatility, drawdown, range position, RSI, MACD, Bollinger measures and
calendar columns, over several window lengths. The target is the price one
observation ahead.

The series is third-party data. It is not covered by this repo's MIT licence
and is here only inside the dashboard file, with its source named (D87).

## The run

Full profile, seed 0, `time_col="date"`, `group_col=False`, gap 0. pandas
3.1.1, numpy 2.5.4, scikit-learn 1.9.1, Python 3.12.16. It took 17 seconds.

| | |
|---|---|
| Scheme | time-ordered |
| Training | 296 rows, to September 1960 |
| Holdout | 99 rows, October 1960 to December 1968 |
| Features used | 181; four calendar columns were excluded as constant |
| Configurations | 18, in three families (linear, forest, boosting), five folds |
| Chosen | `linear-4` |
| Headline baseline | `previous_value` (the training mean scores 300,924) |

## Result

| On the 99 holdout months | Model | Previous value |
|---|---|---|
| MSE | 2,578.56 | 533.95 |
| RMSE, index points | 50.78 | 23.11 |
| R² | 0.797 | 0.958 |

- **Skill −3.83**, 95% interval −7.08 to −1.65 (moving-block bootstrap, 1,000
  resamples, block length 5). The tool warns that this interval tends to be
  too narrow (`interval_approximate`). There is no p-value under time order.
- The model predicts below the actual price in 80 of the 99 months, by 32.7
  points on average.
- `headline.rests_on` is empty: no single feature's shuffle lowers the
  headline by the floor.

## Why this is a weak test

1. **The windows are sized for daily data.** The longest is 252 observations,
   a trading year of days. On a monthly series that is 21 years. It uses up
   254 months before the first usable row and leaves 296 training rows for
   181 features.
2. **The target is the price level.** The highest training price is 671.35
   and the holdout reaches 985.93, so the model is scored on levels it never
   saw. A level target also makes R² look good for any series that trends.
3. **One run, one holdout.** Nothing was tuned on the holdout, and nothing
   should be: a second attempt on these 99 months would no longer be a clean
   measurement.

So the run shows the tool doing its job, which is to score a good-looking fit
against the baseline that matters. It does not show that the index cannot be
predicted.

## If it is run again

- Windows in months: 1, 3, 6, 12, 24, 36.
- The return or the price change as the target, scored against zero.
- Fewer, less redundant features.
- A later stretch of data kept untouched for the final score.

## What was checked, and what is not in this folder

Checked on 2026-12-12, from the dashboard file alone:

- The file makes no network request when opened, and no chart or script
  raises an error.
- It holds no credentials. It does hold the run's identifier.
- MSE, RMSE, R², skill, the share of under-predictions and the bias, recomputed
  from the 99 embedded predictions, equal the figures shown and those in the
  embedded `profile.json`.
- The embedded previous value of each month is the actual price of the month
  before.

Not here: the script that built the 185 features, the table that was
profiled, and the run's `profile.json` and `predictions.csv` as files. The
dashboard embeds the full `profile.json` and the 99 predictions, but the
features cannot be rebuilt or audited from this folder. Until they are added,
"look-ahead inside the caller's own features cannot be detected" applies in
full.
