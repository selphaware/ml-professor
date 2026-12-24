# Measured for the thirteenth pass: predicting ahead (2026-12-24)

Python 3.12.3, the pinned libraries, two cores.

## Before anything was built: which model predicts ahead best?

29 public series carried by statsmodels, pmdarima, vega_datasets and sktime
(`before/series.py`; pmdarima 2.1.1, sktime 1.3.0 and vega_datasets 0.9.0 were
unpacked under `downloads/`, for their data only, and are no part of the
project): 89 to 3,000 rows, monthly, quarterly, yearly, daily, hourly and
half-hourly. One fit on the first three quarters, every origin of the last
quarter, up to 12 steps for most and 48 at most (`before/bench.py`).

**No family is best throughout.** Best of the five on: SARIMA 11 series, the
linear model 10, the network 6, the forest 2, boosting 0. On three nothing beat
the simple guesses then used. Typical squared error against the best simple
guess (geometric mean; `before/results.txt`):

| SARIMA | linear | network | forest | boosting | the best on a fold of the training rows | the mean of the two best |
|---|---|---|---|---|---|---|
| 0.63 | 0.70 | 0.92 | 1.10 | 1.19 | 0.61 | 0.60 |

SARIMA in that trial was a small estimator of the lead's own
(`before/sarima_css.py`), within about 13% of statsmodels in error on most of
eleven series, better on some and worse on others (`before/check_css.py`).
statsmodels is what was built (D97).

**What the models are given** (`before/inputs.py`), the same measure on 28
series: raw past values 0.67 linear, 1.07 forest, 1.17 boosting; the latest value
and the changes to it 0.63, 0.65, 0.74. Hence D96 point 4.

**A constant in SARIMA** (`before/sar_opts.py`): none where anything is
differenced 0.61; with one at one difference 0.67.

## The tool as built

`built/tool.py`, `built/tool.txt`: the same series through
`mlprofessor.forecast()`, against the five simple guesses of D98, two of which
(the straight line on, last season plus the trend) the trial above did not have.
**So these numbers are lower than those above, and are the ones to quote.**

| Families run | Series where skill is above 0 | Typical error against the best simple guess |
|---|---|---|
| the default set | 21 of 29 | 0.89 |
| the default set without SARIMA | 12 | 1.02 |
| SARIMA alone | 19 | 0.93 |
| linear alone | 11 | 1.05 |
| forest alone | 8 | 1.08 |
| network alone | 5 | 1.09 |
| boosting alone | 5 | 1.11 |

Best family alone, by skill on the holdout: SARIMA 12, linear 4, forest 2,
network 2, boosting 1, none above 0.005 on 8. Verdicts of the default set: `yes`
10, `unclear` 11, `no` 8.

**Where it went wrong, all with the verdict `no`:** `sk_pbs` (skill −6.2: a drug's
sales jump late in the series), `pm_heartrate` (−2.9: the folds favoured the
average, and the level then moved) and `sk_solar` (−2.9: six days of
half-hours). The choice is made on the past; a series that changes in its last
quarter shows it here.

## The judge's bands

`bands.py`, `bands.txt`: 30 seeds, on the build and on the broken copy each band is
there to catch. Every broken copy's range lies outside its band but P8's, whose
copy was then a weaker fault (the columns shifted for the prediction alone); it
was replaced by one that shifts them for the fit as well, which gives 0.93 on the
judge's own series. On thirty random walks the tool never said `yes`.

## How often `low` and `high` held what came

`coverage.py`, `coverage.txt`: 60 made series of each kind, the next six values
kept back. They are built to hold 80%.

| Series | Held |
|---|---|
| seasonal, 120 rows | 78% |
| seasonal, 300 rows | 79% |
| random walk, 120 rows | 74% |
| random walk, 600 rows | 88% |

## Time

| Table | Steps | Default set |
|---|---|---|
| 120 rows, 1 column | 6 | 7 s |
| 1,000 rows | 12 | 11 s |
| 3,000 rows, 5 columns | 12 | 33 s |
| 3,000 half-hourly rows, one core | 24 | 212 s |

Threads slow a short series down (the forest on 120 rows: 4.4 s on one, 7.1 on
two), so series under 2,000 rows are fitted on one; the result is the same.

## Proofs run before the pull request (2026-12-24, two cores)

- `verify/forecast_check.py`: 14 checks pass (`reports/forecast_gate.txt`); each of
  the nineteen broken copies fails the check that names it
  (`reports/forecast_gate_broken_copies.txt`).
- `verify/forecast_mutations.py`: forty copies, the good one failing no test and
  each broken one at least one (`reports/forecast_mutations.txt`).
- `verify/smoke_test.py`, slow checks among them: 82 checks pass
  (`reports/profile_gate.txt`). `profile()` is unchanged.
- The suite without the judge-tool files: 2,953 passed and one failed, the README
  test that knew one command only; loosened (D59) and passing since.

**What GitHub's runners found on the first push, and what was done:**

- Two tests asked a SARIMA for more than it can promise on another processor: a
  forecast of 182.192 where this machine gave 182.193, and a fit named by
  `not_converged` there and not here. The limit is now stated (spec 13.9, D97) and
  the two tests ask for what holds everywhere.
- The mutation check over `profile()` runs the suite on the judge's reference,
  which has no `forecast()`, and counts a skipped test as failing. It now leaves
  the forecast tests out: the good reference fails 0 of 2,897.
- The full gate, the battery and the generated tables passed.

Left to GitHub's runners: the gate's self-test, the mutation check over
`profile()`, the battery and the generated tables. Not done by anyone: an
independent review, and a second implementation of `forecast()`.
