# Independent review of `mlprofessor.forecast()` (spec 13, D94 to D98), 2026-12-24

Verdict: **fix first**. The arithmetic is right: the split, guesses, skill, linear and SARIMA
predictions, rebuilt from the spec, match to rounding. The faults are in what is around it: a common
leak passes in silence, some next dates are wrong, and the interval and the low/high are not
what they claim when `steps` is large for the series.

All snippets assume: `import numpy as np, pandas as pd; from mlprofessor import forecast`.
My scripts are in /home/claude/scratch/review1/work (run with `./run.sh NAME.py`).

## Findings, most serious first

### 1. A column holding the NEXT CHANGE of the target passes the leak screen in silence
Severity: wrong number (skill far too high, verdict `yes`, no warning).
```python
r=np.random.default_rng(5); y=pd.Series(100+np.cumsum(r.normal(size=300)))   # random walk
df=pd.DataFrame({'t':pd.date_range('2021-01-01',periods=300),'y':y,'x':y.shift(-1)-y})
R=forecast(df,'y','t',steps=3,models=['linear']); R.headline; R.steps; R.warnings
```
Observed: skill 0.549, `yes`, step skills 1.00 / 0.46 / 0.18, `x` a feature, no leak or
near-perfect warning. Expected: `x` excluded or at least named.
Same in kind (all `yes`, no such warning): next % return with the default families (0.549, step 1
0.99); 3-row forward change (0.615, step 3 1.00); next change + 20% noise, steps=1 (0.936);
centred 5-row mean (0.719); a 0/1 "up tomorrow" flag, steps=1 (0.588). Only the exact next change at
steps=1 gets `near_perfect_headline`. The plain next value IS excluded.
Where: ahead.py `_screen` (159-182) asks whether the column ALONE predicts the later LEVEL; the
models are given the latest value and predict the CHANGE from it (D96 point 4), so they can use what
the screen cannot see. ahead.py:301 tests only the mean skill, so a step at 1.00 goes unnamed.
Spec: 13.5's rule is implemented as written; the gap is in the rule. It undercuts D96 point 3 and
the README ("a column that already holds a later value ... is excluded"), and is not in 13.9.
Change: also ask the screen about `y[t+h]-y[t]`, with a baseline of zero change. Tried on one seed
with the existing `leakage.screen`: next change 1.000 excluded, next % 0.998 excluded, noisy one 0.96
warned, today's change -0.13 and noise -0.10 left alone. Measure false exclusions before adopting.
Also raise `near_perfect_headline` when any step reaches 0.98. A centred mean may still pass: state it.

### 2. Wrong next dates, in silence
Severity: wrong number.
a) Monthly on the 29th or 30th: the forecast jumps to month ends.
```python
t=[pd.Timestamp(2015,1,30)+pd.DateOffset(months=k) for k in range(80)]   # ... 2021-07-30, 2021-08-30
forecast(pd.DataFrame({'t':t,'y':np.random.default_rng(1).normal(size=80).cumsum()}),'y','t',steps=2,models=['linear']).forecast.time
```
Observed 2021-09-30, 2021-10-31; expected 2021-09-30, 2021-10-30. For the 29th the first is already
wrong (2021-09-30 after 2021-08-29). Any mix of days 25 to 31 is read as "month end" (spacing.py `_months`).
b) Months as whole numbers YYYYMM: impossible months. Last row 202311 gives 202312, 202313, 202314;
unit "one apart", no season of 12; the only sign is `uneven_spacing`. (spacing.py, numeric branch.)
c) Last trading day of the month (freq BME): the next dates are calendar month ends, e.g.
2021-10-31, a Sunday. `test_the_calendar_is_read` pins a Saturday (2020-02-29) for this case. Spec silent.
Change: a) month-end only if every row is its month's last day (or last business day, then stay on
business days); otherwise keep the usual day, cut to the month's length. b) read YYYYMM as months, or
stop and ask. c) follow business month ends, or say the date is nominal.

### 3. Time zones: season and dates lost, or dates printed for the day before
Severity: wrong number / misleading message. Dates with a zone are common in price data.
```python
t=pd.date_range('2024-01-02',periods=300,freq='B',tz='America/New_York')
R=forecast(pd.DataFrame({'t':t,'y':np.random.default_rng(0).normal(size=300).cumsum()}),'y','t',steps=3,models=['linear'])
```
Observed: `irregular`, no season, no dates, message "The rows are not evenly spaced in time". The same
dates with no zone or in UTC: business days, season 5, dates given. Monthly rows in Europe/London and
Asia/Kolkata: the same loss.
Daily London rows ending 2024-06-28 00:00+01:00 give next dates 2024-06-28T23:00 and 2024-06-29T23:00:
the local dates are the 29th and 30th, and nothing in the file says UTC. (Kolkata: 18:30 the day before.)
Where: split.py `_datetime_keys` converts to UTC; spacing.py then asks for midnights and equal gaps in UTC.
Spec: UTC keys are section 3's rule, but 13.3 promises these calendars. No test checks the output: the
one zoned case only asks that a result comes back.
Change: read the spacing and step forward on the local clock; write times with their offset.

### 4. The "95%" interval is far from 95% when `steps` is large for the holdout; `yes` comes too often
Severity: misleading claim.
Coverage of the chosen fit's long-run skill (measured on 12,000 further rows; 80 to 120 series a line,
models=['linear'], runs with an interval and a chosen model):

| Series | rows, steps | blocks in the holdout | interval holds the true skill | low above the truth (2.5% meant) |
|---|---|---|---|---|
| AR(1) 0.9 | 160, 1 | 10 | 91% | 6% |
| AR(1) 0.9 | 300, 6 | 12 | 91% | 3% |
| AR(1) 0.9 | 200, 12 | 3 | 58% | 4% |
| AR(1) 0.9 | 400, 12 | 7 | 75% | 2% |
| AR(1) 0.9 | 1200, 12 | 24 | 96% | 0% |
| AR(1) 0.9 | 300, 25 | 2 | 50% | 13% |
| AR(1) 0.9 | 600, 50 | 2 | 42% | 13% |
| seasonal | 160, 5 | 7 | 89% | 7% |
| seasonal | 300, 12 | 5 | 83% | 8% |
| seasonal | 300, 25 | 2 | 55% | 11% |

On the AR(1) from 5 steps on, most misses are on the harmless side (the truth is higher); the last column is
the harmful one.
`yes` on pure random walks with the DEFAULT families: 300 rows, 25 steps: 9 of 110 (8%, 95% range
about 4 to 15%) and 9 of the 22 with positive skill; 200 rows, 12 steps: 3 of 60; 160 rows, 1 step: 0 of 30.
Where: series.py `skill_interval` allows two blocks (line 320). 13.9 does not list it.
Change: ask for more blocks (about ten gave ~90% here), or give `unclear` / no interval below that;
state the measured coverage.

### 5. `low`/`high` at long steps hold far fewer than four in five, and often do not contain the forecast
Severity: misleading claim (README: "they held 74% to 88% of them, least on short ones"; also spec 13.9).
That was measured at 6 steps only. Mine, 80 series a line, linear, next values kept back:

| Series | rows, steps | held, all steps | held, last step | runs with a forecast outside its own low-high |
|---|---|---|---|---|
| random walk | 400, 6 | 80% | 80% | 1% |
| random walk | 160, 12 | 69% | 62% | 19% |
| random walk | 160, 30 | 40% | 30% | 90% |
| random walk | 400, 60 | 49% | 29% | 76% |
| AR(1) 0.9 | 160, 30 | 50% | 46% | 86% |
| trend + AR | 160, 30 | 53% | 39% | 85% |
| white noise | 160, 30 | 86% | 95% | 0% |
| growing (exponential) | 400, 6 | 59% | 68% | 0% |

```python
y=np.cumsum(np.random.default_rng(1).normal(size=160))
R=forecast(pd.DataFrame({'t':np.arange(160),'y':y}),'y','t',steps=30)
```
Observed, default families: 25 of 30 forecasts lie outside their own range, e.g. step 30: forecast
-15.46, low -23.93, high -21.21. No warning mentions the range.
Where: series.py `error_range` as 13.4 defines it; with 11 origins that overlap almost wholly, all errors
share a sign. Change: name it with a warning when the range leaves out the forecast; tie the number of
origins to `steps`, or widen; give the measured figures by steps/rows in README and 13.9.

### 6. `low` is one rank off whenever the number of origins ends in 9
Severity: wrong number (range too wide below; small).
```python
from mlprofessor import series
series.error_range(np.arange(1.,20)[:,None])    # m = 19
```
Observed low 1, high 18; expected 2 and 18, as `floor(0.1 (m + 1))` = 2 (spec 13.4). Every m = 19, 29, 39 ...
(74 of the 741 counts from 10 to 750). Cause: series.py:28, `(1 - 0.8) / 2` is 0.09999999999999998, so
`floor(20 * tail)` is 1. `test_the_range_holds_four_errors_in_five` accepts any share from 0.8 to 0.9.
Change: whole numbers, `(n + 1) // 10` and `-(-9 * (n + 1) // 10)`; a test with m = 19.

### 7. "Each series exactly as if it were alone" is not true for the columns
Severity: misleading claim (D95 point 3; README "as if it were alone").
Two series, `x` = the next value in `a`, honest noise in `b`: run together `x` is excluded for `b` too and
`b` has no `-columns` configurations; `b` alone keeps it. 13.5 says so ("in any series, is excluded from
all"), so the documents disagree. Column roles are also decided on the whole table (by reading).
Change: correct D95 and the README, or exclude per series.

### 8. Messages and small crashes (minor)
- `datetime.date` objects (what `.dt.date` gives): `TimeColumnError: the column mixes values of different
  types`. They are all of one type. Read them, or say "convert with pd.to_datetime" (split.py `read_time`).
- Half-hourly local time over the autumn clock change: `repeated_timestamps` advises `group_col`; the clock
  is not mentioned.
- A time that is the DataFrame's index: `No column named 't'`, with no hint of `reset_index()`.
- Whole-number times come back as floats: `2020.0`, `20210322.0` in forecast.csv and backtest.csv.
- Raw errors, rare: unsigned times above 2**63 (`result.forecast` raises `OverflowError`); daily or monthly
  dates whose next step passes 2262-04-11 (`OutOfBoundsDatetime`).
- Names that collide after one-hot coding: `profile()` stops by name; here each `-columns` setting fails
  with its own `model_failed` warning and the run goes on without any of the columns.

### 9. Promised, and held by no test or gate check (by reading; I did not run the author's suites)
The ones that matter: a column of the next change or return (1); next dates for the 29th/30th, YYYYMM and zones
(2, 3); the exact ranks of low/high (6); coverage of the interval and the rate of `yes` beyond 6 steps (4);
coverage of low/high beyond 6 steps, and the forecast lying inside its own range (5).

## Checked and found right
- **Rebuilt from the spec, seven tables / eight series** (monthly with a season; AR(1); a driver column with holes;
  daily with missing targets; two shuffled series; 19 and 39 origins): cut, origins, fold ends, steps scored,
  lags, the best guess at each step, `y_simple`: identical. Skill at each step and headline: difference 0.
  All linear settings' fold skills, with and without the column: within 2e-16. Linear holdout predictions and
  the forecast, where a linear setting was chosen: difference 0. The choice is the best mean fold skill each time.
- **SARIMA** through statsmodels directly, filtering afresh at every origin, three series: within 3e-14.
- **Interval** rebuilt from the backtest CSV with other draws, three series: ends within 0.07 (e.g. -0.367 to 0.274
  against -0.369 to 0.274).
- **Look-ahead:** none found. The exact rebuild uses only rows before each fold's end and before the cut, for
  scaling, imputation, choice and fit; seasons come from the dates alone. Forest, boosting, network and levels
  share that path: by reading only.
- **False `yes`, linear only, 150 series each,** on random walks (plain, drift, fat tails, GARCH, log-normal),
  white noise and a seasonal random walk: 0 to 1.3% up to 12 steps, 0 to 3.3% at 25 and 50 steps.
- **The best guess picked on the holdout** makes skill lean low, as stated: mean -0.02 to -0.10 at 1 step,
  about -0.3 to -0.5 at 25 or more on random walks.
- **Odd input:** more than 150 cases. Apart from findings 2, 3 and 8, each gave a result or a named error; no Python warning
  leaked and no input table was changed.
- **README:** the shop example reproduces (0.504601, 182.193 (174.129 to 188.028)); 60 rows allow 6 steps, 144
  allow 27; exit codes 2 and 3 as stated. The 29-series counts (21, 12, 19, 11, 8, 5, 5; yes 10, unclear 11,
  no 8) match tool.txt; the best-family count is 12/4 in the README and 11/5 from the two-decimal table, which
  a rounding tie would explain.

## Not checked, and one note
The author's test suites, gate and mutation run; threads and kernels; the network family; series over 1,200 rows;
default-family rates beyond the three settings in finding 4.
I edited no file of the copy, but I ran `git status` there once, which refreshed `.git/index`.
