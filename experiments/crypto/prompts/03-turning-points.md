# BTC daily dataset: turning-point targets, features and a BTC backtest

Start this session from `E:\CODE\ml-professor`:

```powershell
cd E:\CODE\ml-professor
claude --model opus --effort xhigh "Read E:\CODE\ml-professor\experiments\crypto\prompts\03-turning-points.md and carry it out."
```

Read this whole file before doing anything. If anything in it is wrong,
contradicts what you find, or cannot be done as written, say so plainly with
the evidence and stop. Do not work round it.

---

## What exists, and what this session adds

- `E:\CODE\ml-professor\experiments\crypto` holds a BTC daily dataset with
  tables A, B, C and D, built from the prompts in `prompts\` (read
  `01-build-dataset.md`, `01a-phase0-rulings.md`, `02-add-fx.md` and
  `02a-phase0-rulings.md`), and `README.md`, which records rulings 1 to 34.
  Read all of them and `reports\dataset.md` before anything else.
- The owner holds BTC and is studying a swing: sell BTC for USDT near a
  high, buy back lower. That is two decisions, so this session adds:
  1. **Four new targets**, which mark good days to sell and good days to
     buy back, at horizons of 7 and 30 days.
  2. **One new feature family, turning points**, built from data already
     downloaded, plus funding regime and the Fear and Greed index for the
     table with derivatives.
  3. **A backtest script** that judges a pair of models in BTC, after fees,
     against holding and against random timing.
- The new tables are **E = every column of A plus the turning-point
  columns**, and **F = every column of B plus the turning-point, funding
  regime and Fear and Greed columns**. Tables A to D, their labels and k do
  not change. FX is not carried forward: it added nothing.
- The targets, features and backtest rules below are fixed in advance. Do
  not add, drop or tune anything to improve a result. If something cannot
  be built as written, report it.

## Rules for this session

Every rule of the earlier prompts and rulings holds, with these additions:

- Write only under `E:\CODE\ml-professor\experiments\crypto`, and write
  every file through PowerShell, as the earlier sessions did. Never edit
  anything under `prompts\`.
- **Network access is allowed only in the new `scripts\fetch_fng.py`.** Do
  not run any other fetch script, and do not change any existing file under
  `data\raw\`. Every Coin Metrics metric used here (IssTotUSD, HashRate,
  FlowInExNtv, FlowOutExNtv, SplyExNtv and AssetEODCompletionTime) is
  already in `data\raw\coinmetrics\`. Confirm that, and stop if one is
  missing.
- **Fetch the Fear and Greed index through 2026-11-27 and no later.**
- **No existing output may change by a single byte.** Before you change any
  script, record the SHA-256 of every file in `data\profiler\` and
  `data\built\`. That includes `a_short_up_7d.csv` and
  `a_short_down_7d.csv`, which the project's lead wrote: leave them alone.
- Build with `--k 0.36`, as ruling 5 and ruling 22 require.
- Do not run ML Professor.

## Source

| Source | Used for | Starting point, to verify |
|---|---|---|
| alternative.me Crypto Fear and Greed Index | the daily 0 to 100 index, table F only | `https://api.alternative.me/fng/` with `limit=0` for the full history and `format=json`; no key |

This is a starting point, not a fact. Verify it, and use no other source and
no API key.

---

## Phase 0: fetch, inspect, report, then stop

1. Record the SHA-256 values above.
2. Confirm that the six Coin Metrics metrics are in the existing raw files,
   with their first dates.
3. Write `scripts\fetch_fng.py` and run it. Save the response as received
   under `data\raw\fng\`. Add an `fng` entry to `data\raw\manifest.json`
   without changing any existing entry.
4. Write `reports\tp_sources.md`, establishing by measurement:
   - the SHA-256 values from step 1;
   - Fear and Greed: first and last date, the number of values, every
     missing calendar day, and the timestamp each value carries. Report
     what the source shows about when the value for a day is published
     and whether past values can change. The default rule below uses each
     value one day late. Say whether the evidence supports it, or calls for
     a longer lag;
   - the share of days on which each of the four new targets is 1, by year,
     over table A's rows and over table B's rows;
   - the first row tables E and F would have under rule 8. The expected
     answers are 2012-12-17 and 2019-12-09. If either is later, say why and
     stop;
   - anything in this prompt you think is wrong.
5. **Stop. Write nothing else, and wait for the user.**

---

## Phase 1: after the user approves Phase 0

### New targets

C_t is Bitstamp's close of day t, as in rule 1. For a horizon h of 7 or 30
days:

- `top_7d` / `top_30d` is 1 when C_t is strictly above every close from
  t+1 to t+h, and 0 otherwise. A sale at C_t could then be bought back
  lower on any day of the next h.
- `bottom_7d` / `bottom_30d` is 1 when C_t is strictly below every close
  from t+1 to t+h, and 0 otherwise. A purchase at C_t is then not
  undercut within the next h days.
- Both are blank when C_t or any close from t+1 to t+h is missing, which
  includes the last h rows. They are blank nowhere else. They are written as
  the integers 0 and 1.
- These targets do not use k.

### Turning-point features (tables E and F)

All the point-in-time and missing-data rules of rulings 1 to 34 apply.
σ30_t is as in rule 2.

Price shape, from Bitstamp:
- `dd_30_sig` = ln(C_t / the highest close of the 30 days ending t) /
  (σ30_t × √30), and `dd_90_sig`, the same over 90 days with √90.
- `up_30_sig` = ln(C_t / the lowest close of the 30 days ending t) /
  (σ30_t × √30), and `up_90_sig`, the same over 90 days with √90.
- `days_since_high_30` = ln(1 + days since the highest close of the 30
  days ending t), and `days_since_low_30` likewise for the lowest.
- `down_streak`: the number of consecutive days ending at t with a
  negative daily log return, 0 when day t's is not negative.
  `up_streak` is the same for positive returns.

Miners, from Coin Metrics, under ruling 15's as-of rule:
- `puell` = ln(IssTotUSD / its mean over the 365 days ending with the as-of
  day).
- `hash_ribbon` = ln(the 30-day mean of HashRate / its 60-day mean).
- `hash_ribbon_days` = ln(1 + days since `hash_ribbon` last changed sign).

Exchange flows, from Coin Metrics, under the same as-of rule:
- `exnet_7` = the sum over 7 days of (FlowInExNtv − FlowOutExNtv),
  divided by SplyExNtv. `exnet_30` is the same over 30 days.
- `exsply_g30` = ln(SplyExNtv / its value 30 days earlier).
- `exsply_z365`: the trailing 365-day z-score of ln(SplyExNtv).
- State in the catalogue that Coin Metrics marks these flows as
  provisional, so values may have been revised since, which no check can
  see.

That is 15 columns.

### Funding regime and Fear and Greed (table F only)

- `fund_neg_days_30`: how many of the 30 days ending t had `fund_1d` below
  0. `fund_neg_streak`: the consecutive days ending at t with `fund_1d`
  below 0. `fund_neg_sum_14`: the sum, over the 14 days ending t, of
  `fund_1d` where it is below 0.
- Fear and Greed, with each day's value used one day late (row t takes the
  value for day t−1), unless the user rules otherwise after Phase 0:
  - `fng` itself;
  - `fng_mean_7`;
  - `fng_chg_7`: `fng` less its value 7 days earlier;
  - `fng_z_90`: the trailing 90-day z-score of `fng`;
  - `fng_fear_days_30`: how many of the last 30 values were 24 or below,
    which is alternative.me's Extreme Fear band.

That is 8 columns. Table E has A's 99 columns plus the 15, making 114.
Table F has B's 119 plus the 15 plus the 8, making 142, in that order.

### Files

Sixteen profiler files in `data\profiler\`, one for each table among A, B,
E and F and each of the four targets. They are named by table letter then
target, for example `a_top_7d.csv`, `e_bottom_30d.csv` and
`f_top_7d.csv`. Each follows rule 9: `date`, then the table's features,
then exactly one target. The A and B files carry exactly A's and B's
columns. Write the new feature columns to `data\built\tp_daily.csv` and
facts about E and F to `data\built\build_info_ef.json`. Change no existing
file. Record this prompt's rules in `README.md` as rulings 35 onwards, with
reasons.

### The backtest: `scripts\backtest_swing.py`

It judges a pair of finished profiler runs, a `top` model and a `bottom`
model on the same table and horizon, in BTC terms. It reads each run's
`predictions.csv` and `profile.json`, the profiler file for the dates, and
the raw Bitstamp closes. Its options are `--table` (a, b, e or f) and
`--horizon` (7 or 30). The run folders are
`experiments\crypto\runs\TABLE_top_Hd` and `TABLE_bottom_Hd`, where TABLE
is the table letter and H is the horizon.

- **The days** are the holdout rows of the two runs, in date order. Stop
  with an error if the two runs' holdout rows differ.
- **Thresholds are never chosen on the holdout.** For each model, the base
  rate is the mean of its target over its training rows: the rows with a
  target dated on or before `validation.train_end` in its `profile.json`. A
  model fires on a day when its predicted probability is at least m × its
  base rate, for each m in 1.25, 1.5 and 2.0. Report all three. Choose
  none of them as the result.
- **S1, exit only.** Start with 1 BTC. On a holdout day t, while holding
  BTC, if the `top` model fires, sell everything at C_t and buy back at
  C_{t+h}. Then carry on from day t+h.
- **S2, exit and re-entry.** Sell as in S1. While out, buy back at the
  close of the first day u, after t and no later than t+h, on which the
  `bottom` model fires. If it never fires, buy back at C_{t+h}.
- A trade whose buy-back day falls after the last holdout day buys back at
  the last holdout day's close. Count those trades separately.
- **Fees:** each sale and each purchase costs a fraction f of its value.
  Report f = 0.001, and also 0 and 0.002.
- **Report, for each strategy, m and f:**
  - round trips, and the share that ended with more BTC;
  - final BTC, against 1.0 for holding;
  - final BTC from selling on the first holdout day and buying back on the
    last;
  - a random-timing reference: 1,000 draws with seed 0, each with the same
    number of round trips started on days drawn at random without overlap,
    using S1's holding rule. Give the draws' median final BTC and the
    strategy's percentile among them.
- Write the results to `reports\backtests\` as `TABLE_Hd.md` and
  `TABLE_Hd.json`. Head each report "Exploratory: thresholds fixed from
  training base rates, but these holdout days have been seen before."

### Checks: extend `scripts\check_dataset.py`

Keep checks 1 to 8, extended to the new files and tables:

1. **labels**: recompute the four new targets independently from the raw
   Bitstamp file, equal on every row of every file, blank exactly where
   the rule says.
2. **point_in_time**: the cut copies include the Fear and Greed file, cut
   by the lag rule, and cover tables E and F as well. The 40 dates still
   include the dates required so far.
3. **one_target**:
   - each new file has `date`, then the features, then exactly one target
     with the expected name;
   - E's columns are A's followed by the 15, and F's are B's followed by
     the 15 and then the 8;
   - A's columns in E, and B's in F, equal the originals;
   - the 15 shared columns are equal in E and F on their common dates.
4. **rows**, 5. **finite**, 6. **deterministic** and 7. **level_screen**,
   as before, over every table. Explain or fix every new feature above 10%
   on the level screen without changing the feature set. If one truly
   cannot be kept, report it and stop.
8. **unchanged**: every file recorded in Phase 0 step 1 keeps its SHA-256,
   and every raw file outside `data\raw\fng\` matches its manifest entry.
9. **backtest_selftest** (new):
   - on a model that never fires, final BTC is exactly 1.0;
   - on a synthetic price path, a `top` model that fires exactly on the
     true tops ends with more BTC than holding;
   - a three-trade example worked out by hand, with fees, matches to
     1e-12;
   - two runs of the random reference with seed 0 agree exactly;
   - two runs whose holdout rows differ stop with an error.

Exit 0 only when checks 1 to 6, 8 and 9 all pass.

### Phase 1 report: `reports\tp.md`

- Tables E and F: rows, first and last dates, column counts.
- The share of 1s of each new target in each table's earliest 75% and
  latest 25% of rows.
- The catalogue of the 23 new columns: name, formula in words, window,
  source, lag.
- The full output of `check_dataset.py`.
- Anything in this prompt you think is wrong, and anything you could not
  do.

## Done

Run from `E:\CODE\ml-professor`, both of these exit 0, and the second prints
PASS for checks 1 to 6, 8 and 9:

```powershell
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe experiments\crypto\scripts\build_dataset.py --k 0.36
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe experiments\crypto\scripts\check_dataset.py
```

Then stop. Do not run ML Professor or the backtest on real runs. Those are
separate steps, taken by the user.
