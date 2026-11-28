# BTC experiment: results, 2026-11-28

**Status: closed, exploratory.** 26 ML Professor runs, on holdouts that overlap. The
first pair (table A, `up_7d` and `down_7d`) is the only clean measurement.
Every run after it reused days that had already been looked at. ML Professor
is still in phase 1 hardening, so all results are provisional (D86).

## 1. Setup

- **Rows.** One row per UTC calendar day. The price of record is Bitstamp's
  BTC/USD close. Features use only what was known at each day's close
  (`check_dataset.py`, check 2).
- **Tables:**

  | Table | Columns | Rows |
  |---|---|---|
  | A | 99: price, volume, calendar, on-chain | from 2012-12-17 |
  | B | 119: A plus Binance funding, basis, taker flow and the USDT premium | from 2019-12-09 |
  | C, D | A and B plus 43 ECB FX columns | as A and B |
  | E | 110: A plus 11 turning-point columns | as A |
  | F | 138: B plus the 11, plus 3 funding-regime and 5 Fear and Greed columns | as B |

- **Validation.** Time-ordered: the holdout is the latest 25% of the rows
  with a target. The gap equals the label horizon (7 or 30 days). Full
  profile, seed 0. See `README.md` for every ruling (1 to 58).

## 2. Direction of the next 7 days (`up_7d`, `down_7d`)

The labels are volatility-scaled 7-day forward moves, with k = 0.36 (UP, RANGE
and DOWN are about a third each).

| Run | Holdout | AUC | Skill [tool's 95% interval] |
|---|---|---|---|
| A `up_7d` | 2023-06-06 to 2026-11-20 | 0.504 | 0.008 [−0.115, +0.145] |
| A `down_7d` | same | 0.574 | 0.147 [+0.008, +0.296] |
| A cut to B's dates, `up_7d` | 2025-02-24 to 2026-11-20 | 0.569 | 0.138 [−0.045, +0.315] |
| A cut to B's dates, `down_7d` | same | 0.589 | 0.179 [+0.041, +0.351] |
| B `up_7d` | same | 0.557 | 0.115 [−0.060, +0.283] |
| B `down_7d` | same | 0.619 | 0.237 [+0.101, +0.403] |

- **Rallies.** The model found skill in 2013–2023: its cross-validation mean
  was 0.568, steady in every year. That skill disappeared on the holdout.
- **Sell-offs.** A modest, consistent tilt. It is mostly volatility: P(down)
  has a rank correlation of −0.53 with 30-day volatility, and low 30-day
  volatility on its own reaches an AUC of 0.60. On the recent table it also
  rises with crowded buying (taker share, funding, USDT premium).
- **Three-class view (table A).** 34.1% of days got the right class, against
  32.1% by chance. P(up) and P(down) are unrelated (rank correlation −0.02).
- **What derivatives add, paired on the same days:**

  | Target | B against A cut to B's dates | 95% interval |
  |---|---|---|
  | `up_7d` | −0.012 | [−0.044, +0.020] |
  | `down_7d` | +0.029 | [−0.018, +0.079] |

## 3. FX (tables C and D)

| Comparison, same days | Difference in AUC | 95% interval |
|---|---|---|
| C against A, `up_7d` | +0.010 | [−0.032, +0.053] |
| C against A, `down_7d` | +0.006 | [−0.066, +0.076] |
| D against B, `up_7d` | −0.061 | [−0.150, +0.033] |
| D against B, `down_7d` | −0.041 | [−0.100, +0.010] |

FX added nothing on the long table. On the short table it made both results
slightly worse: 162 columns on 1,897 training days. FX is not carried
forward.

## 4. Turning points: good days to sell and to buy back

`top_h` is 1 when today's close is above every close of the next h days.
`bottom_h` is 1 when it is below every one.

| Target | A | E | B | F |
|---|---|---|---|---|
| `top_7d` | 0.539 | 0.529 | 0.581 | 0.598 |
| `bottom_7d` | 0.546 | 0.552 | 0.518 | 0.581 |
| `top_30d` | 0.676 | 0.624 | 0.539 | 0.610 |
| `bottom_30d` | 0.506 | 0.526 | 0.433 | 0.431 |

The holdouts are: A and E, 2023-05-31 to 2026-11-20 for the 7-day targets and
2023-05-20 to 2026-10-28 for the 30-day ones; B and F, 2025-02-24 to
2026-11-20 and 2025-02-07 to 2026-10-28.

**Paired on the same days, with a block length equal to the horizon:**

| Target | E against A | F against B |
|---|---|---|
| `top_7d` | −0.010 [−0.045, +0.023] | +0.017 [−0.046, +0.080] |
| `bottom_7d` | +0.006 [−0.016, +0.028] | +0.063 [−0.018, +0.150] |
| `top_30d` | −0.052 [−0.106, −0.004] | +0.071 [−0.062, +0.229] |
| `bottom_30d` | +0.021 [−0.014, +0.051] | −0.002 [−0.070, +0.096] |

**AUC intervals with horizon-length blocks.** The tool's cube-root block is
too short for 30-day labels.

| Run | AUC | 95% interval |
|---|---|---|
| A `top_30d` | 0.676 | 0.552 to 0.772 |
| E `top_30d` | 0.624 | 0.483 to 0.736 |
| F `top_7d` | 0.598 | 0.533 to 0.679 |
| F `bottom_7d` | 0.581 | 0.507 to 0.651 |
| B `top_7d` | 0.581 | 0.511 to 0.666 |
| F `top_30d` | 0.610 | 0.465 to 0.752 |

- **Sell side.** A `top_30d` is the strongest result of the day. It is again
  volatility: P(top) has a rank correlation of −0.55 with 30-day volatility.
  Quiet months were followed by prices not regained within 30 days.
- **Direction.** At 7 days, P(top) and P(bottom) move against each other,
  with a rank correlation of about −0.5 on every table, so those models see
  direction. At 30 days they do not.
- **Buy-back side.** Only F's 7-day model clears chance. It leans on deeper
  drawdowns and a rise in aggressive spot buying. Against B it adds +0.063,
  which is suggestive and not significant. The 30-day bottom models are at
  or below chance everywhere.
- **The turning-point features did not help the long table.** For
  `top_30d`, E is measurably worse than A.

## 5. Backtests in BTC (`reports\backtests\`)

- **The rules:**
  - S1 sells when the `top` model fires and buys back after h days.
  - S2 also buys back early when the `bottom` model fires.
  - Thresholds are 1.25, 1.5 and 2 times each model's training base rate,
    never chosen on the holdout.
  - Fees are 0.1% per side.
  - The reference is the same trips, with the same lengths, placed at
    random: 1,000 exactly uniform draws.
- **Results:**

  | Holdout | Market | Configurations above the median of random timing | Ending above 1 BTC | Selling on day one and holding USDT |
  |---|---|---|---|---|
  | A and E (Jun 2023 to Nov 2026) | BTC rose about 2.2 times (7-day holdout) and 3 times (30-day) | 23 of 24 | 7 of 24 | 0.46 and 0.33 BTC (7-day and 30-day holdouts) |
  | B and F (Feb 2025 to Nov 2026) | BTC fell about a third (7-day holdout) and a sixth (30-day) | 18 of 24 | 20 of 24 | 1.55 and 1.19 BTC (7-day and 30-day holdouts) |

- **Timing beat random timing in 41 of 48 configurations.**
- **The market's direction dominated the outcome.** In the rising period,
  time in USDT cost more than good timing earned. Even A's best-AUC
  `top_30d` model ended with 0.43 to 0.59 BTC. In the falling period, nearly
  any time in USDT gained BTC.
- **Against holding USDT throughout**, the benchmark depends on the holdout:
  - On the 7-day holdout, holding USDT ends with 1.55 BTC. Only F's 7-day
    pair at m = 2 beat it: S1 ended with 1.70 BTC and S2 with 1.80, at the
    93rd and 96th percentiles of random timing. That is the best of 48
    configurations on days already seen, so it is selected.
  - The 30-day holdout ends a month earlier, so its benchmark is 1.19 BTC.
    9 of the 12 B and F configurations beat it.

## 6. Conclusions

1. Rallies and bottoms are not usefully predictable from daily public data
   with these model families, at 7 or 30 days. This agrees with outside
   research: bearish signals carry information, and bullish ones carry
   little.
2. There is a modest, repeatable sell-side signal. It is mostly "quiet
   markets come before drops", plus crowded buying on the recent table.
3. Swing timing earned BTC mainly when the market fell. Whether a swing
   strategy beats holding depends on the market's direction, which none of
   these models predicts.
4. Of the feature families tried after table A, derivatives gave a hint for
   sell-offs, the turning-point columns a hint for 7-day bottoms on the
   recent table, and FX nothing. None of these gains is significant.

## 7. Limits

- **Holdout reuse.** 26 runs looked at overlapping holdout days. Only the
  first pair is a clean measurement. The best figures above are, in part,
  the luck of selection.
- **Intervals.** The tool warns that its intervals run too narrow, more so
  for 30-day labels, which overlap heavily: the A and E holdouts hold about
  42 independent months.
- **Data.**
  - Coin Metrics history before 2021-02-24 has no publication record, and
    its values may have been revised since.
  - Exchange flows were dropped, because Coin Metrics recomputed them in
    2026 (ruling 39).
  - Fear and Greed revisions cannot be seen from a single download.
- **Costs and tax.** The backtests count trading fees only: no spread or
  slippage. Each BTC-to-USDT swap is a disposal for UK Capital Gains Tax,
  and the 30-day matching rule applies to buy-backs. USDT carries its own
  risk.
- **Not advice.** These are measurements of these models on these days, not
  a trading recommendation.

## 8. The forward test: not pursued

Decided by the owner on 2026-11-28. The experiment is closed.

- **What it would have been.** The table F 7-day `top` and `bottom` models,
  S1 and S2 at all three thresholds, paper-traded on days from 2026-11-28
  on, refitted daily.
- **Why not.**
  - A forward test can only confirm or reject a signal that history
    already shows. It does not find a better one, and forward results
    usually come out weaker than the exploration that chose them.
  - History showed nothing usable for rallies or bottoms. It showed a
    modest sell-side tilt, and swing outcomes that depended on the market's
    direction, which none of these models predicts.
  - Confirming a likely "no" would take months of calendar time and a
    daily refit-and-score script. That is not worth it unless the rule were
    going to be traded with real money, which is not planned.
- **If this is reopened:** run a forward test before any real trade, and
  fix the rule before the first new day is seen. The two backlog items in
  `docs\BACKLOG.md` (horizon-aware intervals, and forward use of a
  finished profile) are what the library would need.

## 9. Reproducing

Run from `E:\CODE\ml-professor\experiments\crypto`, with
`E:\CODE\ml-professor\mlprof_env\Scripts\python.exe`:

- `scripts\read_runs.py .`: table A, the combined three-class view.
- `scripts\compare_b.py .`: B against A cut to B's dates.
- `scripts\compare_fx.py .`: C against A, and D against B.
- `scripts\compare_tp.py .`: the turning-point comparisons and the
  horizon-length intervals.
- `scripts\check_uniform_draw.py scripts\backtest_swing.py`: an independent
  check that the backtest's random draw is uniform.
- `scripts\backtest_swing.py --table TABLE --horizon H`: one backtest
  report.

The profiler commands for every run are in this conversation's record and
follow one pattern:

`python -m mlprofessor profile --data FILE --target TARGET --out FOLDER --time-col date --no-entities --task classification --gap H --profile full --seed 0`
