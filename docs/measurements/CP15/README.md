# Measured for the fourteenth pass: what the review of `forecast()` found (2026-12-24)

Python 3.12.3, the pinned libraries, two cores. The review is `review.md`, by a
reader who had not seen the package built; its verdict was *fix first*. The rulings
are D99 to D102.

| File | The question | The answer |
|---|---|---|
| `leaks.py`, `leaks.txt` | Which columns does the leak screen exclude (`x`) or warn about (`w`), in eight kinds of series, 20 of each, at three lengths? | The next value, the next change, the change over three rows and the change in two rows' time: excluded in every one. No honest column excluded; one or two in twenty warned about in the two smoothest kinds. A sign of the next change and a centred mean pass, and `columns_decide` asks about them |
| `ranges.py`, `ranges.txt` | How often do the values that come lie from low to high, where 80% is meant? | 75% to 96%. On a random walk of 160 rows at 30 steps 87%, where it was 40%; of 400 at 60 steps 89%, where it was 49%. A series that grows by a share of itself: 59% to 90%. No forecast lies outside its own range, where up to 90% of the runs had one |
| `intervals.py`, `intervals.txt` | How often does the interval hold the skill the chosen fit has on 12,000 further rows, where 95% is meant? | 94% to 98% at 1 to 6 steps and on long series, 89% and 83% at 12 steps on 300 and 400 rows |
| `false_yes.py`, `false_yes.txt` | How often is `yes` said of a random walk, with the default families? | Of 1 in 260, on five lengths and numbers of steps |

**The 29 real series of `docs/measurements/CP14`, run again:** no skill moved.
Verdicts of the default set: `yes` 7, `unclear` 14, `no` 8, where they were 10, 11
and 8. The three that changed have fewer than four blocks in their holdout.

**A first form of the screen was thrown away.** Beside "no change", today's change
of a running total was excluded as a leak. Beside the target's own past, fitted on
every row, the months of a short series with almost no noise were: its first year
has no year before it, and spoilt the line. It is fitted on the rows that have all
of the past it reads.

`reports/` holds the gate, the broken copies and the tests against them.
