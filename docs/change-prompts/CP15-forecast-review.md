# CP15 — pass 14: what the independent review of `forecast()` found

**What this file is.** Like CP11 to CP14, a record of a pass built in one session,
not a prompt that started a loop. The contract is spec section 13; the rulings are
D99 to D102.

**The owner's request (2026-12-24, after 0.1.0a4 was published):** do whatever
reviews and whatever fixes are needed.

**The review** (`docs/measurements/CP15/review.md`) was made by a reader who had
not seen the package built. He rebuilt the split, the guesses, the skill and the
linear and SARIMA predictions from the spec, and they matched. His verdict was
**fix first**, for what stood around the numbers.

| Finding | Now | Decision |
|---|---|---|
| A column of the target's next change passed the leak screen: skill 0.55 and `yes` on a random walk | screened against later changes too; a forecast that rests on the columns asks about them | D100 |
| Next dates wrong for rows on the 29th or 30th, on the last trading day, and for months written `YYYYMM` | each goes on by its own rule | D101 |
| Dates with a time zone were read and written in UTC | on the table's own clock, named by `input.time_zone` | D101 |
| With many steps the interval of the skill was too narrow, and `yes` was said of 9 random walks in 110 | four blocks at least, stretched by Student's t; 1 in 260 | D102 |
| `low` to `high` held 40% to 49% at 30 to 60 steps, where 80% is meant | 87% to 89% on the same walks | D102 |
| The low was one rank out for 19, 29, ... errors | counted in whole numbers | D102 |
| "As if it were alone" is not true of the columns | said so | D95, D100 |
| Messages that did not say what to do; two rare kinds of table that ended in a raw error | named errors, with the way out; dates that run past the calendar's end are null | D101 |
| Promises held by no test or check | three new test files, four broken copies for the judge and fifteen small faults for the tests | |

**Found on the way:** the first call of `profile()` in a process fitted the linear
models and boosting on every core whatever `n_jobs` said (D99). It is one line, and
no number of the gate moved by it.

## What a caller sees

`forecast.json` gains `input.time_zone` and, for each step, `simple`, the best simple
guess's own next value, which `forecast.csv` has as its last column. Two warnings are
new: `no_dates_ahead` and `columns_decide`. The skills of 0.1.0a4 stand; the ranges,
the intervals and so some verdicts do not: of the 29 real series `yes` 7, `unclear`
14, `no` 8, where it was 10, 11 and 8. `profile()` gives what it gave.

## Proof

| What | Result |
|---|---|
| The forecast judge: 17 checks, 24 broken copies | `docs/measurements/CP15/reports/` |
| The forecast tests against P1 to P24 and Q1 to Q35 | the same |
| The gate of `profile()`, 82 checks, and the suite | the same |
| The long proofs on GitHub | run by the pull request |
