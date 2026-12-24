# CP14 — pass 13: predicting ahead, with SARIMA

**What this file is.** Like CP11 to CP13, a record of a pass built in one
session, not a prompt that started a loop. The contract is spec section 13; the
rulings are D94 to D98.

**The owner's request (2026-12-24):** check which regression models predict
ahead best; if that depends on the dataset, add SARIMA to ML Professor as a
further model, with an option to predict ahead a number of steps the user
chooses; choose and build the best approach for the repo, the PyPI package and
the website.

**His rulings the same day,** on three questions put to him with the
measurements: past values and the other columns both (D96); one series by
default, with the option of up to five (D95); statsmodels for SARIMA (D97). What
D94 and D98 hold beyond that is the lead's choice under his instruction.

## The invariant

`profile()` is unchanged: every file, every number, every message. The package
gains five modules (`ahead`, `series`, `sarima`, `spacing`, `forecast_result`),
three errors, one function, one class and one command. A run of `profile()` does
not import statsmodels.

## What was built, in order

1. The question measured on 29 public series (`docs/measurements/CP14/`).
2. The package's five modules, the command, the README, `PYPI.md`, the example
   table `examples/shop_sales.csv` and its generator.
3. `verify/forecast_check.py`, the judge: fourteen checks, nineteen broken copies.
4. `tests/test_forecast_*.py` and `tests/cp14_helpers.py`.
5. `verify/forecast_mutations.py`: the tests against those copies and twenty more.

## How this pass differs from the earlier ones

- **There is no second implementation.** The reference under `verify/` has no
  `forecast()`, so neither the battery nor the generated-table test reaches it,
  and the mutation check of `profile()`, which runs the suite on that reference,
  leaves its tests out. What stands in its place: the judge counts every number from
  the files, asks statsmodels itself for the SARIMA forecast, and continues a
  series that has one possible future.
- **The builder of the package, the judge and the tests was one session.** No
  independent review has been made. The passes before it that had one found
  something each time.

## Proof

| What | Result |
|---|---|
| The forecast judge on the build | see `docs/measurements/CP14/reports/` |
| Each of P1 to P19 caught by the check that names it | the same |
| The forecast tests; each of P1 to P19 and Q1 to Q20 caught by a test | the same |
| The gate of `profile()`, 82 checks, and the older suite | the same |
| The long proofs on GitHub | run by the pull request: it changes their workflow |
