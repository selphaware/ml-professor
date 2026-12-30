# CP17 — the fifteenth pass: a caller's parameters, folds and tuning; the lasso and the support vector machine

**What this file is.** Like CP11 to CP16, a record of a pass built in one session, not a
prompt that started a loop. The contract is the spec: 2.8, 4.1.1 to 4.1.3, 13.11, and 10.15
for what was measured. The rulings are D108 to D112.

**The owner's request (2026-12-29),** in his order: add support vector machine regression and
classification, lasso and ridge regression, random forests and gradient boosting (both
tasks), each "if not added already"; let the caller enter all the parameters of each model;
let him say how many cross-validations are done; and let him tune the parameters by giving a
grid, "possible values" or "the min and max values with intervals". The code and the PyPI
package first, then the API, then the site, and the MCP with the API.

**What was there already,** and is not built again:

| Asked for | Is |
|---|---|
| random forest, both tasks | `forest` |
| gradient boosting, both tasks | `boosting` |
| ridge regression | `linear` in a regression; in a classification it is the logistic regression with the same penalty |

**How it was read,** told to him the same night with nothing blocking:

| Point | Reading | Decision |
|---|---|---|
| The new models | `lasso` and `svm`, for a number and for classes; offered and not preselected, as the network is | D109 |
| A parameter | one value, several, or a range with a step to add or a factor to multiply by; every combination runs, in place of the usual settings | D108, D110 |
| The headline | what it was: the folds choose inside the training rows, and the chosen setting alone is scored on the holdout, once | D108 |
| The number of folds | 2 to 20; it moves neither the holdout nor the leak screen's verdicts | D111 |
| Predict ahead | the same two arguments, SARIMA's orders and PredAlpha's settings among the parameters | D108 |

D108 rests on his request; D109 to D112 are the lead's, and are put to him with the pull
request.

**What was built.**

- `mlprofessor/params.py`: the catalogue of what may be set, with each parameter's default,
  what it takes and what it does; the reading of a caller's values; ranges in exact decimals.
- `mlprofessor/listing.py`: `model_params()`, the `params` command, and the same as plain data
  for a program that draws a form.
- `mlprofessor/svm.py`: the support vector machine on at most `max_rows` rows of a fit, and its
  scores between 0 and 1 in the machine's own order.
- `params` and `folds` in `profile()` and `forecast()`, `--param` and `--folds`, `input.params`
  and `input.folds`, a `setting:` line in both summaries, the warnings `svm_rows_drawn` and
  `fewer_folds`.
- The judge (D112): ten checks with ten broken copies (F58 to F67) and seventeen small faults
  (M114 to M130); two changes tried on every run of the battery and five runs more; a series of
  generated tables numbered from 5,000,000; seven checks of the forecast judge with eight broken
  copies (P34 to P41) and eight smaller faults (Q51 to Q58).
- Ten test files, 400 tests and more, and eleven older tests loosened (D59).
- The README's section "Setting a model's parameters". The package is 0.1.0a7.

**Found on the way,** by the second implementation and the judge's own copies:

1. `Ridge` with an `alpha` of 0 beside a category ends at weights of 1e14, and the two builds
   disagreed on what it predicts. A line with no penalty is now fitted by least squares (D110).
2. Two faults of the judge's reference, older than the pass, on tables where every column is
   excluded and on one where the fast profile's cap meets `duplicates="group"` (D112).
3. Two of the forecast judge's new checks passed on the broken copies they were written for:
   on their series the fault made no difference. The series and the settings were chosen again
   until each showed, on 20 seeds of 20 for the first (P37) and by a clear margin for the
   second (P38).

**Proven in the session,** on a two-core Linux machine with the pinned libraries, and on
GitHub's runners: `docs/measurements/CP17/README.md` has each result with its file.

**Not done here:** the API, the site and the MCP, which install the package from PyPI and so
follow its release.
