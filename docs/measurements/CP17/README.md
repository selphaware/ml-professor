# CP17: what was measured for the fifteenth pass

A caller's parameters and folds, the lasso and the support vector machine (D108 to D112;
spec 10.15). A two-core Linux machine with the pinned libraries, one thread a fit; seconds are
that machine's, under load. The scripts name that session's own folders; the public tables are
36 of the PMLB collection (https://github.com/EpistasisLab/pmlb), not kept here.

| Script | Its output | What it says |
|---|---|---|
| `svm_grid.py`, `svm_fixed.py` | `svm_grid.txt`, `svm_grid.json`, `svm_fixed.json` | 33 settings of a support vector machine on every table: skill and seconds |
| `svm_pick.py` | `svm_pick.txt` | which few of them cover the tables best; the six usual settings of the family |
| `svm_rows.py` | `svm_rows.txt` | what 1,000 to 10,000 rows of a fit are worth, and cost: why `max_rows` is 5,000 |
| `svm_scale.py` | `svm_scale.txt` | the machine's own scores beside calibrated ones |
| `lasso_grid.py`, `lasso_pick.py` | `lasso_grid.txt`, `lasso_grid.json`, `lasso_pick.txt` | eight strengths of the lasso, as the tables are and with columns of noise, beside the `linear` family |
| `saga_tol.py` | `saga_tol.txt` | the tolerance of the lasso for classes |
| `ols.py` | `ols.txt` | what `Ridge` with an `alpha` of 0 does beside a category |
| `slow.py`, `slow_sarima.py` | `slow.txt`, `slow_sarima.txt` | how slow a caller's setting can be, before the svm had a limit |
| `svm_steps.py`, `svm_stopped.py` | `svm_steps.txt` | how many steps a fit of the svm takes as `C` grows, and what one that is stopped is worth: why `svm.max_iter` is ten million |
| `facts.py` | `facts.txt` | every count the spec quotes from the files above |
| `bands.py` | `bands_30.txt` | the gate's new runs over 30 data seeds, on the application, the reference and the broken copies |
| `every_param.py` | `reports/every_param.txt` | every parameter of the catalogue at the values it says it takes: scikit-learn takes each, and it reaches the model |
| `odd_values.py`, `same_reading.py` | `reports/odd_values.txt` | every parameter given 172 values nobody should give it; and what both builds read of them and of 60,000 random values and ranges |
| `extremes.py` | `reports/extremes.txt` | every parameter at the ends of what it says it takes, through a whole run |
| `differential.py` | `reports/differential.txt` | random `params` and `folds`, right and wrong, on both builds under time order |
| `compare_runs.py`, `same_full.py`, `same_forecast.py` | `reports/` | with neither argument passed, every run is what it was |

`reports/` holds what was run to prove the pass: see `reports/README.md`.
