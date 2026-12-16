# Measurements of the eleventh pass (CP12; D90)

Session of 2026-12-15, on a two-core Linux machine with the pinned libraries
(Python 3.12). The scripts are kept as they were run: they name the folders
of that session (`/home/claude/...`) and are a record, not tools. The
contract of the pass is `docs/change-prompts/CP12-role-override.md`; what
these files show is summed up in spec 10.13.

| File | What it shows |
|---|---|
| `excluded_column_equality.py` | Before the pass was built: on the application as it stood, a table with an excluded identifier column and the same table without it give the same `predictions.csv`, score and model under the fast profile, and different step 12a values. Hence what `roles.excluded_reaches_no_model` compares. |
| `compare_runs_application.py`, `compare_runs_reference.py` | The invariant: each of the 49 fast gate runs that existed before the pass, compared with a copy kept from the unchanged build, on each side. No difference but `input.roles`, `{}`. |
| `reports/fixture_results.txt` | Each of the first six new gate checks failing on the broken copy of the mode it names (F43 to F48), run by hand with `--only`. The seventh, `roles.copies_bypass_named` on F49, was run the same way after the owner's ruling (D91); its message is quoted in the record of the pass. |
| `mini_mutation.py`, `reports/mini_mutation_new_variants.txt` | The good reference and the twenty-four new variants (F43 to F49, M82 to M98) against the pass's six test files, 274 tests: the good reference fails none, each variant fails the tests named for it. The whole mutation check is for GitHub's runners (D89). |
| `reports/battery_ref.txt`, `reports/battery_app.txt` | The battery as the pass now stands (D91, the owner's ruling): the six roles runs with every change, and the change `identifier_forced_in` on every run. 331 tool runs on each side: 329 hold and 2 are the stated limits of D91, a counting column forced in on `dup_noise` and on `few_valued_leak`, each finishing with the `copies_rule_bypassed` warning. |
| `reports/generated_tables_eleventh_series.txt`, `reports/generated_tables_old_0_to_99.txt` | The generated-table test as the pass now stands: 200 tables of the eleventh pass's series, with rows written twice beside a forced-in column among them, and the old tables 0 to 99. All agree. |
| `reports/long_proofs_github.txt` | The long proofs on GitHub's runners on the pass as merged (2026-12-15): all 19 jobs passed. The verdict lines of each job. |

The review itself, with the tables it ran and what became of each finding,
is `docs/reviews/pass11-independent-review.md`.

## `next-pass/`: measured for the pass after this one (D67, D75)

Nothing here is built or decided. These are the first measurements for the
neural network family and the caller's `max_iter`, taken while this pass was
being built, for the owner's ruling on the family's grid and stopping rule.

- `cap_today.py`: what the tool does today when a model stops at its
  iteration cap. With logistic regression's cap forced down to 3,
  scikit-learn's `ConvergenceWarning` reaches the caller through Python's
  `warnings` module only (6 times under the fast profile, 31 under the
  full); the output holds no warning and the configuration is `fitted`. At
  the pinned cap of 1,000, on standardised columns, logistic regression
  converged in 12 to 40 iterations on every table tried, so the cap is
  rarely the limit for it.
- `mlp_time.py`, `small.json` (5,000 × 20 and 20,000 × 50), `big.json`
  (100,000 × 100): one fit of a small scikit-learn network on one thread,
  one seed, one kind of synthetic table with an effect a linear model cannot
  fit. **One seed and one kind of table: a first look, not a band.**
  - Stopping when the training loss stops improving (scikit-learn's
    default) took 262 to 1,000 passes over the data. In classification it
    took 11 to 72 times as long as early stopping, and in regression on a
    standardised target 4 to 31 times. Its holdout score was the lower of
    the two in 11 of those 16 comparisons.
  - Early stopping (a tenth of the training rows held out inside the fit)
    took 15 to 128 passes: 0.6 to 1.6 seconds at 20,000 × 50 and 7 to 14
    seconds at 100,000 × 100 on this machine (regression on the standardised
    target).
  - A regression on the raw target (mean 1,000, spread 250): at 20,000 × 50
    six of the eight fits reached the cap of 1,000 passes or took more than
    20 seconds, where the standardised target took 0.8 to 1.6 seconds with
    early stopping. The scores were mixed: with early stopping the raw
    target scored higher in 4 of 8 comparisons.
  - Gradient boosting scored higher than every network setting on every one
    of these tables. With early stopping the network scored higher than the
    linear model in 20 of 24 comparisons.
