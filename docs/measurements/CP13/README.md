# Measurements of the twelfth pass (CP13; D92, D93)

Session of 2026-12-16, on a two-core Linux machine with the pinned libraries
(Python 3.12). Most scripts are kept as they were run: they name the folders
of that session (`/home/claude/...`) and are a record, not tools. The
contract of the pass is `docs/change-prompts/CP13-models-and-network.md`; what
these files show is summed up in spec 10.14, and the two reviews in
`docs/reviews/pass12-independent-review.md`. The first measurements for the
pass, taken before it began, are in `docs/measurements/CP12/next-pass/`.

## Before the build: the stopping rule (D92)

| File | What it shows |
|---|---|
| `rings_stopping_rules.py` | A class shaped as a ring, 8 seeds, three shapes of network: scikit-learn's early stopping with its own patience of 10 and learning rate of 0.001 learns nothing (median skill 0.04 to 0.08); with a patience of 30 and a rate of 0.01, 0.83 to 0.87; stopping on the training loss about 0.85 but at the cap of 1,000 passes. |
| `stop_compare.py`, `stop_compare.json`, `mlp_funcs.py` | The two early-stopping settings on the earlier, mostly linear tables: the more patient one scored higher on the holdout on 10 of 12, at up to 2.7 times the time. |

## The first build

| File | What it shows |
|---|---|
| `bands_first_build/` | The bands of the two network checks as first built (scikit-learn's early stopping), 30 data seeds on the reference, the application and the broken copies F54, F55 and F1. Superseded by `bands_d93/`. |
| `application_exercise_first_build.py` | The application builder's 109 checks of contract sections 2 to 5. |
| `compare_runs_application.py` | The invariant: every older fast gate run against a copy kept before the pass: `predictions.csv` byte for byte and `profile.json` apart from `meta.timing`, `input.models` and `input.max_iter`. 56 run folders, 0 differences, before and after D93. |
| `reports/results.txt` | Each of M99 to M108 on a script of its own: the good reference and the broken copy differ as the row says. |
| `reports/battery_new_pairs_ref.txt`, `reports/battery_new_pairs_app.txt` | The battery's new pairs (the three new runs with every change, the three new changes on every run): 304 tool runs on each side, all holding. |
| `reports/generated_tables_old_first_build.txt` | 190 older generated tables: nothing moved. |

## The first review, and the rule that reads the loss (D93)

| File | What it shows |
|---|---|
| `review1/rare3.py`, `rare2.py`, `rare4.py`, `rare3_app.jsonl` | The reviewer's rare-class table: with scikit-learn's early stopping, which reads accuracy, the network alone fell below 0.3 on 7 of 18 seeds where the linear model gave 0.68 to 0.81; the passes kept; and stopping on the training loss as no simple swap. |
| `review1/fishing.py`, `fish_an.py`, `fishing.jsonl` | 41 tables of noise: the best of six runs with different `models` lists has a mean skill of +0.130. |
| `review1/dom.py` | Where a fold trains on ten rows every network configuration fails. |
| `logloss_stop.py`, `logloss_stop.txt` | The lead's measurement put to the owner: a loop of `partial_fit` that stops on the log loss of a stratified inner tenth, beside the accuracy rule, on the rare class (10 seeds) and the ring (8 seeds), three shapes. |
| `reshuffle.py`, `reshuffle.txt` | scikit-learn visits the rows in the same shuffled order on every `partial_fit` with an integer seed; against a stream that runs on, no difference that matters (126 fits). |
| `application_exercise_d93.py` | The application builder's checks of the rebuilt loop, with the seven collapsed tables run again. |

## After D93

| File | What it shows |
|---|---|
| `bands_d93/` | The four bands, 30 data seeds, on the reference (`good.jsonl`), the application (`app.jsonl`) and the broken copies F54, F55, F57 and F1; `summary.txt` has the ranges. `pilot.py` and `rare_measure.py` are the constructions tried for the rare-class dataset. **F57 is inside the good range on 2 seeds of 30** (spec 10.14). |
| `reports/proof_F54.txt` to `proof_F57.txt` | Each broken copy failing the gate check that names it, run by hand. |
| `reports/results_d93.txt` | Each of M109 to M112 on a script of its own. |
| `reports/generated_tables_twelfth_series_after_d93.txt` | 300 tables of the twelfth series, application against reference, with the rebuilt loop: all agree. |
| `reports/gate_fast_application.txt`, `reports/gate_network_checks_application.txt` | The per-edit gate (76 checks) and the four slow network checks on the application as it stands. |
| `review2/` | The second reviewer's scripts and results: the loop written a third time from the contract and replayed on every network fit of 33 runs (`mech.py`, `mech_out.jsonl`); the rare class at 2%, 5% and 10% (`rare.py`, `rare_more.py`, `rare_app.jsonl`, `diag.py`); rows written twice, heavy tails, time order and panels (`exp2.py`, `dupsig.py`, `diag_ext.py`); the application with its rule bent to accuracy (`f57_app.py`). |
| `prof_net.py`, `cfg_time.py` | Where the network's time goes: mostly scikit-learn's input checks on every call; switching them off saves a tenth. |
| `reports/suite_application.txt` | The whole suite on the application as it stands, the six judge-tools files left out: 2,954 passed. |
| `reports/mini_mutation.txt` | The good reference and the 22 new variants (F50 to F57, M99 to M112) against the pass's own test files. |

Not run in the session, and left to the long proofs on GitHub's runners
(D89): the gate's self-test with all 66 broken copies, the whole mutation
check of 178 variants, the whole battery (2,354 tool runs) and the whole
generated-table test (1,500 tables).
