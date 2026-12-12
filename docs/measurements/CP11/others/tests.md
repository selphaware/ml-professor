# Test author's report (tenth pass), condensed by the lead

Whole suite on the application, four judge-tools files deselected:
`1 failed, 2366 passed, 8 deselected` (the one failure is the Windows-path README test).
Before the pass: 2,211 passed. New tests: 134 in the multiclass files and
test_guard_review9.py (about 24 s), 20 in test_readme_pass10.py, 2 in
test_judge_tools_pass10.py (strict, not run here).

## New files (tests/)
| File | Tests | Covers |
|---|---|---|
| cp11_helpers.py | - | builders `kclass_frame` (sorted east/north/west; size north/east/west; first appearance west/north/east), `noise_kclass`, `kclass_entities`, `kclass_time`, `kclass_panel`; arithmetic by hand (average ranks, one-vs-rest AUC per class, macro and share-weighted means, permutation p-value); `assert_headline_recomputed`, property 3 per class; seam fakes `KLookupEstimator`, `KWrapEstimator`; run wrappers (both statements required, nothing added) |
| test_multiclass_task.py | 42 | contract 1, 2.3, 4.5: task rule, messages, step functions, stratification |
| test_multiclass_pipeline.py | 20 | floors, fast-profile variants, class_missing, folds, small_holdout, class codes, selection, both profiles; guards M75, M76, M78 |
| test_multiclass_groups.py | 7 | grouped scheme, duplicates="group", entity cap, panel; guards M70, M71 |
| test_multiclass_screen.py | 8 | leak rules 1-3, class reading; guards M72, M73, M80 |
| test_multiclass_uncertainty.py | 11 | interval, p-value, rests_on, near-perfect, time order; guards M74, M81 |
| test_multiclass_seam.py | 11 | (rows, k), wrong shapes, non-finite, fit gets codes, fakes never see holdout; guard M77 |
| test_multiclass_output.py | 16 | recomputation from predictions.csv, schema, binary/regression unchanged, class_missing exit code, unusual target types |
| test_multiclass_summary.py | 5 | the `per class:` line (exact, repr of class), classes with space/comma/quote; guard M79 |
| test_guard_review9.py | 14 | second routes for M70 (two), M74, M75, M77, M78, M80, M81; F36-F42 by routes other than the gate's |
| test_readme_pass10.py | 20 | README held to the package for this pass |
| test_judge_tools_pass10.py | 2 | strict: both tools exit 0 (T84) |

## Loosened tests (D59, D65)
| file::test | Old assertion | New assertion | Contract |
|---|---|---|---|
| test_edges.py::test_edge_raises_its_named_error[task_unsupported] | reg_frame(150), task="classification" -> TaskUnsupportedError | text target (no/yes), task="regression" -> TaskUnsupportedError | 1.2 |
| test_edges.py new case [many_classes_declared] | (the old table) | reg_frame(150) declared classification -> TooFewRowsError | 1.2, 2.1 |
| test_non_finite.py::test_a_complex_target_is_not_numeric | 40 complex values under auto -> TaskAmbiguousError; profile -> TaskAmbiguousError | auto -> classification by rule, k = 40, no positive class; profile with both statements False -> TooFewRowsError "160 of the 160 classes" | 1.1, 2.1 |
| test_read_once.py::test_a_text_cell_of_an_object_target_in_a_row_with_no_time_value (M14) | err.code == "task_ambiguous" | err.code == "too_few_rows"; the `== usable_code` half kept | 1.1, 2.1 |
| test_review4_small.py::test_the_three_class_message_does_not_suggest_declaring_the_task -> renamed test_a_three_class_text_target_is_a_classification_by_the_rule | task_ambiguous, "not supported", no "task=" | finishes: classification by rule, classes blue/green/red, no positive class, metric roc_auc_ovr | 1.1 |
| test_review4_small.py::test_a_numeric_target_of_few_values_still_names_regression | "hree or more classes are not supported" in text | task='classification' and 5 in text, "not supported" absent (code and task='regression' kept) | 1.1 |
| test_task.py::test_more_than_two_text_values_ambiguous -> renamed test_more_than_two_text_values_are_classes | TaskAmbiguousError | classification by rule, classes a/b/c, positive class null, no warnings | 1.1 |
| test_task.py::test_declared_task_refused (three classification cases) | TaskUnsupportedError | moved to new test_declared_classification_of_any_number_of_classes (honoured; classes; no positive class); only the text/regression case stays | 1.2 |
| test_type_matrix.py::test_a_result_or_a_named_error (8 target cases) via cp4_helpers.assert_raw_numbers | reads y_pred | for classification with k >= 3: columns exactly row,y_true,p_0..p_{k-1}, every p_i finite; else unchanged | 7.1 |

## Guards: table and why each must fail on its fault
- M70: 120 units of two rows: 40 tie units (one a, one c), 40 all-a, 40 all-b. Right rule: tie units are the whole c pool, property 3 holds out exactly 10 tie, 10 a, 10 b units, seeds 0-9. Fault: ties join the a pool; chance of 10 on all ten seeds about 1e-7.
- M71: four classes, 160 entities; property 3 checked for every class pool; with the fault pools 3 and 4 hold nothing out (or class_missing).
- M72: time order, 400 days; west has 10 rows, 4 in training, at most 3 in any scored fold's training rows; the copy is class codes 2/4/7 with a drift of 1e-4 a day (every value distinct, so no levels reading). By hand: tree 0.839, one-split tree 0.844, three-leaf tree 1.0.
- M73: text code of 150 levels on 1,200 rows (about 8 rows a level), each level one class. By hand: levels reading >= 0.99, tree < 0.9. Excluded; message names group_col.
- M74: counts 150/80/10, west has 2 or 3 of 60 holdout rows; chance that none of 200 resamples lacks a class < 1e-3; asserts some resamples left out.
- M75: counts a 100, b 400, c 300 -> holdout 25/100/75; one warning naming 'a' with 25; fault counts b (100): no warning.
- M76: 600 days; west in training blocks 1, 3, 5 and the holdout; scored folds by hand [F, T, F, T, F]; fault scores all five.
- M77: family returns the first k-1 columns of a fitted multinomial model, k = 3 and 4; must be failed.
- M78: first appearance west/north/east, sorted east/north/west; every fit's y equals the sorted codes.
- M79: CLI on a 3-class table: one `per class:` line directly after `headline:`, exact text.
- M80: west_flag, west last in class order; warning names 'west' and neither other class.
- M81: f1 is +2 for c1, -2 for c2, +-2 at random for c0; first class alone gives p > 0.1, macro p <= 0.01; reported p = 1/201.
Second routes (test_guard_review9.py): M70 via the large-unit warning (tied 20a+20c unit is 33% of the c pool) and ties through stages.split_random over ten seeds; M74 grouped bootstrap (west in 3 of 33 holdout entities); M75 entities; M77 five classes under time order, three columns; M78 declared classes 10, 2, 7; M80 north_flag with four classes; M81 through the seam.
F36-F42 by other routes: F36 weighted and unweighted means differ by > 0.1; F37 p_2 high on west rows, west scores highest; F38 CLI exits 3 with too_few_rows naming west, no profile.json; F39 north_flag warning; F40 column filled only for 'south', third in class order; F41 grouped: every z row in one large unit kept in training -> class_missing; F42 four declared classes, each p_i equals the seam model's column i.

## With each fault switched on (reference variants), failing tests
M70: test_m70 (groups), test_m71, guard9 test_m70 x2. M71: test_m71, test_m70, grouped run, large unit, guard9 M70 x2, M74, M75. M72: test_m72. M73: test_m73. M74: test_m74, reason-text test, guard9 test_m74. M75: test_m75, first-among-equals test, guard9 test_m75. M76: test_m76, test_m72. M77: test_m77[3], [4], [one_column], only-short-family test, guard9 test_m77. M78: 32 tests incl. test_m78, guard9 test_m78. M79: test_m79, first-among-equals summary test, the repr test. M80: test_m80, class-warning test, guard9 test_m80. M81: test_m81, noise p-value test, guard9 test_m81. F36: 11 tests incl. guard9 test_f36. F37: 10 incl. guard9 test_f37. F38: 5 incl. guard9 test_f38. F39: class-warning test, test_m80, guard9 test_m80. F40: test_rule_1, guard9 test_f40. F41: 8 incl. guard9 test_f41. F42: 31 incl. guard9 test_f42.

## Not tested
2.2 that the random-scheme cap is not stratified; 2.4 the fold rule "fewest rows of the unit's class"; 5.2 the levels reading's per-class floor at k >= 3 (the M59 analogue); the summary with a line break inside a class (no Python access to the summary text).
