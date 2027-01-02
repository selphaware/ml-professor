# Predictable Professor — backlog

Things decided against for now, with the reason. Not a to-do list for the
build loop: each item becomes work only through a decision in
`docs/DECISIONS.md` and a change prompt. Phase 2 starts by reading this file
(D47).

**Status under D56 as amended by D77 (2026-11-25).** Nothing known to be
wrong is carried into phase 2. Passes 5 to 8 are built. Pass 9 (CP10): the
seventh review and the lead's two findings, under D77: the statement of
what the headline rests on, the warning on a near-perfect headline, the
screen's reading by levels, the two repairs, and a battery with repeated
values, codes and columns that leak together. Then a review. Then the
broader repeat screen under D60, or the ruling that replaces it, and every
remaining weakness here. Pass 10 (CP11, 2026-12-12): multiclass
classification under D85 and D88, built before the neural network family
(D75) and the override of column roles (D76), which stay on the roadmap. Pass 11
(CP12, 2026-12-15): the caller's override of column roles under D90 and D91.
Pass 12 (CP13, 2026-12-16): the caller's choice of model families, the
iteration cap `max_iter` (D75) and the scikit-learn network family, which
runs only when named, under D92.

## After pass 8: the broader repeat screen (D60)

- **Open defect.** Copies disguised by an added column, a batch number or a
  small change pass D49. On real tables with the target shuffled, every row
  twice scored 0.17 to 0.94 where the true skill is 0.
- **What failed, and why.** The calibrated rule expects columns to vary
  independently; on real tables they do not, and it stopped clean diamonds,
  taxis and VIX prices. It also read 21 or more copies of a row as chance,
  so oversampling before the split passed. The first rule stopped clean
  taxis. See `docs/measurements/CP6/real-tables/README.md`.
- **A lead, not a rule.** Counting holdout rows whose target and every
  column but one (the same one table-wide) match a training row, numbers to
  6 significant digits: 0% to 1% on clean tables with several measured
  columns, 73% to 84% with every row twice. It fails on tables of few-valued
  columns (clean Titanic 44%).
- **To settle.** What the tool does on tables of few-valued columns, where
  no count can tell copies from look-alikes; and whether the made-up tables
  in the gate can reproduce the dependence between real columns.

## Roadmap (D67, D68, D75, D76, D85, D88, D92)

1. Library core: closing. Then, as phase 1's last changes, the
   pip-installable package (D68), multiclass classification (D85; built as
   the tenth pass, CP11, under D88), a caller's override of column roles
   (D76; built as the eleventh pass, CP12, under D90 and D91), and a small
   scikit-learn neural network family together with the caller's `max_iter`
   and the caller's choice of families (D67, D75; built as the twelfth
   pass, CP13, under D92). Then predicting ahead (D94 to D107; passes
   thirteen to fourteen, CP14 to CP16), and grids and settings of a family
   set by the caller, with the number of folds, the lasso and support vector
   machines (the owner's requests of 2026-12-16 and 2026-12-29; built as the
   fifteenth pass, CP17, under D108 to D112).
2. Feature engineering on one table.
3. Several datasets and joins, with cross-table aggregate features.
4. Deep learning with Keras or PyTorch, including sequence models.
5. Unsupervised methods.
6. Self-contained HTML report.
7. Dash app.

## Deferred features

- **A `balanced` profile:** the full model families with a capped forest,
  for tables or machines where the full profile is too slow (D16).
- **Search on a subsample, refit on every row:** for tables far beyond
  100,000 rows (D16). Needs its own rule under time order.
- **Skill with and without the warned columns:** so a near-leak that is kept
  (D30, D33) cannot quietly be the whole headline.
- **Walk-forward validation** across the holdout, in place of a single
  cut-off (D7).
- **Keeping copies of a row on one side of the split** (`duplicates="group"`):
  the proper treatment of duplicated rows, with phase 2's grouped
  validation (D49 stops the run in the meantime).
- **Entity-aware baselines and sampling for panels:** phase 2, with grouped
  validation (D10, D20, D31).

## Methodology limits to revisit

- **Block length of the time-ordered bootstrap.** The cube-root rule is
  shorter than strong serial correlation; coverage was measured at 64% to
  85% (D27). A data-driven block length is the candidate.
- **Numbers written in other locale forms** (`1.200,50`, `$1,200`) are
  excluded as free text or id-like, not by their own reason (D33).
- **The p-value's tie in regression** has no pinned tolerance, so its guard
  covers classification only (D43).
- **Three or more classes (D85, D88; spec 11).** The headline is the mean of
  the classes' scores against the rest, so it can be high when one class is
  easy to pick out and the others cannot be told apart, and no warning names
  it. The class scores and the summary's `per class:` line show it only where
  the easy class is small: scored against all the rest, two classes drawn
  alike beside an easy class of 60% of the rows had class skills of 0.39 to
  0.89, and about nothing against one another (`docs/measurements/CP11`,
  part E). The reading of each pair of classes in turn, which D85 rejected,
  would show it: a candidate for a decision. A rare
  class counts as much as a common one, and its noise shows in the interval.
  Class scores carry no interval. There is no upper limit on the number of
  classes: boosting fits one tree per class in each iteration, so the full
  profile's time grows with it (`docs/measurements/CP11`). A column that
  separates one class cleanly is warned about, not excluded, whether it is
  honest or a leak. A numeric target of 3 to 20 values still needs the
  caller's declaration.

## Found in the CP4 session (second review round)

- **Seven gate checks have never been seen to fail on any broken copy.**
  They carry a written reason in place of a failure mode:
  `model.signal_clf`, `model.signal_reg`, `time.undeclared_warns`,
  `result.matches_json`, `output.complete`, `output.deterministic` and
  `output.same_at_any_n_jobs`. Each should get a broken copy that proves it
  fires. The self-test prints this list on every run.
- **One extreme value can dominate a squared-error skill.** A feature cell
  of 1e38 in a holdout row gave a linear model a skill of about minus 7e73:
  finite, and reported as measured. Candidates: a warning for extreme
  outliers in features and target, or a robust second metric.
- **Targets on a scale near 1e80.** Every reported number can be held, but
  an intermediate step overflows. The spec allows the run either to finish
  or to stop with `non_finite_score`; it may never write an empty value.
  Worth pinning one outcome.
- **The fast profile and the gap.** When the capped rows hold six training
  timestamps and the gap leaves fewer, the fast profile raises
  `gap_too_large` whatever the full profile would do (D46 covers only the
  too-few-timestamps case).
- **A white-space-only target cell** is counted in the rows dropped for a
  missing target, but not in the target column's own missing count.
- **The `infinite_values` warning** is raised for features only in the
  library and the spec; the gate's reference raises it for any numeric
  column. No test pins it.

## Found by the third review

- **Thin spots in the suite.** M1, M5 and M6 are each held by one test, as
  are three faults the reviewer planted: a previous value that ignores the
  gap, the panel autocorrelation warning removed, and the leak cut-off moved
  to 0.999. A second test for each would make the suite less brittle.
- **Not verified by any review:** seeds other than the gate's; whether a
  library warning can reach standard error beside a named error.

## Found in the CP5 session (third review round)

- **Large whole-number features and the models.** A feature of whole
  numbers above 2 to the power 53 is counted exactly, but the models receive
  floats, so distinct values can reach them as one. No warning says so
  (D55).
- **The grey zone of the copies rule.** With 1% to 2% of rows repeated, the
  count of 10 decides and the outcome depends on the seed (D55).
- **The type matrix's passing cases have no broken copy.** It is a contract
  test over 805 cases; only its one-value cases are shown to fail, on F6b.

## Found by the fourth review and the real-data run (2026-11-21)

- **Three gate bands have narrow margins at the gate's one seed** (0.07,
  0.09 and 0.12 to the broken copies), as the reviewer reads them. Two of
  the three are bounded by the scale itself: a leak scores about 1.0 and
  skill cannot exceed 1. Pass 7 reports the broken copies' values at the
  gate seed, so the real distance is on record.
- **A three-class target** stops as ambiguous, with a message that suggests
  declaring the task, which would not help. The message should say that
  three or more classes are not supported. Resolved by D85 and D88 (the
  tenth pass, CP11, 2026-12-12): three or more classes are supported. A
  target that is not numeric with three or more values is a classification
  under `task="auto"`; a numeric target of 3 to 20 values still stops with
  `task_ambiguous`, and its message now says to declare
  `task='classification'` or `task='regression'`, either of which runs.
- **Not checked on real data:** the owner's own tables, Python 3.12 on
  Windows, and the full profile at scale.

## Found in the CP6 session (fifth pass)

- **A Decimal infinity in an object target of mixed values** is not dropped
  as an infinite float is. The spec pins the application's reading; no test
  covers the edge.
- **Finding 1, the fifth table.** The suite variant M14 does not make its
  test fail: the only visible difference is a stamp written `17900` or
  `17900.0`. That test has no broken copy behind it.
- **Gate time.** After the CP7 judge the per-edit gate takes 17.2 of its 20
  seconds and the self-test about 19 minutes. Pass 7 adds broken copies, so
  it needs a plan for both before it adds them.
- **A p-value for grouped runs.** None is reported (D61). A shuffle of whole
  entities is sound only when each entity holds one label.
- **D49 on clean tables of few-valued columns** stops them from about 4,000
  rows (30 of 30 measured). Settled with the repeat screen (D60).

- **Thin spots of the fifth pass.** M17 and M21 are each held by one test.
- **`CLAUDE.md` says "D1 to D60".** CP7 brings it up to date.

## Found in the CP7 session (sixth pass)

- **A code column that reads as dates.** Rule 2a excludes a whole-number
  column when every value is a valid `YYYYMMDD` date and two differ. A
  random value in range is a valid date with probability 0.037, so a column
  of two or three distinct codes can be excluded by chance. It shows in the
  column accounting, but the caller has no override until the deferred
  role override is built. Resolved by D90 (the eleventh pass): `roles`
  names such a column `"feature"`, and rule 2a is not asked for it.
- **`duplicates="group"` gives no interval on small tables.** About 120
  feature combinations are needed for 30 holdout units.
- **One entity above three quarters of the rows** is the whole holdout, and
  the model trains on the rest, with a warning (D66). Before, some such runs
  stopped with `too_few_groups`.
- **What the older tests prove about an unsaid statement:** nothing, since
  they go through the helper of D65. The five opt-out tests and
  `test_statements.py` carry it.

## Found by the lead's real-data run of the sixth pass (2026-11-22)

- **The fast profile leaves out an entity larger than its cap, without a
  warning.** With an entity column the 2,000-row cap keeps whole entities,
  so an entity of more than 2,000 rows never fits: taxis with Manhattan as
  one entity (82% of the rows) was profiled on the other 1,128 rows, with
  only `dropped_row_cap` to say so. The spec asks for exactly this.
  Candidates: a warning that gives the share left out, or the named error
  that sends the caller to the full profile, as D20 does for wide panels.
  See `docs/measurements/CP7/build-on-real-tables/README.md`.

## After the seventh pass (2026-11-23)

- **Broken copies held by one test each:** F22, M13, M33, M34, M37, M39.
  CP9 gives each a second.
- **The loop's limits were raised** for the slower suite: the suite's time
  limit to 1,800 seconds and a task's to 120 minutes. The test author of the
  seventh pass was stopped at 60 minutes after writing every file; the
  mutation check with 70 variants no longer fits in a test author's run.
- **Pass 7's build on real tables:** `docs/measurements/CP8/build-on-real-tables/README.md`.

## Found in the CP9 session (eighth pass, 2026-11-25)

- **Thin guards.** M43 and M48 each rest on one test case, and the new
  behaviour of `stages.previous_value` at repeated keys has a test but no
  broken copy.
- **One gate run is three times slower on the application than on the
  reference:** `output.same_at_any_n_jobs` took 63 s against 21 s, and timed
  out under heavy load. Find out why.
- **A single series with one row written twice** now scores in band but
  still draws the `autocorrelated_panel_target` warning, on 30 of 30 seeds.
  The warning is truthful about repeated timestamps and misleading about
  the cause.
- **The order reading** warned on 0 of 30 small tables with a legitimately
  strong feature (R-squared 0.90 to 0.99, 50 to 200 rows); it has not been
  run on real tables yet.
- **A noisy copy of a regression target under the random scheme** is
  excluded up to noise of 12% of the target's spread, warned about from 15%
  to 30%, and silent from 35% (spec 10.2, re-measured).

## Found by the lead's real-data run of the eighth pass (2026-11-25)

Both are defects in the contract, not in the build; the application and the
reference agree. See `docs/measurements/CP9/build-on-real-tables/README.md`.

- **The order reading warns about noise columns that hold repeated values**
  (clean diabetes: `age` and `s6`; pure noise rounded to one decimal place,
  or a score from 1 to 40). Step 8 sorts rows of equal column value by the
  target, which makes the target fall across nearly every pair.
- **A copy of the target with five cells changed by a large amount** is
  warned about and kept under time order (headline 0.89 to 1.00), where a
  small change is excluded.
- **Why the judge missed both:** every numeric column of the gate and the
  battery is continuous, and the altered-cell pairs use one size of change.
  The battery needs columns with repeated values and changes of several
  sizes.

## Found in the CP10 session (ninth pass, 2026-11-26)

- **A copy of the target rounded to 40 or 100 values under time order** was
  named by nothing on 3 of 480 tables; the lift of those three was not
  reported. The battery should gain a rounded copy as a carrier pair under
  the claim of D81.
- **Coded copies under time order** depend on how the target moves: on the
  random walks 2 to 30 bands are neither excluded nor warned (at most 3 of
  90), 40 and 60 bands are warned on up to 51 of 90; on a target that does
  not wander, 24 bands or more are excluded. Section 11 states the walks'
  numbers only.
- **A two-column carrier beside a rare class** (5% positives): the first
  column alone ranks the class, so only it is named.
- **A stale gate comment:** `verify/smoke_test.py` still says 38 of 43 runs
  are started on each edit (now 44 of 49).
- **Measurements of pass 9 add 11 MB** to the repo, mostly per-seed tables.

## Found in the T71 escalation (ninth-pass build, 2026-11-27)

- **A test asserted a precondition the build cannot influence.**
  `tests/test_screen_levels.py::test_numeric_bands_with_enough_rows_are_read_by_their_levels`
  chose its table so that every value kept five training rows on the
  reference's split. The spec leaves the split's row numbers open (11), and
  on the build's split one value kept four, so T71 failed on every tier at
  the same line. Fixed by the owner on 2026-11-27: the test takes the first
  table of a fixed series (seeds 9311 to 9410) whose precondition holds on
  the build's own `split_random`; every assertion is unchanged.
- **To check in the next review:** any other test whose table was picked for
  a property of the split (training rows per level, what the holdout holds)
  without computing that property from the build's own split.
- **The same defect stopped T76** (2026-11-27):
  `tests/test_guard_review8.py::test_m62_a_falling_trend_under_the_grouped_scheme`
  checked that its column's means were in order on the training rows, which
  depend on the entities the split holds out; the precondition fails on about
  one split in eight, on the build and the reference alike. Fixed by the owner
  the same way: the first table of the series seeds 9813 to 9912 whose
  precondition holds on the build's own `split_random`.
- **Known to be built the same way and still to fix:**
  `tests/test_order_ties.py::test_a_column_whose_means_rise_with_the_target_is_not_named`
  (seeds 9603, 9605, random scheme). It passes on this build, so it was left
  for the review's sweep; it would fail on another correct split.
- **Spec step 8's sentence on a numeric column read by its levels** ("number
  at least five for each distinct value among them") reads two ways. The
  reference and, since T76, the build both mean rows ≥ 5 × distinct values,
  the convention of step 5's *d* ≥ 9 × *x*; the build first read it as five
  rows of every value. State it as the formula at the next spec edit.

## Found by the lead's real-data run of the ninth pass (2026-11-27)

`docs/measurements/CP10/build-on-real-tables/`. Both findings of the eighth
pass's run and both of review 7 now hold; 22 of 23 earlier cases give the
same skill to every digit.

- **The README does not say that a fall can exceed what a column carries
  alone.** The fall is the chosen model's dependence on the column, and a
  linear model can offset correlated columns against each other: on
  diabetes `s1` falls by 0.424 beside `s2` at 0.062 (the reference, on its
  own split, 0.175). The README explains only the converse (columns that
  share information each fall less). One sentence in "What the headline
  rests on"; Low, documentation.

## Found by the BTC experiment, the first real-data study (2026-11-28)

`experiments/crypto/`, runs `a_up_7d` and `a_down_7d` (time order, gap 7,
full profile, 99 feature columns, 1,264 holdout days).

- **The statement of what the headline rests on names nothing when the
  skill is spread across a family of near-copies.** On `down_7d` (skill
  0.147) it reads `none`, with a floor of 0.144. Yet on the holdout the
  chosen forest's P(down) has a rank correlation of −0.53 with 30-day
  volatility, and that one column alone reaches an AUC of 0.60. Eleven
  volatility columns (close-to-close, Parkinson, Garman–Klass,
  Rogers–Satchell and Yang–Zhang, over 7 to 30 days) carry much the same
  information, so shuffling any one of them leaves the rest and the fall
  stays under the floor. The README explains that columns which share
  information each fall less, but a caller who reads `none` concludes
  that the skill rests on no column. Remedies to weigh: shuffle groups of
  strongly correlated columns together, grouped on training rows only,
  and name the group; or say in the statement when no single column
  clears the floor while correlated columns exist. Medium: the statement
  can mislead. For after the hardening passes.

- **The interval's block length knows nothing of the label's horizon.**
  The moving-block bootstrap uses the cube root of the holdout's
  timestamps: 11 days on 1,258 days. A target that looks 30 days ahead
  overlaps itself for 30 days, so the interval runs too narrow. The tool
  says so in a warning, but cannot widen it. In `experiments/crypto`, with
  blocks of 30 days, the interval on `e_top_30d` widens from 0.512–0.725 to
  0.483–0.736 and no longer clears chance (`scripts/compare_tp.py`).
  Remedy to weigh: an optional argument by which the caller states the
  label's horizon in timestamps, with the block length at least that.
  Medium: the interval can mislead. For after the hardening passes.
- **A finished profile cannot be used forward.** No fitted model leaves the
  run, so the chosen configuration cannot score rows that arrive later,
  and a forward test needs a separate script that refits the configuration
  outside the library. Remedy to weigh: return the chosen configuration's
  fitted pipeline, refitted on every usable row, or a `predict` step that
  takes the run's recorded configuration. That is a new capability, beyond
  measuring how predictable a target is, so it needs a decision of its own.
  Low for phase 1; worth deciding before the UI phase.

## Notes for the framework (ailoop-engineering), not for this repo

- The tests stage does not lock `tests/`, so on a second pass the existing
  tests are protected only by the test plan's wording and a `git status`
  check afterwards.
- `loop/prompts/test-author.md` says every test must fail before the build.
  On a second pass that is not so, and the test plan has to say it instead.
- The self-test accepts a failure mode when any one check that names it
  fails, so a check can sit in the matrix without ever having been seen to
  fail (second review, finding 4).
- A harness session resumed with `claude --resume` loses the stage label
  (`LOOP_STAGE`), so the guard treats it as a build session; the driver has
  no way to resume a harness session with the label set.
- With several helpers editing at once, the edit hook's gate runs overwrite
  each other under `verify/artifacts/runs/` and report false failures.
- When a test the driver has already passed fails, `reverify_done` reopens
  every finished task that has tests, not only the task that owns the
  failing file. Editing one old test for a changed contract can therefore
  rebuild a whole project (D53, D54).
- The driver counts `docs/` as application code, so measurement scripts
  appear as judge-awareness warnings in every build report.
- A test that is red before the build can be red because of a
  precondition only the reference's open choices satisfy, not because the
  behaviour is missing. The tests stage cannot tell the two apart, so the
  build fails on every tier and only an escalation gets out (T71, pass 9).
  The test author's prompt could require that a precondition resting on an
  open choice is computed from the build's own seam, and that it fails with
  a message naming the precondition.

## Found by the review of the eleventh pass (2026-12-15)

The review's verdict on the pass as first built was "fix first"; its two
main findings are built with the pass (D91) and are not listed here. What
is left:

- **Fixed with the pass, in the judge:** the reference raised an
  `infinite_values` warning for any column with infinite cells, whatever its
  role, where the spec gives it to a numeric column that is or would be a
  feature. The application was right. No generated table drew an identifier
  with an infinite cell, so the two had never been compared on one; the
  eleventh pass's series now draws it.
- **A kept leak forced in reads as reassurance where the column is a date
  or a lag.** The `leak_screen_overridden` and near-perfect warnings ask
  whether the column is known before the outcome. For a date under
  `time_col=False` the date warning now stands beside them (D91); for other
  columns the caller's statement is taken. Candidate, with the deferred
  item above: skill with and without the kept columns.
- **Every override test but a few runs the random scheme under the fast
  profile.** The review ran the grouped scheme, time order with entities,
  the fast cap and the full profile by hand and found both sides right; the
  pass adds a case of each. A fuller matrix would be a type-matrix file for
  `roles`, as `tests/test_type_matrix_group.py` is for the entity column.

## Proposed after the twelfth pass, not decided (2026-12-16)

1. **Settings and grids of a family set by the caller,** so that a range of
   them can be run (the owner's request; D92, alternatives). Built as the
   fifteenth pass (D108 to D112).
2. **A warning for a network fit that never learned** (the second review of
   the twelfth pass, `docs/reviews/pass12-independent-review.md`). On a rare
   class the network's final fit can keep one of its first passes, and the
   headline is then far too low with nothing to say so. Proposed: name a
   final fit whose best inner loss is not below the loss of the class shares
   alone (in a regression, of the mean). Of the three clear cases measured,
   two meet that test exactly and the third is within 8%. D93 rejected a
   warning as a substitute for the loss rule, not beside it. It needs its
   decision, a measured threshold and a check before it is built.
3. **The network's inner tenth drawn by entity, by time or by the sets of
   `duplicates="group"`,** where the caller declared one (spec 11 states the
   limit as it is). A change of rule: it needs its decision first.

## Proposed with the thirteenth pass, not decided (2026-12-24)

1. **The average of the two best models as a candidate of `forecast()`.** On
   the 29 series of `docs/measurements/CP14/` it came 2% below the single
   choice in typical error, and its worst case was milder (3.7 against 6.8 times
   the simple guess's error).
2. **Columns known in advance** (a holiday, a planned price), given for the rows
   after the last one.
3. **What a forecast rests on:** which columns and which past values, by the
   shuffle of D77.
4. **Two seasons at once** (a day and a week in hourly data).
5. **A second implementation of `forecast()`** for the generated-table test, if
   a fault gets past `verify/forecast_check.py` (D98).

## Proposed with the fifteenth pass, not decided (2026-12-30)

1. **A cap on a fit of the svm that does not end.** None is set unless the caller
   sets `svm.max_iter` (spec 11). A cap high enough never to touch a usual setting,
   with `not_converged` naming the fit, would end a run that nothing else does.
2. **A search in stages** for more settings than a grid can hold: few rows first and
   the best of them on more. What ran would then depend on the data (D108,
   alternatives).
3. **The metric the folds choose by,** said by the caller: average precision on a
   rare class, the absolute error where a few rows carry the squares.
4. **A model's scores as chances:** calibration on the folds, for every family alike,
   where the caller asks for it (spec 4.1.3, 10.15 C).

