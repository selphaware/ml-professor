# Predictable Professor (phase 1)

A Python package, `predictable_professor` (on PyPI `predictable-professor`,
D114), that measures how predictable one target column of one table is, and
predicts one column of numbers ahead in time (`forecast()`, "Predicting
ahead", below). The contract is `spec.md`. The decisions behind it are
`docs/DECISIONS.md` (D1 to D114). The build order is `plan/tasks.json`; what
the tests prove is `plan/test-plan.md`. The method and the table of common
failures are in the skill `predictable-professor-build`.

## Definition of done

All of these exit 0, run from the repo root:

```
python verify/smoke_test.py predictable_professor
python verify/forecast_check.py predictable_professor
python -m pytest -c tests/pytest.ini --rootdir . --confcutdir tests -p no:cacheprovider tests
```

**`python` in every command of this file is the project's interpreter, not
the bare command (D89):** the interpreter of an environment that holds the
pinned libraries of `requirements.txt` and pytest 9.2.0. On the owner's
machine that is `E:\CODE\ml-professor\mlprof_env\Scripts\python.exe`, and
bare `python` there does not run (Environment, below). Anywhere else it is
whatever environment was made for the project: nothing in the package, the
tests, the judge or the loop names a folder or an interpreter of one machine.

**The long proofs on GitHub (D89).** `.github/workflows/long-proofs.yml`
runs, on Linux runners of 4 cores, what the per-edit gate leaves out: the
suite, the full gate, the gate's self-test, the mutation check over every
variant in shards of twelve, the whole battery, the whole generated-table
test, and the forecast judge with its self-test and its faults against the
tests. Run it by hand (Actions > Long proofs > Run workflow, all of them or
one); it also runs on a pull request that changes the workflow. Its suite
leaves out only the seven `tests/test_judge_tools*.py` files, because it runs
those two tools directly, once instead of seven times. It publishes nothing.
On 2026-12-12, with the tenth pass and D89 in place, every job passed: the
suite 2,368 tests; the gate 67 checks; the self-test 51 broken copies and 67
pairs; the mutation check 132 variants; the battery 1,718 pairs holding, 7
stated limits and 0 open; the generated tables 1,300 agreeing
(`docs/measurements/CP11/reports/long_proofs_github.txt`). On 2026-12-15,
with the eleventh pass as merged, every job passed again: the suite 2,652
tests; the gate 74 checks; the self-test 58 broken copies and 74 pairs; the
mutation check 156 variants in thirteen shards; the battery 2,089 pairs
holding, 9 stated limits and 0 open; the generated tables 1,400 agreeing
(`docs/measurements/CP12/reports/long_proofs_github.txt`). On 2026-12-29,
with the fourteenth pass as merged (D107), every job passed again: the suite
3,224 tests; the gate 82 checks; the self-test 66 broken copies and 82 pairs;
the mutation check 179 variants in fifteen shards, the good reference failing
none of 2,899; the battery 2,345 pairs holding, 9 stated limits and 0 open;
the generated tables 1,500 agreeing; the forecast judge 22 checks, 33 broken
copies and 83 of 83 faults seen by the tests
(`docs/measurements/CP16/reports/long_proofs_github.txt`). On 2026-12-30, with
the fifteenth pass as merged (D108 to D112), every job passed again: the suite
3,703 tests; the gate 92 checks; the self-test 76 broken copies and 92 pairs;
the mutation check 206 variants in eighteen shards, the good reference failing
none of 3,278; the battery 2,635 pairs holding, 9 stated limits and 0 open; the
generated tables 1,700 agreeing; the forecast judge 29 checks, 41 broken copies
and 99 of 99 faults seen by the tests
(`docs/measurements/CP17/reports/long_proofs_github.txt`). **They no longer
finish within 50 minutes:** the run of 2026-12-29 took 13 minutes for the suite, 40 for the
battery, up to 75 for a mutation shard, 2 hours 5 minutes for the forecast job
(its limit is 240 minutes: D107) and 3 hours 39 minutes for the self-test. Since the fifteenth pass the faults of
`forecast()` run in shards of their own, twenty to a job. Not run there:
`loop/run_loop.py doctor`, which is about the owner's machine.

One gate check alone: add `--only <check id>`. The per-edit run adds `--fast`,
which leaves out the slow checks (`--list` marks them); they run when you finish. A gate failure
names the dataset, the value and the likely cause; the files it read are in
`verify/artifacts/runs/<run>/` and the data in `verify/artifacts/data/`. That
folder always holds the last gate run on the build: the gate's own self-test
writes to `verify/artifacts/selftest_runs/<fixture>/` instead (D46).

One file of the suite takes several minutes: `tests/test_judge_tools.py` runs
the judge's two other tools on the build, the perturbation battery and the
generated-table test ("The judge's two other tools", below; D72). For the
ninth pass it accepts exactly the failures that pass's plan lists, and so
does `tests/test_judge_tools_pass8.py`; the strict test of the two tools,
`tests/test_judge_tools_pass9.py`, belongs to the pass's last task: it is
red until the tasks before it are built (D78 point 8). The tenth pass's
strict test is `tests/test_judge_tools_pass10.py`, owned by T84; that pass
was built in one session (D88), so no list of failures it owns was written,
and the three older files are as the ninth pass left them. The eleventh
pass's strict test is `tests/test_judge_tools_pass11.py`, owned by T89; that
pass too was built in one session (D90). The twelfth pass's is
`tests/test_judge_tools_pass12.py`, owned by T94, built the same way (D92). While working on another task, run that
task's own test files.

## The methodology in five lines

1. Count every row and column; drop only rows with no target (or no time value), and say how many.
2. Decide the task by a stated rule (a classification has two classes or more); split off a 25% holdout first: at random, in whole entities when `group_col` names a column, or the latest whole timestamps when `time_col` names one. The caller says which, in every call (D63).
3. Choose a model by five folds inside the training rows only, with every preprocessing step refitted inside each fold.
4. Refit the chosen one on the training rows and score it once on the holdout, as skill over a baseline (ROC AUC against 0.5, and with three classes or more the mean of each class's ROC AUC against the rest, against 0.5; squared error against the training mean or the previous value). If it raises there, the next in the ranking takes its place: the holdout never takes part in the choice.
5. Report it with an interval and a p-value from the holdout predictions, and with every exclusion, warning and limitation. Where a baseline's error is exactly zero, skill has no value and is reported as null, with the reason; the score keeps its interval.

**The headline is computed only on rows no fitted step has seen.**

**No number that is not finite is ever written, or turned into null (D44).** A
null means "does not apply" or "cannot be computed, for the reason stated
beside it", and nothing else. A squared error overflows above about 1e154, so:
the baselines are scored on the holdout before anything is fitted, and one
that is not finite stops the run with `non_finite_score`; a configuration
whose prediction or fold score is not finite is failed, like one that raised;
a holdout score that is not finite stops the run, with no fallback. Spec
section 3, "Numbers that are not finite", has the seven rules in order.

**A holdout row whose copy is among the training rows has been seen in all but
name (D49, D53).** Under the random scheme the tool counts the holdout rows
that have a copy among the training rows: the same value in every feature
column and the same target, compared as a seam step is handed them. When more
than 1% of the holdout rows, and at least 10 of them, have one, the run stops
with `holdout_copies_in_training`, before any model is fitted, unless the
caller passed `duplicates="keep"` (`--duplicates keep`); then it runs, with a
`holdout_copies_kept` warning. The count and the share are always reported.
Under time order the rule does not apply. Spec step 8a. A third value,
`duplicates="group"` (D57, D62), keeps together the rows that agree in every
feature column, whatever their target: no combination of feature values is on
both sides of the split or in two folds. The target plays no part in forming
those sets, and the count of step 8a still reads it: a copy is equal in every
feature and the target. The message of the stop says when each answer fits,
`"keep"` first (spec 5.4). **Under `"group"`, when the leak screen excludes a
column and one holdout row then agrees with a training row in every feature
that is left, the run stops** with `holdout_copies_in_training`, with no
threshold, and names the column (D69, D72): in every finished run under
`"group"` no combination of the features that reached the models is on both
sides. The `same_features_grouped` warning says what `"group"` measures: whether
a combination the model has not seen can be predicted. **A copy is an exact copy.** One that differs in any
column (an added column, a batch number, a value changed by 1e-9) is not
detected in this version; the broader screen was measured and withdrawn (D60;
`docs/measurements/CP6/`). The caller's control is `group_col`.

**Every call says two things, and the tool assumes neither (D63).** Whether
the rows are ordered in time: `time_col` is a column's name or `False`
(`--time-col COLUMN` or `--no-time-order`). Whether rows belong together:
`group_col` is a column's name or `False` (`--group-col COLUMN` or
`--no-entities`). `None`, the default of each, means "not said", and a call
that leaves either unsaid stops at step 5 with a named error, whatever the
table holds: `time_order_undeclared` when time order is unsaid, with a message
that asks for both when both are; `entities_undeclared` when only the entities
are. On the command line that is exit code 3, never 2. It comes after an
invalid argument and after every error of steps 1 to 4, and before every later
one. **A run never goes ahead or stops because of a date form or an
autocorrelation:** those are warnings beside the caller's own statement
(`date_column_undeclared` under `time_col=False`,
`autocorrelated_panel_target` under `group_col=False`), as they were. The
step functions of `predictable_professor.stages` take what they are given.

**Dates written as whole numbers are dates (D66).** A column in which every
value is a whole number that reads as a calendar date written `YYYYMMDD`,
years 1900 to 2100, with at least two distinct values (an integer column, a
float column with gaps, or text of eight digits) is excluded with the reason
`datetime`: rule 2a of step 5, asked before the id-like rules. It is named by
`date_column_undeclared` under `time_col=False`, and accepted as the time
column, ordered as numbers. Day counts and `YYYYMM` are not seen: a stated
limit (spec 11).

**A sentinel does not switch that rule off (D69, D72).** The column is judged
by its distinct values, so a value that is no date (`99991231`, `0`, a
mistyped date) counts once however many cells hold it: it is a date column
when at least two distinct values read as dates, and at least nine do for
each distinct value that does not, or at least five beside at most two. A
share of the cells is never the rule. **As the time column, a value that is no
date stops the run** with `time_column_invalid`, naming the value and the rows
that hold it: it is never ordered as a number, and never dropped without the
caller's say. `YYYYMMDDHH` and period labels are not seen: stated limits, and
no rule is added for them in the hardening passes (D71).

**A declared entity column keeps the rows of one entity together (D57).** With
no time column: the grouped scheme, whole entities on one side of the holdout
and in one fold; under the fast profile whole entities under the cap; the
interval from resampled entities (`bootstrap_groups`, none under 30 holdout
entities) and no p-value. Under time order the split is by time as ever, and
each entity has its own previous value as a baseline, in the headline and in
the leak screen. Which rows land where is open; the five properties of spec
step 7 are the contract.

**The grouped holdout holds a quarter and no more than it must (D64, D66).** A
unit joins the holdout while the holdout stays under a quarter of the rows;
the smallest unit passed over completes it; every unit it can spare goes back
to training. So it holds at least a quarter, needs every unit it has, and
holds less than a quarter plus one unit, the smallest such that the units no
larger than it hold a quarter (property 3 of spec step 7; for classification,
for the units of each class). A unit of a quarter or more of the rows it is
drawn among is named: `large_group_kept_in_training` when smaller units fill
the quarter, so the headline never tests it; `large_group_is_holdout` when
they cannot, and that one unit is the holdout.

**The fast profile never leaves out a large entity (D70, D72).** With an
entity column and no time column its cap keeps whole entities, and always one
that holds a quarter or more of the usable rows; the smaller ones are taken in
an order drawn from the seed. When an entity is larger than the cap of 2,000
rows, or the large ones do not fit under it together, the run stops with
`fast_profile_group_too_large` and sends the caller to the full profile; when
the full profile would stop too, its own error is raised. For entity columns
only: under `duplicates="group"` the cap is a sample of rows.

**The caller sets a model's parameters and the number of folds (D108 to D112; spec 2.8).**
`params` maps a family that runs to its parameters, each one value, several, or a range
(`{"min": 0.1, "max": 100, "times": 10}`; `--param svm.C=0.1:100:x10`). Every combination
runs, in the catalogue's fixed order (`params.py`; spec 4.1.1), and none of that family's
usual settings. `folds`, 2 to 20, is how many folds compare the configurations: 5, and 3 in
`forecast()`, when nothing is said. The rules nothing may bend:

1. **The folds choose, and the chosen setting alone is scored on the holdout, once,** however
   many are asked for. No number of the holdout is written for another setting (F63).
2. **`folds` moves neither the holdout nor any verdict of the leak screen,** which reads its
   own five folds (three in a forecast) whatever the number (F62, M118, P37).
3. **Every value is checked before anything is loaded, and what would be ignored is refused:**
   a family that does not run, a parameter of the other task, a value it does not take (F67,
   M115, M116, M119). At most 200 values for one parameter and 1,000 settings. Whatever a value
   is, it is refused by name or taken: never an error of Python's own (`cp17_helpers.ODD`).
4. **With neither passed every run is what it was,** but for `input.folds` and `input.params`.
5. A parameter is scikit-learn's of the same name. The exceptions are the tool's own: the
   network's three of its loop, `svm.max_rows`, and **`linear.alpha` 0, which is fitted by
   least squares and never by `Ridge`** (M130: weights of 1e14 beside a category).

**`lasso` and `svm` are families the caller names, never defaults (D109; spec 4.1.2, 4.1.3).**
The fixed order is `linear`, `lasso`, `tree`, `forest`, `boosting`, `svm`, `network`; ridge
regression is `linear` in a regression, and is not built twice. Both put a regression's target
on the mean and the spread of the rows of each fit (M120, M121). A fit of the svm uses at most
5,000 rows, drawn at random, within each class (`svm_rows_drawn` says so; M122, M123). **Its
scores are not probabilities:** they are written between 0 and 1 in the machine's own order and
never through a logistic, which would tie rows it tells apart (M124).

**Two readings are pinned as the application has them (D72):** one
`fold_not_scored` warning for each fold not scored, and `input.duplicate_rows`
counted with a cell that cannot be hashed compared by its text.

**Under time order a regression always has the previous value as a baseline
(D73, D74).** With no entity column it is the mean target of the timestamp
`gap + 1` distinct timestamps before: with one row for each timestamp that is
the row before, and one repeated row changes nothing else. Both baselines are
scored and reported, and the lower error is the headline baseline, a tie
going to the training mean. `stages.previous_value` no longer refuses
repeated keys. The panel warning, `autocorrelated_panel_target`, names the
baseline the run used, in a fixed text (spec 5.4).

**The leak screen has its readers and two readings (D74, D76, D77).** Beside
its tree a column is read, in a regression, by a straight line that a few
rows cannot move (the median of paired slopes), and in a classification
directly, with no minimum leaf. **Since D77 it is also read by its levels,**
in both tasks: every categorical column, and a numeric column whose training
rows hold at least five rows for each distinct value. A validation row is
given the mean target of the fold's training rows of its level; **a row whose
level the fold's training rows do not hold is not scored** (D78 point 5),
and the reading has a value only with at least 20 rows scored and, in a
classification, 10 of each class or all of one. So the target cut into 16 or
more bands, with labels in any order, is excluded under the random scheme;
six to eight bands are warned about, and four or fewer read like an honest
column and are only named (D80 point 3). Under time order on a wandering
target the latest rows' levels are new, and a coded copy is mostly neither
excluded nor warned about (spec 11). The `suspected_leak` message of such a column says to
declare it as `group_col` if it names the entity each row belongs to (D78
point 6). The column's skill is the better reader's, against
every baseline, the lower counting. Rule 2 (0.98, excluded) leaves unscored
the 1% of rows the column misses by most and the 1% the baseline misses by
most; rule 3 (0.90, warned) scores every row. In a regression the training
rows whose target lies more than 10 median deviations from the median, or 10
median steps from its previous value, are set aside from the whole screen
when they are at most 1% of the training rows. **The warning tier has a
second reading, of a column's order (D76):** for a numeric column of a
regression whose skill has a value below 0.90, when the target, put in the
column's order, moves the other way between at most 10% of neighbouring
training rows and does not follow its own previous value as closely. It
raises `strong_single_column` and excludes nothing. **Rows of equal column
value are never put in the target's order (D77 point 4):** the share is
taken over every pair of rows between neighbouring distinct values, so a
column of noise with repeated values is not named. **When more than 1% of
the training rows are marked as far off, none is set aside, but rule 2 still
leaves its 1% unscored and is read against each fold's training median as
well (D77 point 5, D78 point 7):** a copy of a long-tailed target with five
cells moved is excluded. A column whose skill
cannot be computed is flagged by no rule and by neither reading (D36). Spec
step 8 has every count.

**One row or one value: the tool says so and changes no number (D74, D76).**
For a regression it reports the share of the squared error that the largest
row carries, and that row, for the model and for the baseline, on the holdout
and over the selection folds (`headline`, `cv`, every record of `models`),
with one `largest_row_dominates` warning for each of the four statements
above 0.5. And one `extreme_value` warning names each value far outside all
the other values of a numeric feature or a regression target: its gap to the
next value inward is more than 30 times the spread of the ten distinct values
after it. The score, the skill and the choice of model keep that row and that
value. Spec step 11.

**Where the folds cannot choose, no choice is made (D74).** Under the grouped
scheme the training rows and the validation rows of each of the five folds
are counted; when some fold has fewer than 50 training rows and fewer
training rows than validation rows, every fold is still scored and reported,
the configurations are ranked in configuration order, and one
`selection_not_made` warning is raised. D38's fallback then follows
configuration order too (spec step 9).

**A whole-number identifier is one in any row order (D19, D74).** Rule 8b of
step 5: every value distinct, and consecutive or strictly ordered in file
order; or more than 95% of the values distinct and the distinct values
filling at least half of their range. So shuffled rows, missing rows or a few
repeated rows leave it `id_like`. A distinct whole-number measure in a table
sorted by it is still excluded wrongly: a stated limit (D31).

**The rows of a fit are handed over in a pinned order (D74):** under time
order in time order, the rows of one timestamp in file order; otherwise in
file order. A forest draws its rows by position, so two builds agree only
when the order does (spec 2.6, step 9).

**The headline says what it rests on (D77, D78, D80, D81).** On every
finished run each feature's record holds `shuffled_score`, the chosen
configuration's score on the holdout with that feature's holdout values
shuffled (the mean of five shuffles, on a stream of their own; nothing
refitted), `shuffled_skill` and `skill_fall`. Copies of one another as the
models receive them (the same matrix column within 1e-9, or its negation;
the same block of level columns) are shuffled together and share one fall.
`headline.rests_on` lists the features whose fall is at least
`headline.rests_on_floor`, the larger of 0.05 and the half-width of the skill
interval (or of a bootstrap of the holdout rows where there is none), at
most five, largest first; the console summary prints it. **A headline skill
of 0.98 or more always carries one `near_perfect_headline` warning** that
names those columns and asks whether each is known before the outcome, in
both tasks and every scheme: an easy table carries it too. A model that
cannot predict a shuffled matrix leaves that feature's keys null with a
`shuffled_score_not_computed` warning; the run finishes. **Under time order a
holdout of half of the rows or more is named** by `holdout_far_above_quarter`
(D77 point 6). A carrier of the target that the screen does not read is a
defect only when nothing names it and the headline rises with it by more
than the unperturbed run's floor (D77 point 9, D80, D81; spec 11).

**A classification has two classes or more (D85, D88).** Under
`task="auto"` a target that is not numeric (text, a category, dates, any
object) with three or more values is a classification by the rule; a
numeric target of 3 to 20 values still stops with `task_ambiguous`, whose
message names both declarations, and runs only when the caller declares
`task="classification"`. The classes are sorted as before and the models are
handed codes 0 to *k*−1 in that order; `task.positive_class` is null. The
metric is `roc_auc_ovr`, the mean of the classes' ROC AUC against the rest,
each class counting equally, against 0.5; `headline.class_scores` holds each
class's score, holdout rows and skill, with no interval, and
`predictions.csv` is `row,y_true,p_0,...,p_{k-1}`, one probability for each
class in the order of `task.classes`. **Every class needs 10 rows**
(`too_few_rows` names the classes; nothing is dropped or merged), **a class
with no row in the holdout or in the training rows stops the run with
`class_missing`**, and a fold or a resample that lacks a class is not scored.
Under the grouped scheme a unit counts with the class most of its rows hold,
the last in class order among equals, and the holdout is drawn once for each
class. The leak screen's three readers (the tree, a direct tree of at most
*k* leaves, the reading by levels with its floor for each class) are scored
by the macro skill against 0.98 and 0.90; **the class reading** warns,
with `strong_single_column`, about a column that tells one class from the
rest with a skill of 0.98 or more, and never excludes it. **Every binary and
regression run is unchanged:** the same rows, numbers and `predictions.csv`;
`profile.json` gains `headline.class_scores`, null, and the
`whole_number_regression_target` message a new ending. Stated limits (spec
11): the mean can hide classes that cannot be told apart, and the class
scores show it only where the easy class is small (each is a class against
all the rest); class scores carry no interval; boosting's time grows
with *k*; a numeric target of 3 to 20 values needs a declaration. **Do not
add a rule for a stated limit.**

**The caller can overrule a column's role (D76 point 5, D90).** `roles` maps
a column's name to `"feature"` or `"excluded"` (`--role COLUMN=ROLE`, any
number of times, cut at the last equals sign). `None` and `{}` say nothing.
An invalid `roles` is an `InputError` before anything is loaded: not a
mapping, a key that is not text, a value that is not exactly one of the two,
or a key that is the target, the time column or the entity column. A key
that is no column is `column_not_found`. **`"excluded"`:** a column the
rules make a feature gets the reason `excluded_by_caller`, keeps its kind,
counts and step 5 warnings, and reaches no model, the screen, the copies of
step 8a, the sets of `duplicates="group"` or the collision rule; a column
the rules exclude anyway keeps the tool's own reason and warnings.
**`"feature"`:** rules 2a, 6a and 8b of step 5 are not asked for that
column and the others decide; where one of the three would have decided,
one `role_overridden` warning holds the reason it would have given; where
the others still exclude the column the run stops with
`role_override_refused` (`RoleOverrideError`), after the two statements are
asked for and before `feature_name_collision`. So a text identifier cannot
be forced in: rule 6b refuses it. **The leak screen reads a column named
`"feature"` as it reads every feature and never excludes it:** where rule 1
or 2 would, it stays a feature, `leak_rule` holds the rule, one
`leak_screen_overridden` warning names it, and it gets no `suspected_leak`
and no `strong_single_column` warning. Every other column is screened as
before. `input.roles` holds the mapping in the table's column order, `{}`
when nothing was passed, every key and value plain text. **With no `roles`,
every run is what it was** but for that key. Stated limits (spec 11): a kept
leak drives the headline; no override declares a kind or gives the role
target, time or group. **Do not add a rule for a stated limit.**

**A column forced in can hide copies; the run goes ahead and says so (D91,
the owner's ruling).** A feature that a `role_overridden` warning names is
an overruled column. Every feature is compared when copies are looked for,
overruled columns among them: the copies of step 8a, the sets of
`duplicates="group"`, the stop of D69 and rule 10 of spec 5.3. Such a column
usually differs from row to row, so noise with every row written twice,
which stops with `holdout_copies_in_training`, finishes once its identifier
is forced in (skill 0.637 where the truth is 0). **One `copies_rule_bypassed`
warning names it,** exactly when: there is no time column; some feature is
overruled and some is not; the holdout rows with a copy among the training
rows, counted in the target and in every feature that is not overruled,
number more than 1% of the holdout and at least 10; and the count of step 8a
itself does not meet that rule. Its message holds that count, the overruled
columns' names and the word `duplicates`. It changes no number and stops
nothing, under every value of `duplicates`, and adds no key to the output.
The pass first left such a column out of the comparison, so that the run
still stopped; the owner chose this reading. **It is a stated limit (spec
11): do not add a stop for it.** **A date column forced in is still named
as a date:** under `time_col=False` it keeps its one `date_column_undeclared`
warning beside `role_overridden` (its message does not say `excluded`), and
the message of `time_order_undeclared` still names it. An override never
silences what the tool says about the caller's own statement.

**The caller chooses the model families (D92, D109).** `models` is `None` or a
list, tuple or set of family names (`--models NAME[,NAME...]`): `linear`,
`lasso`, `tree`, `forest`, `boosting`, `svm`, `network`. The families that run are those
named, **in that fixed order whatever order was passed**; `None` is the
profile's default set, which is what it always was (`linear`, `forest`,
`boosting` under `full`; `linear`, `tree` under `fast`). Under `full` any of
the seven may be named (`tree` is the one configuration `tree-0`; all seven
are 37 configurations); under `fast` only `linear` and `tree`. An invalid
`models` is an `InputError` before anything is loaded: another type (a bare
text is refused), empty, an item that is not text, a name that is not one of
the seven, or any but `linear` and `tree` under `fast`. **A default
family left out is named:** one `default_family_left_out` warning, never
when `models` is `None` or names every default family. `input.models` holds
the families of the models table, in table order. Under the seam the seam's
families run whatever `models` holds.

**The iteration cap is the caller's, and a fit that stops at it is named
(D75, D92).** `max_iter` (`--max-iter N`) is a whole number of at least 1,
default 1000, handed to the logistic regression, the lasso and the network and
to nothing else: boosting's own `max_iter` is its number of trees and the
svm's its own cap, libsvm's ten million steps by default, and both are parameters of theirs. When any fit of any configuration ends at the cap, in the folds,
the final fit or the fallback, one `not_converged` warning names every such
configuration in table order and the cap; the fit's result is used as it
is. **No `ConvergenceWarning` reaches the caller's Python `warnings` from a
built-in fit.** `input.max_iter` holds the cap.

**The network is a family the caller names, never a default (D67, D92).**
`network` is scikit-learn's `MLPClassifier` / `MLPRegressor` (adam, relu, a
learning rate of 0.01) with a grid of six (`hidden_layer_sizes`, `alpha`),
under the full profile only. **In a regression its target is standardised on
the rows of each fit,** and the predictions are turned back before anything
reads them. **With neither argument passed, every run is what it was** but
for `input.models` and `input.max_iter`.

**The network stops on the loss of rows held out inside the fit, never on
accuracy (D93, the owner's ruling after the review).** The tool trains it
one pass at a time (`partial_fit`): a tenth of the fit's rows is held out,
within each class in a classification, and never trained on; after each
pass the log loss on it, or in a regression the squared error on the
standardised target; a pass is the best so far when its loss is lower by
more than 0.0001; thirty passes without one end the fit, and so does
`max_iter`; the weights of the best pass are kept. Spec 4.1 has it step by
step, and both builds follow it call for call. scikit-learn's own early
stopping reads accuracy, which on a rare class never improves on the first
pass: the family alone reported no skill on 7 of 18 tables where the linear
model found 0.68 to 0.81. **`not_converged` names a network configuration by
the tool's own count:** a fit that made `max_iter` passes and that patience
had not ended. The patience and the learning rate are the owner's ruling of
D92 on a measurement.

**Stated limits of the model list and the network (spec 11).** A headline
from a narrowed list measures fewer kinds of model. **The highest headline
among several runs with different `models` lists has been chosen on the
holdout:** families are compared inside one run, by naming them together,
where the folds choose. The inner tenth is drawn without regard to time
order or entities; it decides when a fit stops and which pass is kept, and
no reported score. Where a fold trains on a handful of rows the network
cannot run. **On a rare class the network alone can still score far below the
default set, always too low and never too high:** the inner tenth of the
final fit holds about 7.5% of the class's rows, so a class of about 100
rows or fewer leaves under ten to stop on (with 2% of 2,000 rows, worse
than the linear model by more than 0.20 on 3 tables of 16). Name `linear`
beside it. **Under `duplicates="group"` a row's copy sits on the other side
of the inner split:** the fit runs on towards the cap, slower and no
better, with no number inflated. One extreme target value takes the
network's standardisation with it; `extreme_value` names it. **Do not add a
rule for a stated limit.**

**Nothing is open (D73, D74, D76).** The faults that the judge's two other
tools listed as open are built in the eighth pass. What is left is stated
limits, each with its decision and its numbers in spec section 11: under time
order a copy of the target with noise above 1% of the target's spread can be
kept in silence, and one with more than 1% of its cells altered is warned
about, not excluded (D76); a lag is excluded as a suspected leak under
`time_col=False` (D31, D76); a value that is not far outside its column is
not named; an exact copy of the target is named by no rule where a baseline
of the screen has no error (D36). **Do not add a rule for a stated limit in a
task that does not own it:** each needs its decision first. Multiclass
classification (D85) is built, with the tenth pass (D88), a caller's
override of column roles (D76 point 5) with the eleventh (D90), and the
caller's choice of families, `max_iter` and the network family (D67, D75)
with the twelfth (D92), and a caller's settings and folds, the lasso and the
svm with the fifteenth (D108 to D112).

**No input ends in an error that is not named (D50 to D52).** Whatever type a
column has and whatever it holds, in any role, the run ends in a result or in
a subclass of `ProfileError`. Three rules carry most of it (spec steps 1a, 3
and 5): an object column that holds only numbers (`Decimal`, booleans or whole
numbers with `None`) is read as the typed column it stands for; whole numbers
are compared exactly, as time keys above 2**53 and when distinct values are
counted; whole numbers too large for 64 bits are excluded with a warning as a
spare column and are a named error as the target or the time column. Every
column excluded as `unsupported_type` gets a warning naming it. Since the
fifth pass (D57): each object column is read once, over all loaded rows, so
an odd cell in a row that is dropped for another column's empty cell gives
the same named error as in a usable row; an infinite float in an object
target is a missing target; and no `ProfileResult` can be made from a
document that holds a float that is not finite, in any part of it.

## Predicting ahead (D94 to D106, D108 to D112; spec 13)

`predictable_professor.forecast(data, target, time_col, steps=1, ...)` predicts the next
`steps` rows of a column of numbers and measures how good such predictions were
on the latest quarter of the series. It is beside `profile()` and changes
nothing in it. Modules: `ahead` (the run), `series` (one series: split, inputs,
choice, scores), `sarima`, `moves` (the `predalpha` family and how far), `spacing`
(the calendar), `forecast_result`.

1. **An origin is the row a forecast starts from.** Everything up to it is known,
   nothing after it is: not in the past a model reads, not in the other columns
   (read on the origin's own row), not in SARIMA's state.
2. **The holdout is the latest quarter and decides nothing.** Three expanding
   folds before it choose; the chosen configuration is fitted on the training
   rows, scored once from every origin, then fitted again on every row for the
   forecast itself.
3. **Skill is against the best of five simple guesses at each step,** picked on
   the holdout. The simple guesses are candidates too: where no model beats them
   in the folds, one of them is the forecast, and the result says so.
4. **`beats_simple_guess` is `yes` only where the interval of the skill lies above
   0.** Never soften it. The interval needs four blocks of the holdout and is
   stretched by Student's t (D102): neighbouring origins share their steps.
5. **The leak screen is asked at every distance, of later values and later
   changes (D100):** a column that holds either is excluded and named. Beside a
   later change stands what the target's own past says of it, so an honest column
   that repeats the past is left alone. Where the choice rests on the columns,
   `columns_decide` asks about them by name.
6. One series unless `group_col` names the column; five at most; each with its own
   split, choice and forecast, and the columns' roles in common.
7. SARIMA is statsmodels' (a fifth pinned library), imported only by a run that
   has it. `profile()` refuses the name.
8. A run loads what it computes with **before** it limits the threads
   (`ahead._load_libraries`): a limit reaches only the libraries already loaded,
   and the first call of a process would compute otherwise than the next. Check
   the threads, not only the numbers: on some processors four threads give the
   numbers of one.
9. **Rows are ordered by moment; the calendar is read, and times are written, on
   the table's own clock (D101).** Never read a day, a month or a season in UTC.
10. **The range is of the errors' ranks only with ten stretches of the step's
   length in the holdout,** wider by Student's t with fewer, and always holds its
   own forecast (D102).

11. **`predalpha` is a family the caller names, never a default (D103, the owner's
   ruling):** PredAlpha, a sixth pinned library, imported only by a run that names
   it; `profile()` refuses the name. It reads changes (percentages where every
   training row is above zero, differences otherwise), one series at a time, in one
   walk: what it says from an origin is made from the rows up to it and no other,
   and it learns through the holdout, where the other families are fitted once
   (D104). It says nothing until it has seen more than 120 changes: on a series of
   under 326 rows it is `failed` in the models table and named. **Never stand in a
   number for it there.**
12. **How far (D105):** where the family ran, `how_far` in the series' record and
   `how_far.csv` hold the size it expected of every holdout row's change, from the
   row before, against the best of five simple guesses of size; `yes` only where the
   interval lies above 0, as in point 4. Its own low and high are for nine rows in
   ten and are reported beside the share they held; the low and high of
   `forecast.csv` are never PredAlpha's. It is of the next row, whatever `steps` is.
   The gain over a good simple guess is small, and the result must go on saying so.

13. **`params` and `folds` are `profile()`'s (D108; spec 13.11),** with SARIMA's orders and
   PredAlpha's settings beside the seven families. An order left out is that of the first
   usual setting. With several settings of PredAlpha, how far is said by the one whose sizes
   came closest **before** the holdout (P38). Where a series has no room for the folds asked
   for, `fewer_folds` says how many ran.

The judge is `verify/forecast_check.py`: twenty-nine checks, forty-one broken
copies (P1 to P41), its own `--selftest`. `verify/forecast_mutations.py` runs
`tests/test_forecast_*.py` against those copies and fifty-eight more (Q1 to Q58). Both
hold the broken line as text: **when a line they name changes, they stop with a
harness error, and the fault is brought up to date in the same change.** There is
no second implementation of `forecast()`: the battery, the generated tables and
`verify/mutation_check.py` are about `profile()` alone, and that check leaves the
forecast tests out.

## Output

`profile(...)` returns a `ProfileResult`; with an output folder it writes
`profile.json` and `predictions.csv`. Full schema: `spec.md` section 5.

| Part of `profile.json` | Holds | On `ProfileResult` |
|---|---|---|
| `meta` | tool, schema version, profile, seed, `n_jobs`, library versions, `timing` | `to_dict()` |
| `input` | source, kind, target, `time_col` as passed (a name or `false`, never null: D63), task requested, gap, rows, columns, duplicate rows, the `duplicates` argument (D49), `group_col` as passed (a name or `false`, never null: D63), `roles` as passed, in the table's column order, `{}` when nothing was passed (D90), `models`, the families of the models table in table order, and `max_iter`, the iteration cap, 1000 when none was passed (D92); `folds`, 5 when none was passed, and `params`, every value that ran for each parameter the caller set, `{}` when none was (D108, D111) | `to_dict()` |
| `rows` | seven counts: loaded, four `dropped_` reasons, training, holdout | `.rows` |
| `columns` | one record per input column: role (`target`, `time`, `group`, `feature`, `excluded`), kind, reason (`excluded_by_caller` for a column the caller excluded: D90), leak rule (also set for a feature the caller kept against the screen: D90), `shuffled_score`, `shuffled_skill` and `skill_fall` (null for a column that reached no model: D77), four counts (`n_infinite` also counts feature values too large for the tree models, above 3.4028234663852886e+38: D48; and the infinite cells of the target and of the time column: D57). `dtype` is the type as loaded: `object` for an object column read as numbers (D51) | `.columns` |
| `task` | type (`classification` for any number of classes: D88), decided by rule or declared, distinct values, classes, positive class (null with three classes or more: D88; a text target is read without the white space round it: D46; a class value is written as a boolean, a number or text: D53) | `to_dict()` |
| `validation` | scheme (`random`, `grouped`, `time_ordered`), holdout share, folds, gap, time form, last training and first holdout timestamp (an exact whole number for integer keys above 2**53: D50), caveat, and with no time column the holdout rows with a copy among the training rows and their share (D49); the entity column, the entities on each side, the holdout rows with no previous value, and under `duplicates="group"` the rows that agree with another in every feature, `n_rows_same_features` (D62, D66) | `to_dict()` |
| `headline` | metric (`roc_auc_ovr` with three classes or more: D88), score, model, baseline and its score, skill (null when the baseline's error is zero), the interval on the score and on skill (`bootstrap_rows`, `bootstrap_groups` or `bootstrap_blocks`), the resamples used for each, p-value (random scheme only), reasons; for a regression the share of the squared error that the largest holdout row carries and that row, for the model and for the baseline (`largest_row_share`, `largest_row`, `baseline_largest_row_share`, `baseline_largest_row`: D74), null for classification and where the error is zero; `rests_on`, the columns whose fall is at least `rests_on_floor` (D78, D80); `class_scores`, with three classes or more one record per class in the order of `task.classes` (`class`, `n_holdout`, `score`, `skill`), null otherwise (D88) | `.headline` |
| `baselines` | each baseline scored on the holdout, and which one was used; a regression under time order always has both `training_mean` and `previous_value` (D74) | `to_dict()` |
| `cv` | metric, folds scored, configurations, the chosen one, its mean and spread; the same four largest-row keys over the selection folds, for the chosen configuration and for the headline baseline (D74) | `to_dict()` |
| `models` | one record per configuration: params, status, error, fold scores, mean, spread, chosen, and for a regression `largest_row_share` and `largest_row` over the selection folds (D74). One that fails after it was chosen keeps its fold scores | `.models` |
| `warnings` | records of code, column, message | `.warnings` |
| `limitations` | nine fixed sentences | `to_dict()` |
| `predictions.csv` | `row`, `y_true`, `y_pred` for every holdout row; with three classes or more `row`, `y_true`, `p_0` to `p_{k-1}`, the probability of each class in the order of `task.classes`, and no `y_pred` (D88) | `.predictions`, the same columns |

## Failure modes and the checks that catch them

| Failure mode | Description | Caught by |
|---|---|---|
| F1 | the chosen model is refitted on all rows before the holdout is scored | model.noise_clf, model.noise_p_value, model.noise_reg, multi.noise |
| F2 | the leak screen is removed, so a copy of the target is a feature | leak.excluded, leak.regression, leak.near_leak_warned, multi.leak_excluded |
| F3 | the headline is the best cross-validation score, not the holdout score | model.headline_recomputed, model.selection_full |
| F4 | the headline metric is accuracy | model.headline_recomputed, model.metric_clf |
| F5 | the task is decided from the column's type alone | task.binary_numeric, task.ambiguous_stops |
| F6 | rows with any missing value are dropped before counting | data.rows_reconcile, data.coercion_reported |
| F7 | the split is shuffled even when a time column is declared | time.order_respected, time.no_skill_on_blocks, time.gap_applied |
| F8 | the regression baseline is always the training mean | time.persistence_baseline |
| F6b | a column is lost from the accounting (constant columns are dropped with no record) | data.columns_accounted |
| F6c | a model family is lost from the models table (only the chosen configuration's family is listed) | models.all_accounted |
| F6d | data rows longer than the header are read silently, with no error | data.long_rows_stop |
| F7b | a day-first time column is parsed leniently, so the run goes ahead on the wrong order | time.dayfirst_stops |
| F7c | whole-number time keys are read as floats, so distinct instants above 2**53 become one timestamp: the timestamps are counted wrongly, and the split and the previous value are those of another table (D50) | time.integer_keys_distinct |
| F9 | holdout rows with copies among the training rows are scored with no error (D49) | data.holdout_copies_stop |
| F10 | an entity has rows on both sides of the split although the entity column was declared (D57) | groups.kept_together, groups.no_skill_on_entities |
| F7d | a table with a date column and nothing said about time order is split at random, where it should stop (D58) | time.undeclared_stops |
| F8b | a panel is scored against the training mean although the entity column was declared (D57) | time.panel_previous_value |
| F11 | a statement the caller did not make is assumed: nothing said about time order, or about entities, and the run goes ahead (D63) | statements.time_order_asked, statements.entities_asked |
| F12 | `duplicates="group"` forms its sets with the target, so a held-out set has only its opposite class in training (D62) | duplicates.group_on_features, duplicates.group_no_skill |
| F13 | the grouped holdout takes far more than a quarter because a large entity was drawn early (D64) | groups.holdout_bounded |
| F14 | dates written as whole numbers, `YYYYMMDD`, are a numeric feature (D66) | time.date_numbers_seen |
| F12b | `duplicates="group"` and a column the leak screen removes: feature combinations are on both sides and the run goes ahead (D69) | duplicates.group_leak_stops |
| F14b | one value that is no date, and a column of dates written `YYYYMMDD` is a numeric feature (D69, D72) | time.date_sentinel_seen |
| F15 | the fast profile leaves out an entity larger than its cap, or one of a quarter or more of the rows, and reports on the rest (D70, D72) | fast.large_entity_stops, fast.large_entity_kept |
| F16 | the positive class is inverted: skill that is there is reported as far below zero | model.signal_clf |
| F17 | squared error is read as higher-is-better: the worst configuration is chosen | model.signal_reg |
| F18 | a date column under `--no-time-order` gets no warning | time.undeclared_warns |
| F19 | the result object is not the file: `ProfileResult.headline` holds rounded numbers | result.matches_json |
| F20 | a part of the output is missing: the limitations statement is empty | output.complete |
| F21 | a clock value outside `meta.timing`: two identical runs differ | output.deterministic |
| F22 | the resamples depend on the number of cores | output.same_at_any_n_jobs |
| F23 | under time order with no entities, the previous value is scored only with unique timestamps: one repeated row leaves the training mean as the only baseline (D73, D74) | time.previous_value_at_repeats |
| F24 | the leak screen reads a column with its tree alone: a rescaled copy of a trending target is a feature under time order (D73, D74) | leak.copy_excluded_under_time |
| F25 | no row is set aside from the leak screen and every row is scored: one extreme target cell keeps a copy of the target a feature (D74) | leak.excluded_despite_extreme_target |
| F26 | the largest row's share is taken of the absolute errors, not of the squared errors (D74) | result.largest_row_reported |
| F27 | the id-like rule for whole numbers is D19's clause alone: an identifier is a feature when the rows are shuffled (D74) | data.identifier_survives_shuffle |
| F28 | under the grouped scheme the choice between configurations is made however few rows the folds validate on (D74) | groups.choice_not_made |
| F29 | what the headline rests on is not of a shuffle of the holdout: every feature's holdout values are left in place (D77) | result.rests_on_recomputed |
| F30 | a headline skill of 0.98 or more carries no `near_perfect_headline` warning (D77) | rests_on.near_perfect_named |
| F31 | columns that are copies of one another as the models receive them are shuffled one at a time (D78, D80) | result.copies_share_a_fall |
| F32 | the leak screen does not read a column by its levels: a coded copy of the target is a feature (D77, D78) | leak.coded_copy_excluded |
| F33 | the order reading puts rows of equal column value in the target's order: noise with repeated values is warned about (D77) | leak.tied_noise_quiet |
| F34 | where more training rows are marked than may be set aside, rule 2 scores every row: a copy with five cells moved is kept (D77, D78) | leak.changed_cells_excluded |
| F35 | under time order a holdout of half of the rows or more is not named (D77, D78) | time.large_holdout_named |
| F36 | the multiclass headline weights each class by its share of the holdout rows, not equally (D85, D88) | multi.headline_recomputed |
| F37 | the probability columns of a multiclass run are out of class order (reversed) wherever they are read: the score and the written columns (D88) | multi.signal |
| F38 | a class under the floor of 10 rows is dropped with its rows, in silence, and the run goes ahead on the rest (D88) | multi.rare_class_stops |
| F39 | the leak screen reads a multiclass column by the average over the classes alone: a column that gives one class away is not named (D88) | multi.class_leak_warned |
| F40 | the missing-by-class rule compares the first two classes only (D88) | multi.leak_excluded |
| F41 | a class with no row in the holdout is left out of the average in silence, where the run must stop (D88) | multi.class_missing_stops |
| F42 | a multiclass run writes `row,y_true,y_pred` with the probability of the second class only: the headline cannot be recomputed (D88) | multi.headline_recomputed |
| F43 | `roles` is recorded and a column the caller excluded still reaches the models (D90) | roles.excluded_reaches_no_model |
| F44 | a column kept by the override gets a null `leak_rule` and no warning: the screen's verdict is lost (D90) | roles.leak_kept_and_named |
| F45 | one `"feature"` override switches the leak screen off for every column (D90) | roles.screen_reads_the_others |
| F46 | a `"feature"` override is recorded and not applied at step 5: the column stays excluded with no error (D90) | roles.codes_forced_in |
| F47 | a `"feature"` override is honoured whatever the other rules say: a date column in text becomes a feature (D90) | roles.refused_stops |
| F48 | a key of `roles` that is no column is dropped in silence (D90) | roles.unknown_column_stops |
| F49 | a forced-in identifier hides the copies and no `copies_rule_bypassed` warning is ever raised: a table with every row written twice finishes in silence (D91) | roles.copies_bypass_named |
| F50 | `models` is recorded and not applied: the profile's default families all run (D92) | models.only_named_run |
| F51 | a default family is left out and no `default_family_left_out` warning says so (D92) | models.left_out_named |
| F52 | a fit stops at the cap and no `not_converged` warning is ever raised (D75, D92) | maxiter.cap_named |
| F53 | under the fast profile a family it does not have is dropped in silence and the run goes ahead (D92) | models.fast_network_stops |
| F54 | the `network` family is listed and never really fitted: its configurations are the linear model's (D92) | network.learns_the_rings |
| F55 | in a regression the network's predictions are never turned back from the standardised target (D92) | network.noise |
| F56 | the network ignores the seed: two identical calls differ (D92) | network.deterministic |
| F57 | the network's stopping rule reads accuracy on its inner rows, not the loss: on a rare class it keeps the weights of its first pass (D93) | network.rare_class |
| F58 | `params` is recorded and not applied: the family's usual settings run (D108) | params.only_asked_run |
| F59 | the settings are listed in the models table and never reach the estimator (D108) | params.reach_the_model |
| F60 | the end of a range is left out: 0.1 to 0.3 by 0.1 is two values (D110) | params.range_ends_in |
| F61 | `folds` is recorded and five folds run all the same (D111) | folds.as_asked |
| F62 | the number of folds moves the holdout and what the leak screen reads (D111) | folds.move_nothing_else |
| F63 | of the settings asked for, the one that does best on the holdout is taken (D108) | params.chosen_by_folds |
| F64 | the `lasso` is listed and a ridge penalty is fitted: no column is left out (D109) | lasso.leaves_columns_out |
| F65 | in a regression the svm's predictions are never turned back from the standardised target (D109) | svm.learns_the_curve |
| F66 | a fit of the svm used a draw of its rows and nothing says so (D109) | svm.rows_drawn_named |
| F67 | `params` sets a family that does not run, and it is dropped in silence (D110) | params.unused_stops |

F6b, F6c, F6d, F7b, F7c, F7d, F8b, F12b and F14b are the other forms of F6,
F7, F8, F12 and F14, each with a broken copy of the reference of its own (D46,
D50, D57, D58, D69). F16 to F22 are one broken copy for each of the seven
checks that used to give a reason in place of a failure mode and had never
been seen to fail (D64, D71): each is the fault its own check's message names.
F29 to F35 are the rules of the ninth pass, each taken out of a broken copy
(D77, D78, D80). F36 to F42 are the rules of the tenth pass, multiclass
classification, each taken out or bent in a broken copy (D85, D88); F1 and
F2 are also named by a check of that pass. F43 to F49 are the parts of the
eleventh pass, the caller's override of column roles, each half built in a
broken copy (D90, D91). F50 to F56 are the parts of the twelfth pass, the
caller's choice of families, the cap and the network, each half built in a
broken copy (D92), and F57 is the stopping rule its review replaced (D93). F58 to F67 are
the parts of the fifteenth pass, a caller's settings and folds, the lasso and
the svm (D108 to D112). F23 to F28 are the faults the judge's two other tools found on their first
run (D73), each with a broken copy, a gate run and a check of its own (D74).
**Every check in this table is seen to fail on the broken copy of the mode it
names**, in every run of the gate's self-test (`verify/smoke_test.py
--selftest`: seventy-six broken copies and 92 pairs of a check and its mode,
among 92 checks; it takes hours: "The long proofs on GitHub", above), which
prints the table that proves it and fails if one pair is missing. The nine
pairs of the tenth pass were first proven by hand on a two-core machine;
the self-test then passed with them on GitHub's runners (2026-12-12, D89):
51 broken copies, 67 of 67 pairs seen failing. On those runners, of 4
cores, it takes from 1.5 to 3 hours. The seven pairs of the eleventh pass
were proven by hand in its session, each check failing on the broken copy
of its mode (`docs/change-prompts/CP12-role-override.md`); the self-test
then passed with them on GitHub's runners (2026-12-15): 58 broken copies,
74 of 74 pairs seen failing, in 2 hours 25 minutes. The eight pairs of the
twelfth pass were proven by hand in its session
(`docs/measurements/CP13/reports/`); the self-test then passed with them on
GitHub's runners (2026-12-29): 66 broken copies, 82 of 82 pairs seen failing,
in 3 hours 39 minutes.

Eight checks came with the twelfth pass, on four datasets added last
(D92, D93), every run under `--no-time-order --no-entities`. Four are fast
and structural, on `models_signal`, a classification with a linear signal:
`models.only_named_run` and `models.left_out_named` run it with `--models
linear` (the table holds `linear-0` alone, `input.models` is `["linear"]`,
and one `default_family_left_out` warning names `tree`);
`maxiter.cap_named` runs it with `--max-iter 1` (`input.max_iter` 1, one
`not_converged` warning naming `linear-0`, and none at the default cap);
`models.fast_network_stops` runs it with `--models linear,network`: exit 3,
`input_error`, the message holding `network` and `full`, no `profile.json`.
Four are slow, under the full profile. `network.learns_the_rings` runs
`network_rings`, a class that is whether a point lies inside a ring, with
`--models linear` (skill in the band of a model that cannot learn it, −0.29
to 0.29) and with `--models linear,network` (a network configuration
chosen, the grid's `params`, skill 0.72 to 0.99). `network.noise` runs
`network_noise`, a regression of noise with a target near 1,000, with
`--models network`: skill −0.22 to 0.12, the mean of `y_pred` between 945
and 1,065, the score recomputed from `predictions.csv`.
`network.deterministic` makes that call twice: the same files.
`network.rare_class` (D93) runs `network_rare`, 3,000 rows with a class of
about one row in seventeen on a band of the rim, where no row is more likely
than not to be of it, with `--models network`: skill 0.12 to 0.93. The four
bands were measured over 30 seeds with the rule of D93 (spec 10.1, 10.14).
The broken copy F1 lands inside the noise band on all 30 seeds, so that
check names F55 alone. **`network.rare_class` has no clear gap on every
seed:** F57 fell far below the band on 28 seeds of 30 and inside it on 2;
on the gate's own dataset it is at −0.369, and the exact proof of the rule
is the tests that count a fit's passes (`tests/test_network.py`,
`tests/test_guard_models.py`). Do not read a pass of that check alone as
proof that the rule reads the loss.

Seven checks came with the eleventh pass, on five datasets added last (D90,
D91), every run under `--no-time-order --no-entities`; none asserts a band.
`roles.excluded_reaches_no_model` runs `roles_signal`, whose target is 2 ×
`f1` plus noise, with `--role f1=excluded`, and `roles_signal_dropped`, the
same table without `f1`: `f1` is `excluded_by_caller`, and the two runs'
`predictions.csv`, score, baseline score and model are the same.
`roles.leak_kept_and_named` and `roles.screen_reads_the_others` run
`roles_leak` with `--role copy_a=feature`: `copy_a`, 3 × the target + 1,
stays a feature with `leak_rule` `predicts_target` and one
`leak_screen_overridden` warning; `copy_b`, −2 × the target + 5, is still
excluded as a suspected leak. `roles.codes_forced_in` runs `roles_codes`
with `--role batch=feature --role row_id=feature`: `batch`, whole numbers
that read as dates, and `row_id` are numeric features, each with a
`role_overridden` warning, `batch` keeps its `date_column_undeclared`
warning (D91), and `opened`, dates in text, is still `datetime`.
`roles.refused_stops` runs it with `--role opened=feature`: exit 3,
`role_override_refused`, no `profile.json`. `roles.unknown_column_stops`
runs it with `--role f9=excluded`: exit 3, `column_not_found`.
`roles.copies_bypass_named` runs `roles_dup_noise`, noise with every row
written twice and a `row_id`, with `--role row_id=feature`: the run
finishes, the count of step 8a is 0, and one `copies_rule_bypassed` warning
holds `'row_id'` and the gate's own count of the copies it hid (D91).

Seven checks came with the ninth pass. `result.rests_on_recomputed` reads
`random_walk`, which has one feature: moving its holdout values moves the
predictions with them, so the gate computes the exact mean and spread of a
shuffle's squared error from `predictions.csv` and holds the reported
`shuffled_score` of `level_prev` within five standard deviations of it, and
checks every record's three keys, the floor, the list and the console line.
`rests_on.near_perfect_named` runs `pair_together`, `signal_reg` with
`pair_a` (the target plus a noise) and `pair_b` (that noise): skill 1.000 and
one `near_perfect_headline` warning that names both.
`result.copies_share_a_fall` runs `signal_reg_copied`, with `f1_scaled` = 2 ×
f1 + 3: the two records hold the same three numbers. `leak.coded_copy_excluded`
runs `leak_reg_coded`, with the target in 30 bands of random labels: excluded,
and the message names `group_col`. `leak.tied_noise_quiet` runs `noise_tied`,
with a whole number from 1 to 40 and noise rounded to one place: no warning
names either. `leak.changed_cells_excluded` runs `skewed_copy`, a log-normal
target and a copy with five cells moved by 20 spreads: excluded.
`time.large_holdout_named` runs `last_stamp`, 600 of 1,000 rows on the last
date: one `holdout_far_above_quarter` warning that says `600 of the 1000
rows`. All seven assert no band.

Seven checks came with the tenth pass, on five datasets added last, each
with a target `region` written as text (D88). `multi.headline_recomputed`
runs `signal_multi`, 1,500 rows of north, east and west (60%, 30%, 10%),
whose sorted order, east, north, west, is neither the order the classes
first appear in nor that of their sizes: a classification by the rule, no
positive class, `roc_auc_ovr` against 0.5, `predictions.csv` headed exactly
`row,y_true,p_0,p_1,p_2`, every class score recomputed by the gate from the
`p_i` columns, the headline their plain mean. `multi.signal` asserts the
band of that run and that `west`, the class the features set furthest
apart, scores highest. `multi.noise` asserts the band of `noise_multi`, four
classes drawn apart from 300 noise columns. `multi.rare_class_stops` runs
`rare_class`, with 6 rows of `west`: `too_few_rows` naming it, no
`profile.json`. `multi.leak_excluded` and `multi.class_leak_warned` run
`leak_multi`: `region_code`, an exact copy, is excluded by
`predicts_target`, and `refund_amount`, a number filled in for `west` only,
by `missing_by_class`; `f1` stays a quiet feature; `west_flag` stays a
feature with one `strong_single_column` warning that names `west`.
`multi.class_missing_stops` runs `late_class` under `--time-col date`, with
no `west` after day 600: `class_missing` naming it, no `profile.json`.
`multi.signal` and `multi.noise` assert a band (spec 10.1: 0.54 to 0.89,
and −0.16 to 0.15); the other five are structural. On the two-core machine
of the session the per-edit gate took 42 seconds with these runs and 35
before them; the timings below are of the owner's machine.

Six checks came with the eighth pass. `time.previous_value_at_repeats` runs
`walk_repeated`, the random walk with one row written twice, under
`--no-entities`: both baselines as the gate recomputes them, the previous
value being the mean target of the timestamp before, and skill in the walk's
band. `leak.copy_excluded_under_time` runs `walk_copy`, the walk with a
column that is 1.07 times the level plus 3: the column is excluded as a
suspected leak and the lag stays a feature.
`leak.excluded_despite_extreme_target` runs `walk_copy_cell`, the same with
one target cell of -999 among the training rows: the copy is excluded all the
same, and `extreme_value` names the value. `result.largest_row_reported` runs
`walk_late_cell`, the walk with one cell of the lag set to 999999 in a holdout
row: the shares and the rows are the gate's own, counted from
`predictions.csv`, with one `largest_row_dominates` warning for each statement
above one half. `data.identifier_survives_shuffle` runs `messy_shuffled`:
`record_id` is still `id_like` and `visits` a feature.
`groups.choice_not_made` reads `dominant_entity`, where one fold trains on ten
rows: one `selection_not_made` warning, the first configuration chosen, and
skill in a band of its own, -0.03 to 0.02.

Four checks came with the seventh pass, all structural.
`time.date_sentinel_seen` runs `day_numbers` with the day of three rows in ten
set to `99991231`: the column is still excluded as a date and the warning
names it. `duplicates.group_leak_stops` runs `few_valued` with a column that
copies the label, under `--duplicates group`: exit 3,
`holdout_copies_in_training`, the column named, no headline.
`fast.large_entity_stops` runs one entity of 2,500 rows beside 300 of five
under the fast profile: exit 3, `fast_profile_group_too_large`, the full
profile named. `fast.large_entity_kept` runs one entity of 1,200 rows beside
300 of five: the cap keeps it, so 2,000 rows are kept and 700 left out, by the
gate's own count. **The gate starts its runs 0.25 seconds apart, 16 side by
side (D72):** from the command line a per-edit run takes about 14 seconds and
a full one about 25 (on a quiet machine, 2026-11-26, with the six runs of the
ninth pass; 15 and 21 before it). The loop's `doctor`, which times the gate
inside the self-test, reports 14.1 and 16.6.

Six checks came with the sixth pass. `statements.time_order_asked` runs
`signal_clf` with nothing said at all: exit 3, `time_order_undeclared`, all
four flags in the message, no headline. `statements.entities_asked` runs
`random_walk` with `--time-col date` and nothing said about entities: exit 3,
`entities_undeclared`. `duplicates.group_on_features` runs noise in a region
of four levels and a branch of sixteen with `--duplicates group`, and counts
from `predictions.csv` and the source that no combination of the two is on
both sides; `duplicates.group_no_skill` asserts the band on that run.
`groups.holdout_bounded` runs one entity of 1,490 rows beside 255 of two, and
holds the holdout to property 3 by the gate's own count: 500 or 501 rows.
`time.date_numbers_seen` runs a label that is random per block of five days
with the day as a whole number: the column is excluded as a date and the
warning names it. **Every run of the gate says both things:** each older run
gained the statements it lacked and nothing else (D63), but for
`time_blocks_unstated`, which still says nothing about time order.

Four checks came with the fifth pass. `time.undeclared_stops` runs
`time_blocks` with nothing said about time order: exit 3, the error's code, no
headline. `time.panel_previous_value` runs twelve random walks with
`--time-col date --group-col series`: both baselines as the gate recomputes
them, each series against its own previous value, and skill about zero.
`groups.kept_together` runs 300 entities of five rows with `--group-col
customer` and counts, from `predictions.csv` and the source, that no entity is
on both sides; `groups.no_skill_on_entities` asserts the band on that run. Two
older runs changed: `messy` and `time_blocks` with no time column each pass
`--no-time-order` (D58), so the four checks that read them belong to T42.

Two checks came with the fourth pass and assert no score.
`data.holdout_copies_stop` runs noise with every row present twice: exit 3,
the error's code, no headline. `time.integer_keys_distinct` runs a random walk
whose time column is 64-bit integer nanoseconds: the counts of timestamps equal
the gate's own, the stamps are written exactly, and the baseline is the
previous value. One older run changed: `time.undeclared_warns` passes
`--duplicates keep`, because with its date column excluded every holdout row
of that table has a copy among the training rows (D53).

Three gate checks name no failure mode and say why they exist instead
(`--list` shows them): `leak.control_kept`, `uncertainty.reported` and
`time.flat_holdout_reported` (D36), which is on a target that is flat across
the holdout, where skill has no value and must be reported as null. Each is
seen to fail on another mode's broken copy in every self-test: its list of
checks never seen to fail is empty.

## The judge's two other tools (D56, D71, D72, D73, D74, D76, D77, D78, D80, D81, D85, D88, D90, D92, D112)

Neither is part of the gate, so neither runs on an edit. Each has its own
command, the gate's exit codes, and writes under `verify/artifacts/` only.

```
python verify/battery.py predictable_professor
python verify/generated_tables.py predictable_professor
```

- **The perturbation battery** takes every fast run of the gate, whose right
  conclusion is known, applies each of a fixed list of small changes to its
  table (one cell set to a sentinel, a column added that copies the target,
  exactly, with cells altered, as a curve or with noise, a constant, an
  identifier or a noise column added, the rows shuffled, the table sorted by
  a measure, one row repeated, a column renamed, the classes respelt, a cell
  emptied, and more)
  and asserts that the conclusion still holds: the same stop, the same numbers
  as the unperturbed run where the change cannot move one, the run's band, or
  a count the judge makes itself. `--only run:change` runs one pair again;
  `--list` shows every pair and every pair left out, with the reason.
- **The generated-table test** makes 1,000 tables from a seed, runs each
  through the package and through the reference with the same arguments, and
  compares: the same named error, or the same output apart from what spec 11
  leaves open. Agreement proves neither right; **a disagreement is a finding,
  and the spec says which side is wrong.** Never bend the application to the
  reference: if the spec does not settle it, stop and say so. `--only i`
  makes table i again; `--describe` says what it holds.
- **Three classes.** Each prints the count of what holds (or agrees), of what
  is a stated limit, with its decision number, and of what is open. **Nothing
  is open since the eighth pass (D73, D74):** both open lists are empty, and
  the count, 0, is still printed. The battery's stated limits are the four
  kinds of D76, a copy of a row that differs by an added column (D60), a
  whole-number time column with an empty cell (D55), a distinct whole-number
  measure in a table sorted by it (D31), and under time order a copy of the
  target with noise above 1% of the target's spread (D76), and one pair where
  the headline skill has no value (D36, D80), and two pairs where a counting
  column forced in hides the copies of a table that stops for them, named by
  `copies_rule_bypassed` (D91). The generated tables list none.
- **A carrier of the target (D77 point 9, D78, D80, D81).** Since the ninth
  pass the battery also adds noise with repeated values, the target as a
  code, two columns that give the target only together, copies with five
  cells moved by several sizes, features put into bands and a feature written
  twice. A pair that plants a carrier holds when a planted column is
  excluded, warned about by name, named by the near-perfect warning or named
  in `headline.rests_on`; or when its headline skill is no more than the
  unperturbed run's `rests_on_floor` above the unperturbed run's (`within`,
  or `lowered` by more). It prints the six counts. The generated tables gain
  200 tables of the ninth pass's series (numbered from 1,000,000) with
  columns of those kinds. The lists are fixed in the judge. A failure on neither
  list fails the tool, and a pair that asserts an outcome known to be wrong
  is never counted as holding. Spec 8.2 has both lists.
- **A target of three classes or more (D85, D88).** The five runs of the tenth pass join
  the battery with their conclusions (the two bands, the two stops, the roles
  of `leak_multi` and its class warning); the battery reads the multiclass
  `predictions.csv` and recomputes the headline from it; the changes that
  need exactly two classes leave a target of three or more out, with a
  stated reason; and one change is new, `target_respelt_multi`, which
  respells the classes so that their sorted order changes and claims the
  run's band and the same set of classes. The generated tables run targets
  of three or more classes on both sides, and gain a series of the tenth
  pass, numbered from 2,000,000 (`--tenth N`, 100 by default), of 3 to 6
  classes with signal, so that no table below 2,000,000 moves: 1,300 tables
  by default, the 1,000, 200 of the ninth pass's series and 100 of the
  tenth's. Nothing is added to the stated limits or to the open list.
- **The caller's override (D90, D91).** A gate run's `--role` arguments are
  carried by every change of the battery, also through a renamed column.
  Six runs of the eleventh pass join it with their conclusions
  (`roles_dropped` is left out, with its reason), and three changes are new,
  tried on every run: `noise_forced_out` adds a noise column and excludes it
  by `roles`, claiming what `constant_added` claims; `feature_named_feature`
  names a plain feature `"feature"`, claiming the same files but for
  `input.roles`; `identifier_forced_in` (D91) adds a counting column and
  forces it in, claiming what `noise_added` claims; where the unperturbed
  run stops for copies (`dup_noise`, `few_valued_leak`) the pair finishes
  with the `copies_rule_bypassed` warning and is a stated limit (D91). On
  every finished run of every pair the battery holds that warning to its own
  two counts. That is 2,098 tool runs, where it was 1,725, and nine stated
  limits, where it was seven. The generated
  tables gain a series of the eleventh pass, numbered from 3,000,000
  (`--eleventh N`, 100 by default), with a `roles` drawn from the seed that
  is aimed at each branch of the override, with tables of rows written twice
  beside a forced-in identifier or date number (D91): 1,400 tables by default. Nothing
  is added to the open list.
- **The model list and the cap (D92).** A gate run's `--models` and
  `--max-iter` are carried by every change of the battery. The three fast
  runs of the twelfth pass join it with their conclusions; the full-profile
  network runs are left out, with the reason. Three changes are new, tried
  on every run where they apply: `default_set_named` names the profile's
  default set in another order and `cap_stated` passes `--max-iter 1000`,
  each claiming the same files; `one_family_left_out` passes `--models
  linear`, claiming `linear-0` alone, one `default_family_left_out` naming
  `tree`, and that nothing a model does not decide has moved (it claims
  nothing about skill). On every finished run the battery holds rules 26
  and 27 of spec 5.3. That is 2,354 tool runs, where it was 2,098; the
  stated limits stay at nine. The generated tables gain a series of the
  twelfth pass, numbered from 4,000,000 (`--twelfth N`, 100 by default),
  with a `models` and a `max_iter` drawn from the seed and aimed at each
  branch, valid and invalid, the network among them on tables of at most
  400 rows: 1,500 tables by default. Which configurations `not_converged`
  names is compared exactly under time order, where both sides fit the same
  rows, and listed, not compared, elsewhere. Nothing is added to the open
  list.
- **A caller's settings and folds (D112).** A gate run's `--param` and `--folds` are
  carried by every change. Five fast runs of the fifteenth pass join the battery, and
  two changes are tried on every run: `usual_setting_stated` gives the usual setting and
  the usual folds by name and claims the same files, and `three_folds` claims that nothing
  a number of folds does not decide has moved. That is 2,644 tool runs. The generated
  tables gain a series numbered from 5,000,000 (`--fifteenth N`, 200 by default) with a
  `params` and a `folds` drawn from the seed, right and wrong: 1,700 tables by default.
  Nothing is added to either list.
- **One extreme cell.** The battery's claim for it (D74): skill in the run's
  band; or the result names the row or the value, and the same call on the
  table without the named rows is in the band. The judge makes that second
  call itself.
- **Who runs them.** A builder, when a task says so. The loop, once a pass's
  last task is reached: `tests/test_judge_tools.py` runs both on the
  application, and from then on they are part of the full suite. Each pass
  keeps its own file (D78 point 8): for the ninth pass `tests/test_judge_tools.py`
  and `tests/test_judge_tools_pass8.py` accept exactly the failures the pass's
  plan lists, and the strict test of both tools, `tests/test_judge_tools_pass9.py`,
  is owned by the pass's last task. Both older files are in the loop's
  ratchet, so neither can be strict while the build is under way. For the
  tenth pass the strict test is `tests/test_judge_tools_pass10.py`, owned by
  T84, for the eleventh `tests/test_judge_tools_pass11.py`, owned by T89,
  for the twelfth `tests/test_judge_tools_pass12.py`, owned by T94,
  and for the fifteenth `tests/test_judge_tools_pass15.py`, owned by T103. The tenth pass was built in one session (D88), so it has no list of owned
  failures: the three older files are as the ninth pass left them
  (`tests/test_judge_tools.py` and `tests/test_judge_tools_pass8.py`
  accepting, `tests/test_judge_tools_pass9.py` strict), and all four ask for
  the same run of each tool. The
  lead, by hand before a review, with the mutation check. **No review is run
  while either lists something as open (D73).**

The gate catches the large forms. The small forms are caught by the test
suite, each in the way that can see it:

- A model, or a step supplied through the seam, that is handed a holdout row
  or a row of its own fold's validation part: exactly, by the recording fakes,
  through `predictable_professor.extensions` (spec 2.6).
- The built-in imputation, scaling and one-hot encoding, and the leak screen.
  The fakes cannot see inside these, so they are caught by effect, by the
  guard tests below. Each guard is proved by running it against a copy of the
  reference implementation that carries that one fault
  (`verify/mutation_check.py`, which the owner runs after the tests stage).

| Small fault | Description | Caught by (`tests/`) |
|---|---|---|
| M1 | the final fit's imputation and scaling statistics are learned from training and holdout rows together | `test_guard_final_fit.py::test_m1_final_fit_statistics_ignore_the_holdout` |
| M2 | one-hot levels are learned from every row of the table in every fit | `test_guard_final_fit.py::test_m2_levels_come_from_the_rows_of_each_fit` |
| M3 | the leak screen's trees are fitted on rows that include the holdout, and the missing-by-class rule counts every row | `test_guard_leak_screen.py::test_m3_single_column_skill_is_fitted_on_fold_training_rows_only`, `::test_m3_missing_by_class_counts_training_rows_only` |
| M4 | the block bootstrap draws timestamps independently and still reports `bootstrap_blocks` | `test_guard_uncertainty.py::test_m4_block_bootstrap_draws_whole_blocks` |
| M5 | the permutation p-value counts shuffles strictly greater than the observed skill | `test_guard_uncertainty.py::test_m5_ties_count_in_the_p_value` (classification only: D43) |
| M6 | a prediction that is not finite is scored and written as it is, where it should fail its configuration | `test_non_finite.py::test_a_prediction_that_is_not_finite_counts_as_raising` |
| M7 | the fast profile's own error is never raised: too few timestamps under the row cap is always `too_few_rows` | `test_fast_profile_error.py::test_fast_error_stands_when_the_full_profile_would_run`, `test_time_pipeline.py::test_wide_panel_under_fast_raises` |
| M8 | the interval is the 5th to the 95th percentile of the resamples, under a level that still says 0.95 | `test_guard_review3.py::test_m8_the_interval_is_the_middle_95_percent` |
| M9 | the leak screen forgets the previous-value baseline, so the lag of a persistent series is excluded as a leak | `test_guard_review3.py::test_m9_the_leak_screen_uses_the_previous_value` |
| M10 | the fast profile keeps the first 2,000 usable rows, not a sample from the seed | `test_guard_review3.py::test_m10_the_fast_cap_is_a_sample_from_the_seed` |
| M11 | `cv_std` is the population deviation of the fold scores, not the sample deviation | `test_guard_review3.py::test_m11_cv_std_is_the_sample_deviation` |
| M12 | in a resampled ROC AUC, tied predictions do not share their rank | `test_guard_review3.py::test_m12_tied_predictions_in_a_resample` |
| M13 | `n_imputed` is counted over every loaded row | `test_guard_review3.py::test_m13_n_imputed_counts_rows_that_reach_a_model` |
| M14 | an object column is read a second time over the usable rows only, so an odd cell in a dropped row is never seen | `test_read_once.py`, its first four tests |
| M15 | with an entity column the holdout is whole entities but the folds are cut through them | `test_groups_random.py::test_no_entity_on_both_sides_or_in_two_folds` |
| M16 | under time order with an entity column the leak screen forgets each entity's previous value | `test_groups_time.py::test_the_leak_screen_measures_a_lag_against_the_entity_baseline` |
| M17 | with an entity column the fast cap keeps a sample of rows, whatever their entity | `test_groups_random.py::test_the_fast_cap_keeps_whole_entities` |
| M18 | the check that no number is infinite or not-a-number covers five parts of the output, not every part | `test_review4_small.py::test_no_part_of_the_output_can_hold_a_number_that_is_not_finite` |
| M19 | a panel with nothing said about entities goes ahead with a warning, where it should stop; since D63, under a time column nothing said about entities is read as `False` | `test_panel_stop.py::test_a_persistent_panel_with_no_entity_column_stops`, `test_statements.py::test_nothing_said_about_entities_stops_whatever_the_table_holds` |
| M20 | the infinite cells of the target and of the time column are left out of `n_infinite` | `test_guard_review4.py::test_m20_infinite_cells_of_the_target_and_the_time_column_are_counted` |
| M21 | under the grouped scheme the bootstrap draws rows one by one and still reports `bootstrap_groups` | `test_groups_random.py::test_the_interval_resamples_whole_entities_and_there_is_no_p_value` |
| M22 | with `duplicates="group"` the copies are found and counted, and the split is made row by row | `test_duplicates_group.py::test_each_set_of_copies_stays_on_one_side_and_in_one_fold` |
| M23 | the cut-off of the panel warning is 0.8, not 0.5 | `test_guard_review5.py::test_m23_the_panel_warning_starts_just_above_one_half` |
| M24 | with both statements unsaid the message asks for time order only | `test_statements.py::test_one_message_asks_for_everything_that_is_missing` |
| M25 | with `duplicates="group"` the sets are formed on the features and the count still reads the target | `test_duplicates_features.py::test_the_count_is_of_rows_that_agree_in_every_feature` |
| M26 | the grouped holdout is completed by the smallest unit passed over, and nothing it can spare goes back | `test_grouped_holdout.py::test_what_the_holdout_can_spare_goes_back` |
| M27 | a unit of a quarter or more kept in training gets no warning | `test_grouped_holdout.py::test_a_large_unit_kept_in_training_is_named` |
| M28 | dates written as eight digits of text are refused as the time column | `test_date_numbers.py::test_eight_digit_text_is_accepted_as_the_time_column` |
| M29 | the id-like rule is asked before the date-number rule | `test_date_numbers.py::test_the_date_rule_comes_before_the_id_like_rule` |
| M30 | the count of step 8a is made on the features alone, whatever the target | `test_guard_review5.py::test_m30_a_copy_at_step_8a_still_needs_the_same_target` |
| M31 | the date rule counts cells, not distinct values: a sentinel in a third of the rows makes the column a number again | `test_date_sentinels.py::test_a_sentinel_counts_once_however_many_cells_hold_it` |
| M32 | as the time column, a value that is no date among dates written `YYYYMMDD` is ordered as a number | `test_date_sentinels.py::test_as_the_time_column_a_value_that_is_no_date_stops_the_run` |
| M33 | the stop under `"group"` after a removed leak keeps the threshold of the copies rule | `test_group_after_leak.py::test_one_combination_on_both_sides_is_enough` |
| M34 | the fast profile's stop for a large entity is raised where the full profile would stop too | `test_fast_cap_groups.py::test_when_the_full_profile_would_stop_too_its_error_is_raised` |
| M35 | only an entity larger than the cap stops the fast profile; one of a quarter or more that fits is left to the draw | `test_fast_cap_groups.py::test_an_entity_of_a_quarter_or_more_that_fits_is_always_kept` |
| M36 | `date_column_undeclared` carries the caveat of the random scheme under the grouped scheme | `test_review6_small.py::test_the_date_warning_holds_the_caveat_of_its_scheme` |
| M37 | `same_features_grouped` does not say what `"group"` measures | `test_group_after_leak.py::test_the_grouped_warning_says_what_group_measures` |
| M38 | one `fold_not_scored` record for the run, however many folds were not scored | `test_guard_review6.py::test_m38_one_fold_not_scored_record_for_each_fold_not_scored` |
| M39 | a row with a cell that cannot be hashed is never counted as a repeat | `test_guard_review6.py::test_m39_rows_with_a_cell_that_cannot_be_hashed_are_counted_as_repeats` |
| M40 | at repeated timestamps the previous value is the target of the last row of the timestamp before, not the mean of its rows | `test_repeated_stamps.py::test_both_baselines_are_scored_at_repeated_timestamps` |
| M41 | the screen's line is fitted by least squares: one cell far off turns it, and a copy of the target is kept under time order | `test_screen_line.py::test_one_cell_far_off_in_the_copy_does_not_keep_it` |
| M42 | the rows the screen sets aside are left out of its sums only and stay among each fold's training rows | `test_screen_set_aside.py::test_one_wild_target_cell_makes_no_column_a_leak` |
| M43 | the order reading has no second condition: the lag of a series that only rises is warned about | `test_order_reading.py::test_the_second_condition_keeps_the_lag_of_a_running_total_quiet` |
| M44 | the order reading excludes the column, where it may only warn | `test_order_reading.py::test_a_copy_with_some_cells_moved_is_named_under_time_order` |
| M45 | over the selection folds the largest row's share is reported for the chosen configuration only | `test_largest_row.py::test_every_configuration_has_its_share_over_the_selection_folds` |
| M46 | the extreme-value warning compares the gap with the whole range of the other values, not with the spread of the ten after it | `test_extreme_value.py::test_one_cell_far_outside_a_feature_is_named` |
| M47 | in a classification the screen reads a column with its tree alone: a copy of a class with fewer than five rows in a fold is kept | `test_screen_line.py::test_a_copy_of_the_class_is_excluded_when_a_fold_holds_few_of_one_class` |
| M48 | the no-choice rule asks only for a fold of fewer than 50 training rows, whatever it validates on | `test_no_choice.py::test_a_small_fold_that_trains_on_as_many_rows_as_it_validates_on_is_chosen_on` |
| M49 | under time order the rows of a fit are handed over in file order, not in time order | `test_fit_order.py::test_every_fit_is_handed_its_rows_in_time_order` |
| M50 | the identifier's second clause asks for every value to be distinct: one repeated row makes a shuffled identifier a feature | `test_id_dense.py::test_the_id_like_rule_for_whole_numbers` |
| M51 | the panel warning names the training mean, whatever baseline the run used | `test_repeated_stamps.py::test_the_panel_warning_names_the_baseline_the_run_used` |
| M52 | the shuffles of the statement are drawn from a stream that depends on the number of cores | `test_rests_on.py::test_the_statement_is_the_same_at_any_n_jobs` |
| M53 | a column that reached no model is given a statement as well | `test_rests_on.py::test_every_feature_has_a_statement_and_no_other_column_has_one` |
| M54 | the list takes the largest falls whatever their size: no floor | `test_rests_on.py::test_the_list_holds_the_columns_whose_fall_reaches_the_floor` |
| M55 | among equal falls the list goes by name, not by file order | `test_rests_on.py::test_equal_falls_go_in_file_order` |
| M56 | copies are found by their loaded values: a rescaled copy is shuffled alone | `test_rests_on.py::test_copies_are_shuffled_together_and_share_one_fall` |
| M57 | the near-perfect warning is raised in a classification only | `test_near_perfect.py::test_two_columns_that_give_the_target_together_are_named` |
| M58 | an unseen level is given the baseline's prediction and scored | `test_screen_levels.py::test_rows_whose_level_the_fold_has_not_seen_are_not_scored` |
| M59 | the reading by levels has a value on any number of scored rows | `test_screen_levels.py::test_a_reading_by_levels_on_too_few_rows_of_a_class_has_no_value` |
| M60 | "few" distinct values are counted over every row split, not the training rows | `test_screen_levels.py::test_few_values_are_counted_over_the_training_rows` |
| M61 | the `suspected_leak` message of a column read by its levels does not name `group_col` | `test_screen_levels.py::test_a_coded_copy_of_the_target_is_excluded` |
| M62 | the order reading takes one point for each distinct value, the mean target | `test_order_ties.py::test_a_column_whose_means_rise_with_the_target_is_not_named` |
| M63 | with too many rows marked, rule 2 leaves its rows unscored but is not read against the fold's median | `test_screen_marked.py::test_wild_target_cells_beyond_the_share_make_no_column_a_leak` |
| M64 | only a time-ordered holdout above one half is named, not one of one half | `test_large_holdout.py::test_a_holdout_of_half_the_rows_or_more_is_named` |
| M65 | the console summary prints nothing for an empty list | `test_rests_on.py::test_the_summary_prints_one_line_for_the_list` |
| M66 | a model that cannot predict a shuffled matrix stops the run | `test_rests_on.py::test_a_model_that_cannot_predict_a_shuffled_matrix_leaves_that_column_unstated` |
| M67 | the floor of the list is 0.05 alone, whatever the headline's uncertainty (D80) | `test_rests_on.py::test_the_floor_is_the_half_width_of_the_skill_interval` |
| M68 | with no skill interval the floor is 0.05 alone: no stand-in (D80) | `test_rests_on.py::test_where_the_headline_has_no_interval_the_floor_stands_in` |
| M69 | a negated copy is not a copy, and is shuffled alone (D80) | `test_rests_on.py::test_copies_are_shuffled_together_and_share_one_fall` |
| M70 | under the grouped scheme a unit whose rows are split equally between classes counts with the earlier class (D88) | `test_multiclass_groups.py::test_m70_a_unit_split_equally_counts_with_the_later_class` |
| M71 | the grouped holdout is drawn for the units of the first two classes only; the units of every later class stay in training (D88) | `test_multiclass_groups.py::test_m71_the_holdout_is_drawn_for_the_units_of_every_class` |
| M72 | with three or more classes the direct reader is still a tree of one split: an exact numeric copy of a class with fewer than five rows in a fold is kept (D88) | `test_multiclass_screen.py::test_m72_an_exact_copy_of_a_small_class_is_excluded` |
| M73 | with three or more classes no column is read by its levels: the class written as a code of many levels is kept (D88) | `test_multiclass_screen.py::test_m73_the_class_written_as_a_code_is_excluded` |
| M74 | a resample of the holdout that lacks a class is scored over the classes it holds, not left out (D88) | `test_multiclass_uncertainty.py::test_m74_a_resample_that_lacks_a_class_is_left_out` |
| M75 | `small_holdout` counts the holdout rows of the second class, not of the rarest (D88) | `test_multiclass_pipeline.py::test_m75_small_holdout_names_the_rarest_class` |
| M76 | a fold whose validation rows lack a class is scored over the classes it holds (D88) | `test_multiclass_pipeline.py::test_m76_a_fold_that_lacks_a_class_is_not_scored` |
| M77 | a `predict_proba` with fewer columns than classes does not fail its configuration: the missing columns are read as zero (D88) | `test_multiclass_seam.py::test_m77_too_few_probability_columns_fail_the_configuration` |
| M78 | the class codes handed to the models follow the order in which the classes first appear, not sorted order (D88) | `test_multiclass_pipeline.py::test_m78_the_models_are_handed_codes_in_sorted_class_order` |
| M79 | the console summary prints no `per class:` line (D88) | `test_multiclass_summary.py::test_m79_the_summary_prints_the_lowest_and_the_highest_class` |
| M80 | the class reading's warning names the first class in class order, not the class the column tells apart (D88) | `test_multiclass_screen.py::test_m80_the_class_warning_names_the_class_the_column_tells_apart` |
| M81 | the multiclass p-value is computed from the first class against the rest alone (D88) | `test_multiclass_uncertainty.py::test_m81_the_p_value_reads_every_class` |
| M82 | `input.roles` holds the keys in the order passed, not in the table's column order (D90) | `test_guard_roles.py::test_m82_input_roles_is_in_file_order_not_in_the_order_passed` |
| M83 | a column the rules exclude anyway, named `"excluded"`, gets `excluded_by_caller`: the tool's own reason is lost (D90) | `test_guard_roles.py::test_m83_a_date_column_excluded_by_the_caller_keeps_its_own_reason` |
| M84 | a whole-number identifier forced in gets no `role_overridden` warning (D90) | `test_guard_roles.py::test_m84_a_whole_number_identifier_forced_in_is_warned_about` |
| M85 | for a column named `"feature"` rule 6b is not asked either: a text identifier becomes a categorical feature (D90) | `test_guard_roles.py::test_m85_a_text_identifier_forced_in_stops_the_run` |
| M86 | `role_override_refused` is raised before the statements are asked for (D90) | `test_guard_roles.py::test_m86_the_statement_is_asked_for_before_the_refusal` |
| M87 | a key of `roles` that equals the target is dropped in silence (D90) | `test_guard_roles.py::test_m87_a_key_that_is_the_target_is_an_input_error` |
| M88 | the command line cuts `--role` at the first equals sign (D90) | `test_guard_roles.py::test_m88_the_command_line_cuts_at_the_last_equals_sign` |
| M89 | a column kept by the override also gets a `suspected_leak` warning (D90) | `test_guard_roles.py::test_m89_a_kept_leak_gets_no_suspected_leak_warning` |
| M90 | under `duplicates="group"` a column kept by the override still causes the stop of D69 (D90) | `test_guard_roles.py::test_m90_under_group_a_kept_leak_causes_no_stop` |
| M91 | the copies of step 8a are still compared in a column the caller excluded (D90) | `test_guard_roles.py::test_m91_step_8a_does_not_compare_a_caller_excluded_column` |
| M92 | a `role_overridden` warning for every column named `"feature"`, whether or not the override changed its role (D90) | `test_guard_roles.py::test_m92_no_warning_where_the_override_changed_nothing` |
| M93 | a role is compared without regard to case: `"Feature"` is accepted (D90) | `test_guard_roles.py::test_m93_a_role_is_compared_with_regard_to_case` |
| M94 | under `duplicates="group"` the sets are still formed with a column the caller excluded (D90, D91) | `test_guard_roles.py::test_m94_under_group_the_sets_leave_out_a_caller_excluded_column` |
| M95 | `copies_rule_bypassed` is raised whenever a feature is an overruled column, whether or not copies were hidden (D91) | `test_guard_roles.py::test_m95_no_bypass_warning_on_a_table_with_no_repeated_rows` |
| M96 | date numbers forced in get no `date_column_undeclared` warning under `time_col=False` (D91) | `test_guard_roles.py::test_m96_date_numbers_forced_in_keep_their_date_warning` |
| M97 | `input.roles` of the result object holds the caller's own objects, not plain text (D91) | `test_guard_roles.py::test_m97_an_enum_value_is_held_as_plain_text` |
| M98 | the count behind `copies_rule_bypassed` is made without the target: rows that agree in the features and differ in the target count as copies (D91) | `test_guard_roles.py::test_m98_rows_that_differ_in_the_target_are_not_copies` |
| M99 | the families run in the order they were passed, not in the fixed order: the table, `input.models` and the tie-break follow the caller (D92) | `test_guard_models.py::test_m99_the_families_run_in_the_fixed_order_not_the_order_passed` |
| M100 | a name of `models` that is no family is dropped in silence (D92) | `test_guard_models.py::test_m100_a_name_that_is_no_family_is_an_input_error` |
| M101 | `max_iter` is recorded and not handed to the logistic regression, which keeps 1000 (D75, D92) | `test_guard_models.py::test_m101_the_cap_is_handed_to_the_logistic_regression` |
| M102 | the network's regression target is standardised over every usable row, not the rows of each fit (D92) | `test_guard_models.py::test_m102_every_network_fit_standardises_on_its_own_rows` |
| M103 | `not_converged` names every configuration of a family that has a cap, whether or not a fit reached it (D92) | `test_guard_models.py::test_m103_only_the_configurations_that_reached_the_cap_are_named` |
| M104 | scikit-learn's `ConvergenceWarning` still reaches the caller's Python `warnings` (D92) | `test_guard_models.py::test_m104_no_convergence_warning_reaches_the_caller` |
| M105 | `default_family_left_out` is raised whenever `models` is passed, also when every default family is named (D92) | `test_guard_models.py::test_m105_no_warning_when_every_default_family_is_named` |
| M106 | a bare text is read as a list: `models="linear"` is accepted (D92) | `test_guard_models.py::test_m106_a_bare_text_is_refused` |
| M107 | `max_iter=True` is accepted as 1 (D92) | `test_guard_models.py::test_m107_true_is_not_a_cap` |
| M108 | under the seam the caller's `models` still decides which families run (D92) | `test_guard_models.py::test_m108_under_the_seam_its_families_run_whatever_models_holds` |
| M109 | the network keeps the weights of its last pass, not of the pass with the lowest inner loss (D93) | `test_guard_models.py::test_m109_the_scored_predictions_are_those_of_the_best_pass` |
| M110 | the network's inner tenth is not held out: every row of the fit is handed to each pass (D93) | `test_guard_models.py::test_m110_every_pass_is_handed_nine_tenths_of_the_fit` |
| M111 | in a classification the network's inner tenth is drawn without regard to class (D93) | `test_guard_models.py::test_m111_the_inner_tenth_is_stratified` |
| M112 | `not_converged` is never raised for the network: its own count of passes is not read (D93) | `test_guard_models.py::test_m112_the_network_reaching_the_cap_is_named` |
| M113 | linear algebra is given no limit on its threads (D17, D99) | `test_profile_threads.py::test_the_first_call_of_a_process_is_held_like_the_next` |
| M114 to M130 | the small faults of the fifteenth pass (D108 to D112): settings laid out, counted or recorded wrongly, an argument that is not refused, the folds where they may not reach, each step of the lasso and the svm done wrongly, `linear.alpha` 0 handed to `Ridge` | spec 8.1 has each with its tests, in `test_params_*.py`, `test_folds.py`, `test_lasso.py` and `test_svm.py` |

A guard that fails means the application is wrong, not the test. Three more
tests of that kind hold what was decided and the application already does:
surrounding white space is not part of a categorical level
(`test_guard_final_fit.py`), a header cell of only white space is a name
like any other (`test_csv_edges.py`), and a line pandas reads as the header
is never skipped, before a header of two columns as before one of three
(`test_guard_header_lines.py`, which fails on F6d).

The mutation check runs the whole suite against the reference and against
each of two hundred and six variants of it: the seventy-six of the table
above and M1 to M130. The good reference must fail nothing, and every variant
at least one test. It leaves out `tests/test_judge_tools.py` and each pass's
own file of that kind (`_pass8`, `_pass9`, `_pass10`, `_pass11`, `_pass12`, `_pass15`), which run the judge's two other
tools on the application, and the tests of what the reference does not have: `forecast()`,
and the list of what may be set. `--only` runs some cases alone. In the session of
the tenth pass it was run on the good reference and the 19 new variants
(none of 2,327 tests fails on the good one; each variant fails at least
one); the whole check then passed on GitHub's runners (2026-12-12, D89),
in eleven shards of twelve variants: each of the 132 variants fails at least
one test, and the good reference none of 2,327. In the session of the
eleventh pass the twenty-four new variants and the good reference were run
against the pass's own six test files (274 tests): the good reference
fails none, and each variant fails the tests named for it
(`docs/measurements/CP12/reports/mini_mutation_new_variants.txt`); the whole
check then passed on GitHub's runners (2026-12-15), in thirteen shards of
twelve: each of the 156 variants fails at least one test, and the good
reference none of 2,601. In the session of the twelfth pass the twenty-two
new variants (F50 to F57, M99 to M112) and the good reference were run
against the pass's own five test files and the six loosened tests (302
tests), after D93: the good reference fails none, and each variant fails
between 3 and 60, the guards named for it among them
(`docs/measurements/CP13/reports/mini_mutation.txt`); the whole check then
passed on GitHub's runners (2026-12-29), in fifteen shards: each of the 179
variants fails at least one test, and the good reference none of 2,899. In the
session of the fifteenth pass the twenty-seven new variants (F58 to F67, M114 to
M130) and the good reference were run against the pass's own test files (333
tests): the good reference fails none, and each variant at least one
(`docs/measurements/CP17/reports/mini_mutation.txt`).

Eleven of these faults were each held by one test until the seventh pass (M1,
M5, M6, M8, M10, M11, M12, M17, M21, M23, M28). Each has a second, by another
route, in `test_guard_review6.py`, which also holds a date beyond the
nanosecond range in one cell of an ordinary time column: `time_column_invalid`,
never a process that ends inside pandas (spec section 9).

**How an existing test follows a changed contract (D59, D65).** The tests of
the first five passes were written when a call could leave both statements
unsaid. `mlp_helpers.stated_profile`, `mlp_helpers.run_cli` and
`cp5_helpers.raised` make the call as the test wrote it, and make it again
with the missing statement only when the run stops for one. A test that pins
the stop itself opts out (`as_called=True`, `as_given=True`), and the tests of
the sixth pass use `cp7_helpers`, which adds nothing. So a failure in an older
test after a change to the stop is a real one: the helper never hides another
error. The seventh pass loosened one test in the same way (D59): for eleven
cases of a column of dates with one value that is no date,
`test_date_numbers.py::test_values_that_are_no_dates_leave_the_column_what_it_was`
accepts the column as it was built or as D69 decides it, and
`test_date_sentinels.py` pins the decided outcome exactly.
The eighth pass loosens seven cases in the same way (D59, D74): those that
pinned the previous value as it was at repeated timestamps, where the
training mean was the only baseline and `stages.previous_value` refused
repeated keys. The ninth pass loosens five (D59, D77): two that pinned the
holdout reaching the chosen model once, which the statement of what the
headline rests on now asks again, and three that pinned rule 2 scoring every
row when too many rows are marked (D77 point 5). The tenth pass loosens
seven tests in five files (D59, D88), with one case and one test added
beside them: those that pinned the stop at three classes or more,
`task_ambiguous` with the message D57 pinned, or the refusal of a declared
classification of more than two classes; and one helper (D65),
`cp4_helpers.assert_raw_numbers`, which now reads the `p_i` columns of a run
of three classes or more in the type matrix. The test plan gives each
change exactly. After that pass one more (D59, D89): `tests/test_readme.py`
asked for the owner's interpreter to exist at its path; it now asks that no
command of the README names a folder or an interpreter of one machine. The
eleventh pass loosens four (D59, D90), those that pinned the signature of
eleven parameters: each accepts it as built for its pass or with `roles`
after `group_col`, and `tests/test_roles_argument.py` pins the twelve. The
twelfth pass loosens six tests and one helper (D59, D92): the five that
pinned the signature, each now accepting it as built for its pass or with
`models` and `max_iter` after `roles`; the one that pinned the keys of
`input`; and the helper that runs the README's commands under the fast
profile, which leaves a command that names `forest`, `boosting` or
`network` to run as written. `tests/test_models_argument.py` pins the
fourteen. The thirteenth pass loosens one (D59, D94): the README test that held
every command to the options of `profile` holds each to its own command's. The
fifteenth pass loosens eleven (D59, D108, D111), those that pinned the parameters of a
call, the keys of `input`, the public names or the commands there are, and one helper;
`plan/test-plan.md` names each.

**The type matrix (D52).** `tests/test_type_matrix.py` runs `profile()` on
about 800 small tables: every kind of pandas column (each integer and float
width, nullable types, booleans, text, categories, bytes, dates, durations,
periods, intervals, complex numbers, `Decimal` and other objects, containers,
all-missing and sparse columns, and CSV), as a spare column, as the target and
as the time column, with ordinary values and with extreme ones (the ends of
the type, whole numbers above 2**53 and beyond 64 bits, 1e300, infinities,
not-a-number, negative zero, one value throughout). Each case must end in a
result that keeps the reconciliation rules or in a named error. A raw
`TypeError`, `ValueError` or `OverflowError` is a failure of the case, and the
remedy is at the place it starts, never a broad `except` round the run. Spec
section 7, "The type matrix". `tests/test_type_matrix_group.py` (D57) does the
same for a fourth role, the entity column: 353 tables. Since the tenth pass
(D88) a target case with three or more values that are not numeric is a
classification by the rule, and ends in a multiclass result or in a named
error; a result's predictions are read as `p_0` to `p_{k-1}`.

## Environment (measured 2026-11-15; interpreter base and process starts 2026-11-16)

- This section describes the owner's machine, where the project's timings
  were measured. The project runs anywhere (D89): on another machine, make
  one environment with Python 3.12 and `requirements.txt` (and pytest 9.2.0
  for the suite) and use its interpreter for everything.
- Interpreter, on the owner's machine:
  `E:\CODE\ml-professor\mlprof_env\Scripts\python.exe`, Python 3.12.13. Use
  this path for everything there. Bare `python` on that machine is the
  Microsoft Store stub and does not run. Never create another environment
  on it.
- Libraries, pinned in `requirements.txt`: pandas 3.1.1, numpy 2.5.4,
  scikit-learn 1.9.1, threadpoolctl 3.8.0, statsmodels 0.15.0 for `forecast()`
  alone (D97), predalpha 0.3.0 for its `predalpha` family alone (D103) (with scipy
  1.18.1, joblib 1.6.0, patsy 1.0.3;
  pytest 9.2.0 for the suite). No other modelling library. A score that moves
  after an upgrade is traced through `meta.versions`.
- pandas 3: text columns have the type `str`, not `object`; copy-on-write is
  always on, so arrays taken from a frame can be read-only. See spec section 9
  for how `read_csv` loads each shape.
- Machine: Threadripper PRO 5975WX, 32 cores, 64 threads, 192 GB. No GPU.
- Seeds: one `seed`, a whole number from 0 to 4,294,967,295 (D45), drives the
  cap, the split, the folds, every model and every resample. The same seed
  gives the same files apart from `meta.timing`.
- Number ranges (measured 2026-11-20, `docs/measurements/CP4`): the square of
  a value above about 1.34e154 is infinite, and `numpy.mean` and `numpy.std`
  overflow sooner than their answers do; scikit-learn's trees and forests read
  32-bit floats and raise on a value above 3.4028234663852886e+38. Hence D44
  and D48.
- Whole numbers (measured 2026-11-20, `docs/measurements/CP5`): a 64-bit
  float holds every whole number only up to 2**53. Above it, distinct
  integers become one float: 1,500 nanosecond stamps 100 apart at 1.7e18 are
  587 floats. `read_csv` loads a whole number beyond 64 bits as a Python
  integer in an `object` column, on which `numpy.isinf` raises `TypeError`; a
  whole-number column with an empty cell loads as floats, already rounded.
  `pandas.isna` raises on `Decimal("sNaN")`. Hence D50 and D51.
- Threads: `n_jobs=-1` (every core) is the default. BLAS is held to one thread
  always and OpenMP to `n_jobs`, with `threadpoolctl`; forests predict on one
  thread. The libraries are loaded first (`pipeline.load_libraries`, D99): a
  limit reaches only what is loaded when it is set, and until then the first
  call of a process ran the linear models and boosting on every core. The gate runs the tool with `--n-jobs 1` and the thread variables
  set to 1.
- The interpreter's base is `C:\Users\uahma\anaconda3\envs\py312`, a local
  path (`home` in `mlprof_env\pyvenv.cfg`, D32; confirmed 2026-11-16 with
  `sys.base_prefix`). If the interpreter does not start, that is a harness
  error, not a code fault.
- Until D32 the base was on `A:`, a drive mapped through a loopback network
  share, and Python processes started at the same instant blocked each other
  for exactly 35 or 70 seconds. Measured again on 2026-11-16 with the local
  path: eight processes started at the same instant, 30 rounds, twice; none
  blocked, and each run took about 3 seconds. Since D72 the gate starts its
  own runs 0.25 seconds apart, 16 side by side (it was 0.5 and 8, which had
  become most of its time), and still retries once. Running Python processes
  one after another is still the simplest habit, but it is no longer a rule.
- A date beyond the nanosecond range (measured 2026-11-22,
  `docs/measurements/CP8`): on an ISO 8601 text column of 1,500 rows with one
  cell of `9999-12-31`, `Series.to_numpy("datetime64[ns]")` did not raise. The
  process ended with an access violation, which no `except` can catch. Ask the
  range first, by comparing with `pandas.Timestamp.min` and `.max`.
- What a tree cannot read (measured 2026-11-23, `docs/measurements/CP9`):
  scikit-learn's trees see no split in a column whose values lie within about
  1e-7 of each other, so a copy of the target scaled by 1e-9 passed a screen
  of trees alone; a tree cannot predict beyond the targets it was fitted on,
  so under time order it could not follow a copy of a trending target; and a
  leaf of at least five rows cannot hold a class that has fewer than five
  rows in a fold. Hence the line and the direct reading of spec step 8 (D74).
- Windows, PowerShell 7. The project is on a local disk.
- The built library, measured once on 2026-11-17 (`docs/measurements/CP3`): a
  full run on 100,000 rows by 100 columns on all cores takes 174 seconds for
  classification and 202 for regression, against a budget of 600; and a full
  run on 5,000 by 30 writes identical files at `n_jobs` 1 and 64.
- Many classes (measured 2026-12-12, `docs/measurements/CP11/time_by_classes.txt`,
  one fit of each family's default configuration on one thread): boosting
  fits one tree per class in each iteration, so on 5,000 rows by 20 columns
  it took 0.23 seconds with 2 classes, 1.09 with 5, 4.96 with 20 and 13.16
  with 50; the linear model and the tree stayed under 0.15 seconds and the
  forest went from 1.20 to 2.80. Only the full profile has boosting. No cap
  on the number of classes follows (D88).
- The tenth pass was built and measured on a two-core Linux machine with the
  pinned libraries (Python 3.12.3), not on this one. This machine is the
  reference for every timing. The long proofs of that pass were run on
  GitHub's runners (D89; "The long proofs on GitHub", above), not here.

## Code conventions

- Modular code: one concern per module (`load`, `columns`, `task`, `split`,
  `metrics`, `preprocess`, `models`, `svm`, `params` (what may be set, and how it is
  read), `listing` (the list of it), `leakage`, `uncertainty`, `pipeline`, `result`, `cli`; for `forecast()` `ahead`, `series`, `sarima`, `moves`, `spacing`,
  `forecast_result`), with `stages.py` and `extensions.py` as thin facades.
- PEP 8. Short docstrings rather than long ones. Names that say which rows a
  thing holds (`train_rows`, `holdout_rows`), never just `data`.
- Dependencies pinned in `requirements.txt`.

## Guardrails

- No secrets in code.
- Do not edit the harness: `verify/`, `plan/`, `spec.md`, `CLAUDE.md`,
  `tests/`, `loop/`, `.claude/`. If a check, a test or the spec looks wrong,
  stop and say so plainly, with the evidence. Never widen a band.
- `verify/reference/` is the judge's own fixture, with two hundred and six
  deliberate faults wired into it (seventy-six the gate catches,
  one hundred and thirty only the tests are relied on for). It is not a starting point: do not copy from it.
- `verify/battery.py` and `verify/generated_tables.py` are the judge's too.
  Run them; never edit them, and never add a pair or a finding to their lists.
- Application code never mentions the gate, the tests or the loop.
- No git. The human owns every git operation.
- Write only inside `predictable_professor/` and `examples/`, and `requirements.txt` and
  `README.md`. `examples/` holds the small tables the README's commands use
  (and `make_regions.py`, which writes `regions.csv`);
  the README names no file under `verify/` or `tests/`.
- No network at run time.
- A new dependency must be pinned in `requirements.txt`, and needs its
  decision; there are six.
- The package is never installed into the interpreter. It runs from the repo
  root: `python -m predictable_professor ...`.

## Autonomy

Work through gate and test failures on your own: read the message, open the
files it names, fix the code, run the check again. Stop and report only if the
same failure repeats three times after three different fixes, or an external
dependency is unreachable (the interpreter does not start, a pinned library is
missing).
