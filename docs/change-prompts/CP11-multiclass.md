# CP11 — phase 1, pass 10: three classes or more (multiclass classification)

**What this file is.** Unlike CP1 to CP10, this is a record, not a prompt
that started a session. It says what the owner asked for, what was decided,
how the pass was run, and what is still to be run before it is merged. A
later session reads it as the history of the tenth pass; it is not to be run.

**Session:** one cloud session on 2026-12-12, on a two-core Linux machine with
the pinned libraries (Python 3.12.3). A lead (Fable) wrote the contract of the
pass and the rulings of D88; Opus agents built each part from that contract.
The pass was **not** built through `loop/run_loop.py`: no harness stage, no
tests stage and no build stage were run by the loop.

## Context

- Phase 1 had been through nine passes. As built by tasks T1 to T76 the
  application passed the full gate (60 checks, 44 failure modes, 58 pairs
  of a check and its mode), the full suite (2,211 cases passed with the
  four judge-tools files left out) and the mutation check (113 variants).
- **D85** (2026-11-28) had already decided the method: the headline with
  three or more classes is ROC AUC on the holdout, each class against the
  rest, averaged over the classes with equal weight, against 0.5, skill 2 x
  AUC - 1; each class's AUC is reported beside it; every rule written for
  two classes is extended. Its point 4 left four things to be settled when
  the change was written: what `task="auto"` does with more than two
  values, how each reading of the leak screen carries over, what happens
  below the class floor, and the run time with many classes.
- **The request.** On 2026-12-12 the owner asked for classification to
  handle three or more classes. The pass builds D85; **D88** records the
  rulings its point 4 asked for, and what D85 did not name (a class missing
  from a side, a fold or a resample; the tie rule of a unit's class; the
  names of the metric and the columns). D88 is reported to the owner for
  approval with the change.
- **Not in this pass:** `max_iter` (D75), the override of column roles (D76
  point 5), any cap on the number of classes, the fast profile's cap (it
  stays a simple random sample), and the nine limitation sentences.

## How the pass was run

1. The lead wrote the contract of the pass: the behaviour, every name fixed
   in advance (errors, keys, the metric, the gate's checks and datasets, the
   failure modes F36 to F42, the small faults M70 to M81 and their guard
   tests, the tasks T77 to T84), and the totals. **The one invariant:**
   every binary and every regression run produces what it produced before,
   but for one new key, `headline.class_scores`, null, and the end of the
   `whole_number_regression_target` message.
2. **The application and the reference were built independently from the
   contract**, by different agents, neither reading the other. The
   reference carries a `BROKEN == "..."` branch for each new failure mode
   and small fault.
3. The gate gained five datasets, added last so that no seed of an older
   one moved, and seven checks; its bands were measured over 30 seeds on
   both the reference and the application (spec 10.1).
4. The tests were written against the contract and run on the application;
   the tests that pinned the stop at three classes were loosened under D59
   and D65, each change listed in the test plan.
5. The battery, the generated tables, `spec.md`, the README and these
   documents were brought into line; the measurements are in
   `docs/measurements/CP11/`.
6. **An independent review** of the application, the reference and the
   tests against the contract **found no defect.**

The tasks T77 to T84 in `plan/tasks.json` record how the pass would be built
by the loop, so that the loop's ratchet holds the new gate checks and tests
from now on. They were not run as tasks. A run of three or more classes
finishes only once T77 to T81 are all built, so the tests and checks of a
finished run are listed on T81; the earlier tasks list the tests that stop
early or call a step function.

## What was proven in the session, and what remains

**Proven on the two-core machine:**

- `verify/smoke_test.py --list`: 67 checks; `--matrix`: 51 failure modes;
  67 pairs of a check and its mode.
- The gate with `--fast` passes on the application (65 checks, the two
  slow ones left out) and on the good reference; every older fast run of the
  application compared file for file before and after the pass differs only
  as the invariant allows.
- Each of the nine new pairs was proven by hand: on each broken copy F36 to
  F42 the check that names it fails (the self-test cannot run on two cores).
- The mutation check on the good reference and the 19 new variants (F36 to
  F42, M70 to M81): the good reference fails none of 2,327 tests, and each
  variant fails at least one. The 113 older variants were not run again.
- The full-profile check `model.selection_full` passes, and the three
  full-profile runs that finish on two cores give the same files as before
  the pass; `output.same_at_any_n_jobs` times out there at four jobs, before
  and after.
- The battery: the 163 runs of the five new gate runs hold on the
  application and on the good reference; no older pair moved.
- An independent review of the application found no wrong result, crash or
  break of the invariant.
- The suite on the application, the four judge-tools files left out: 2,366
  passed and one failed, the README test of a Windows path, which fails on
  Linux by construction.
- The generated tables: the 1,200 older default tables unchanged; the 29
  `three_classes` tables, the 41 `ambiguous_int` tables and 100 of the
  tenth pass's series agree with the reference.

**Run afterwards, on GitHub's runners (D89), 2026-12-12:** every item of the
list below but the last passed, by the workflow `Long proofs`: the full gate
(67 checks), the self-test (51 broken copies, 67 pairs), the mutation check
(132 variants), the battery (1,718 hold, 7 stated limits, 0 open), the
generated tables (1,300 agree) and the suite (2,368 passed; the four
judge-tools files were not run through pytest, their two tools being run
directly). `loop/run_loop.py doctor` was not run. The change had been merged
before these ran; the list stands as it was written.

**To be run on the owner's machine before the change is merged (D88):**

- the gate's self-test (`verify/smoke_test.py --selftest`), with its two
  slow checks, and the full gate;
- the full mutation check, of all 132 variants;
- the whole battery (`verify/battery.py mlprofessor`);
- the whole generated-table test (`verify/generated_tables.py mlprofessor`,
  1,300 tables), and the full suite with the four judge-tools files;
- `loop/run_loop.py doctor`.

## The changes, as a user would observe them

### A. The task rule (D88 point 1)

Under `task="auto"` a target that is not numeric with three or more
distinct values is a classification, decided by the rule: text can only be
classes. A numeric target of 3 to 20 values still stops with
`task_ambiguous`, whose message now names both `task='classification'` and
`task='regression'` (it said three classes were not supported). A declared
classification is honoured for any number of classes; there is no upper
limit. `task.type` stays `classification`; `task.positive_class` is null.

### B. Floors and the split (D88 points 3 and 5)

At least 10 rows of every class, else `too_few_rows`, naming the classes
under the floor; nothing is dropped or merged. A class with no row in the
holdout or in the training rows stops the run with a new error,
`class_missing`; a fold that lacks a class is not scored. The random split
stays stratified, as before; under the grouped scheme a unit counts with the
class most of its rows hold, the last in class order among equals, and the
holdout is drawn once for each class. `small_holdout` names the rarest class.

### C. The metric, the seam and the output (D85 points 1 and 2, D88 point 2)

`roc_auc_ovr`, the plain mean of the classes' ROC AUC against the rest,
against 0.5; `headline.class_scores` with each class's score, holdout rows
and skill, no interval. The models are handed codes 0 to k-1 in sorted class
order; a `predict_proba` must have one column per class. `predictions.csv`
is `row,y_true,p_0,...,p_{k-1}`, with no `y_pred`.

### D. The leak screen (D88 point 4)

Rule 1 reads any two classes. Every reader gives a probability for each
class and is scored by the macro skill against 0.98 and 0.90; the direct
reader is a tree of at most k leaves; the reading by levels keeps its floor
for each class. New: a column that tells one class from the rest with a
skill of 0.98 or more is warned about (`strong_single_column`, naming the
class), never excluded.

### E. Uncertainty and the statement (D88 points 2 and 3)

A resample that lacks a class is left out of the interval; the p-value
shuffles against the mean over every class; the statement of what the
headline rests on is on the macro score.

### F. The summary (D88 point 2)

One more line after `headline:`: `per class: lowest <class> <value>,
highest <class> <value>`, each class written as its `repr`.

## The judge, updated together

- **Reference:** all of A to F, built apart from the application.
- **Gate:** `signal_multi`, `noise_multi`, `rare_class`, `leak_multi`,
  `late_class`; checks `multi.headline_recomputed`, `multi.signal`,
  `multi.noise`, `multi.rare_class_stops`, `multi.leak_excluded`,
  `multi.class_leak_warned`, `multi.class_missing_stops`; F36 to F42.
- **Mutation check:** M70 to M81, each with a named guard; 132 variants.
- **Battery:** the five runs with their conclusions, the multiclass form of
  `predictions.csv`, and the change `target_respelt_multi`; nothing added to
  the stated limits.
- **Generated tables:** multiclass on both sides; a series of the tenth pass
  from 2,000,000 (`--tenth N`).
- **Tests:** `tests/cp11_helpers.py`, `tests/test_multiclass_*.py`,
  `tests/test_guard_review9.py`, `tests/test_readme_pass10.py`, the strict
  `tests/test_judge_tools_pass10.py`; the loosenings in `plan/test-plan.md`.
- **Spec:** every rule of A to F, section 10.12 and the limits of section 11.

## Out of bounds

- The nine limitation sentences (a tenth would change every binary and
  regression output).
- The fast profile's cap.
- Any cap on the number of classes.
- `max_iter` (D75) and the override of column roles (D76).
- A rule for a stated limit: the mean that hides classes that cannot be told
  apart, class scores without an interval, a numeric target of 3 to 20
  values that needs a declaration, a column that separates one class
  cleanly (warned, not excluded).
