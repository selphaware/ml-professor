"""The Predictable Professor gate (phase 1), built on gatekit.

Deliverable: the package folder `predictable_professor`. The gate runs it the way a user
would, `python -m predictable_professor profile ...` with the working directory set to
the folder's parent, in a new process per dataset, and reads the two files the
tool writes. One check drives the Python function instead.

A modelling tool has no right answer on real data, so nothing here asserts a
score on real data. Every dataset is synthetic, generated below from a fixed
seed into verify/artifacts/data/, and built so the right conclusion is known.

Named silent failures (docs/DECISIONS.md D13; spec.md "Failure modes"):
  F1 a fitted step sees the holdout          F5 the task is misread
  F2 a leak is used as a feature             F6 something is lost unreported
  F3 the headline is a cross-validation score F7 time order is ignored
  F4 accuracy is the headline                F8 only the training-mean baseline
  F9 copies of holdout rows in training are scored with no error (D49)
  F10 an entity has rows on both sides of the split although its column was declared (D57)

F6, F7 and F8 each have more than one form, and one broken fixture cannot fail
every check of its family. The other forms have fixtures of their own (D46):
  F6b a column is lost from the accounting    F6d a long row is read silently
  F6c a model family is lost from the table   F7b a day-first date is parsed leniently
  F7c whole-number time keys are read as floats, so distinct instants merge (D50)
  F7d a table with a date column is split at random without the caller's say (D58)
  F8b a panel is scored against the training mean although its entities were declared (D57)

The sixth pass added four (D62 to D66):
  F11 a statement the caller did not make is assumed: nothing said about time order,
      or about entities, and the run goes ahead (D63)
  F12 `duplicates="group"` forms its sets with the target, so a held-out set has only
      its opposite class among the training rows (D62)
  F13 the grouped holdout takes far more than a quarter because a large entity was
      drawn early (D64)
  F14 dates written as whole numbers, YYYYMMDD, are a numeric feature (D66)

The seventh pass added three (D69, D70, D72): the forms of F12 and F14 that the sixth
review found by adding one column and changing one cell, and the fast profile's cap:
  F12b `duplicates="group"` and a column the leak screen removes: combinations of the
       features that are left are on both sides of the split, and the run goes ahead
  F14b one value that is no date, and a column of dates written YYYYMMDD is a numeric
       feature again
  F15  the fast profile leaves out an entity larger than its cap, or one of a quarter
       or more of the rows that is drawn late, and reports on the rest
And it gave a broken fixture to each of the seven checks that named no failure mode and
had never been seen to fail (D64, D71), each the fault its own message names:
  F16 the positive class is inverted            F20 a part of the output is missing
  F17 the worst configuration is chosen         F21 a clock value outside meta.timing
  F18 a date column gets no warning             F22 the resamples depend on the cores
  F19 the result object is not the file

The eighth pass added six (D73, D74, D76): what the judge's two other tools found on
their first run, each with a run of its own, a check that names it and a broken copy:
  F23 under time order with no entity column the previous value is a baseline only
      while every timestamp is unique: one repeated row leaves the training mean alone
  F24 the leak screen reads a column with its tree alone: under time order a rescaled
      copy of a wandering target stays a feature
  F25 no row is set aside from the leak screen: one extreme target cell switches it
      off, and a copy of the target stays a feature
  F26 the largest row's share is taken of the absolute errors, not of the squared
      errors: the number reported is not the share of the score
  F27 the id-like rule for whole numbers is D19's clause alone: an identifier is a
      feature once the rows are shuffled
  F28 under the grouped scheme the choice between configurations is made however few
      rows the folds beside one large entity train on

The ninth pass added seven (D77, D78, D80, D81): the result now says what its headline
rests on, and the leak screen reads a column by its levels. Each has a run of its own
but the first, a check that names it and a broken copy:
  F29 the statement of what the headline rests on is not of a shuffle of the holdout:
      every column's holdout values are left where they are
  F30 a headline skill of 0.98 or more carries no `near_perfect_headline` warning
  F31 columns that are copies of one another are shuffled one at a time
  F32 the leak screen does not read a column by its levels: a coded copy of the
      target, its labels in random order, is a feature
  F33 the order reading puts rows of equal column value in the target's order: a
      column of noise with repeated values is warned about
  F34 where more training rows are marked than may be set aside, rule 2 scores every
      row: a copy of a long-tailed target with five cells moved is kept
  F35 under time order a holdout of half of the rows or more is not named

The tenth pass added seven (D85, D88): classification now takes three classes or more,
scored by the mean of the classes' ROC AUC against the rest. Five datasets of their
own, a target `region` of three or four classes written as text:
  F36 the multiclass headline weights each class by its share of the holdout rows,
      not equally
  F37 the probability columns of a multiclass run are out of class order (reversed)
      wherever they are read: the score and the written columns
  F38 a class under the floor of 10 rows is dropped with its rows, in silence, and
      the run goes ahead on the rest
  F39 the leak screen reads a multiclass column by the average over the classes
      alone: a column that gives one class away is not named
  F40 the missing-by-class rule compares the first two classes only
  F41 a class with no row in the holdout is left out of the average in silence,
      where the run must stop
  F42 a multiclass run writes `row,y_true,y_pred` with the probability of the second
      class only: the headline cannot be recomputed

The eleventh pass added six (CP12, D90): a caller's override of column roles, `roles`
and `--role COLUMN=ROLE`. Four datasets and six runs of their own, none with a band:
  F43 the column a caller excluded is recorded as excluded and still reaches the models
  F44 a column kept by the override gets a null leak_rule and no warning: the screen's
      verdict is lost
  F45 one feature override switches the leak screen off for every column
  F46 a feature override is recorded and not applied at step 5: rules 2a and 8b are
      still asked, and the column stays excluded with no error
  F47 a feature override is honoured whatever the other rules say: a date column in
      text becomes a categorical feature
  F48 a key of roles that is no column is dropped in silence
The review of that pass added one (CP12 section 11, D91), with a dataset, a run and a
check of its own:
  F49 a forced-in identifier hides the copies and nothing says so: no copies_rule_bypassed
      warning is ever raised, and a table with every row written twice finishes in silence
The twelfth pass added seven (CP13, D67, D75, D92): the caller's list of model families,
`--models`, the iteration cap, `--max-iter`, and a small neural network, the `network`
family. Three datasets and seven runs of their own; two checks assert a measured band:
  F50 models is written to input.models and not applied: the default families all run
  F51 a default family is left out and nothing says so: no default_family_left_out warning
  F52 a fit stops at the cap and nothing says so: no not_converged warning is ever raised
  F53 under the fast profile a family it does not have is dropped in silence
  F54 the network family is listed and never really fitted: its configurations are built
      as the linear model's
  F55 in a regression the network's predictions are never turned back from the
      standardised target
  F56 the network ignores the seed: two identical calls differ
The review of that pass (CP13 section 10, D93) made the network stop on the log loss of
an inner tenth, in a loop of the tool's own, and added one, with a dataset, a slow run and
a check of its own (`network_rare`, `network_rare_alone`, `network.rare_class`):
  F57 the network's stopping rule reads accuracy on the inner rows, not the loss: on a
      rare class no pass beats the first, and the first pass's weights are kept
The fifteenth pass added ten (CP17, D108 to D112): the caller's parameters of a family,
`--param`, the number of folds, `--folds`, and two families, `lasso` and `svm`. Two datasets
and eight runs of their own; one check asserts a measured band:
  F58 params is written to input.params and not applied: the usual settings run
  F59 the settings are listed and never reach the estimator, which is fitted with defaults
  F60 the end of a range is left out: 0.1 to 0.3 by 0.1 is two values, not three
  F61 folds is written to input.folds and five folds run all the same
  F62 the number of folds moves the holdout or the leak screen
  F63 of the settings asked for, the one that does best on the holdout is taken
  F64 the lasso family is listed and a ridge penalty is fitted: no column is left out
  F65 in a regression the svm's predictions are never turned back from the standardised
      target
  F66 a fit of the svm used a draw of its rows and no svm_rows_drawn warning says so
  F67 params sets a family that does not run, and it is dropped in silence
That makes 92 checks, 76 broken copies and 92 pairs of a check and a mode it names.

The self-test proves more than gatekit asks. gatekit accepts a failure mode as
soon as one check that names it fails on its fixture. Here every check that
names a mode must fail on that mode's own fixture, and the self-test prints
the table that shows it (see `ProvenGate`).

The judge's own arithmetic (ROC AUC, each class's ROC AUC against the rest,
squared error, row counts, which rows are the holdout) is standard library only, so it shares no bug with pandas, numpy
or scikit-learn. Every score is asserted as a band; every band was measured on
the reference implementation in verify/reference/ over 30 data seeds, and the
measurements are written beside it.

The files a run reads are kept: verify/artifacts/runs/<run>/ for a gate run on
a build, verify/artifacts/selftest_runs/<fixture>/<run>/ for the self-test, so
that a self-test never overwrites the files a builder is told to read (D46).

Usage
    python verify/smoke_test.py predictable_professor [--only id,id] [--fast] [--json]
    python verify/smoke_test.py --selftest | --list | --matrix
"""
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gatekit import EXIT_FAIL, EXIT_PASS, CheckFailed, Gate, HarnessError  # noqa: E402


def fixture_name(deliverable):
    """Which fixture a deliverable is: `good`, a failure-mode id, or None for a build.

    A fixture is a copy of the reference implementation, and its `_variant.py`
    says which fault it carries. A build has no such file.
    """
    try:
        text = (Path(deliverable) / "_variant.py").read_text(encoding="utf-8")
    except OSError:
        return None
    found = re.search(r"^BROKEN\s*=\s*(None|'[^']*'|\"[^\"]*\")\s*$", text, re.M)
    if not found:
        return None
    return "good" if found.group(1) == "None" else found.group(1)[1:-1]


class _HeldVerdict:
    """Standard output for the length of a self-test.

    Every line goes straight through, except gatekit's verdict, its last line,
    which is kept back: the proof table is printed above it, and the verdict
    stays the last line of the self-test, where the loop's doctor reads it.
    """

    def __init__(self, stream):
        self.stream, self.verdict, self._partial = stream, [], ""

    def write(self, text):
        self._partial += text
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            if line.startswith("SELFTEST: "):
                self.verdict.append(line)
            else:
                self.stream.write(line + "\n")
        return len(text)

    def flush(self):
        self.stream.flush()

    def release(self):
        if self._partial:
            self.stream.write(self._partial)
            self._partial = ""
        self.stream.flush()


class ProvenGate(Gate):
    """gatekit's gate, with a self-test that also proves every `catches`.

    gatekit's self-test passes a failure mode when any one check that names it
    fails on its fixture. A check could therefore name a mode and never have
    been seen to fail: the second review found four (D46). This self-test adds
    the stricter rule: **every check that names a failure mode fails on that
    mode's own fixture, in every run of it** (a fixture is run from a temporary
    folder and from the project folder). It prints the table that proves it,
    and a second table, for information only, of the checks that give a `why`
    in place of a failure mode and the fixtures they failed on.

    gatekit is a kit file and is not changed: this class only watches the runs
    the self-test makes, and keeps gatekit's verdict line back so that it is
    still the last line printed.
    """

    _watching = None        # fixture name -> the checks that failed, one set per full run

    def run(self, deliverable, only=None, fast=False):
        results = super().run(deliverable, only=only, fast=fast)
        if self._watching is not None and only is None and not fast:
            self._watching.setdefault(fixture_name(deliverable), []).append(
                {r["id"] for r in results if not r["ok"]})
        return results

    def selftest(self):
        self._watching = {}
        held = _HeldVerdict(sys.stdout)
        sys.stdout = held
        try:
            code = super().selftest()
        finally:
            sys.stdout = held.stream
            held.release()
            seen, self._watching = self._watching, None
        unproved = self._print_proof(seen) if seen else []
        if code == EXIT_PASS and unproved:
            for check_id, mode in unproved:
                print(f"SELFTEST DEFECT: check '{check_id}' names {mode} and did not fail on "
                      f"the {mode} fixture in every run of it. A check that names a failure "
                      "mode must be seen to fail on it: fix the check, give the form a "
                      "fixture of its own, or correct catches=[...].")
            print(f"SELFTEST: FAIL ({len(unproved)} defect(s))")
            return EXIT_FAIL
        for line in held.verdict:
            print(line)
        return code

    def _print_proof(self, seen):
        """Print both tables. Returns the (check, mode) pairs that were not proved."""
        modes = list(self._modes)
        runs = {mode: seen.get(mode, []) for mode in modes}
        always = {m: set.intersection(*runs[m]) if runs[m] else set() for m in modes}
        ever = {m: set().union(*runs[m]) if runs[m] else set() for m in modes}
        unproved = []
        print("\nPROOF: every check that names a failure mode, run on that mode's own fixture")
        print("| Check | Names | Failed on that fixture | Also failed on the fixture of |")
        print("|---|---|---|---|")
        for entry in self._checks.values():
            if not entry["catches"]:
                continue
            verdicts = []
            for mode in entry["catches"]:
                proved = bool(runs[mode]) and entry["id"] in always[mode]
                verdicts.append(f"{mode}: yes, {len(runs[mode])} of {len(runs[mode])} runs"
                                if proved else f"{mode}: NO")
                if not proved:
                    unproved.append((entry["id"], mode))
            others = [m for m in modes if m not in entry["catches"] and entry["id"] in ever[m]]
            print(f"| {entry['id']} | {', '.join(entry['catches'])} | {'; '.join(verdicts)} | "
                  f"{', '.join(others) or '-'} |")
        pairs = sum(len(c["catches"]) for c in self._checks.values())
        print(f"{pairs - len(unproved)} of {pairs} pairs of a check and a failure mode it names "
              f"were seen failing, over {len(modes)} broken fixtures.")
        print("\nFOR INFORMATION: checks that give a reason in place of a failure mode, and the "
              "broken fixtures they failed on (no part of the verdict)")
        print("| Check | Failed on the fixture of |")
        print("|---|---|")
        for entry in self._checks.values():
            if not entry["catches"]:
                on = [m for m in modes if entry["id"] in ever[m]]
                print(f"| {entry['id']} | {', '.join(on) or 'none: never seen to fail here'} |")
        return unproved


gate = ProvenGate("predictable_professor")

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference" / "predictable_professor"
PARALLEL = 16                # tool runs side by side, each single-threaded (D72)
# Seconds between process starts. Measured on this machine on 2026-11-15, when the
# interpreter's base and standard library sat on A:, a drive mapped to a loopback
# network share: interpreters started at the same instant (eight, four, or just
# two) all blocked for exactly 35 or 70 seconds and then finished together; 35
# seconds is the share's lock-break timeout. Rounds of eight starts that blocked,
# by spacing: none 6 of 6, 0.1 s 2 of 2, 0.2 s 3 of 30, 0.3 s 0 of 30, 0.5 s 0 of 30.
# Since D32 the base is a local path. Measured again on 2026-11-16: eight starts at
# the same instant, 30 rounds, twice, and none blocked. Until D72 the spacing stayed at
# 0.5 seconds with 8 runs side by side, and it was most of the gate's time: 17.3
# seconds on each edit and 22.6 in full. Measured on 2026-11-22, three gate runs for
# each setting, every verdict the same (docs/measurements/CP8): at 0.25 seconds and 16
# side by side, 10.5 and 13.1 seconds. That is the setting now (D72).
# The eighth pass added five fast runs: 38 of the 43 runs are started on each edit,
# where 33 of 38 were. That is five more starts, 1.25 seconds at this spacing. Measured
# on 2026-11-25 in turn with the gate as it was, on an idle machine, one run each: 14.6
# seconds on each edit against 13.7, and 20.7 in full against 17.8. Every other round
# was taken with the judge at work on the machine (15 to 66 seconds for either gate)
# and says nothing of the gate (docs/measurements/CP9).
# The ninth and tenth passes added six and five fast runs: 49 of the 54 runs were started
# on each edit. The eleventh pass (CP12) adds six more, each a run of 1,200 rows under the
# fast profile: 55 of the 60 runs are started on each edit, and the five full-profile runs
# are left for the end. The review of that pass (CP12 section 11) adds one more: 56 of 61. Not timed on the owner's machine; on the two-core machine of the
# session, with other work on it, the per-edit gate on the reference took 58 seconds before
# the six runs were added.
# The twelfth pass (CP13) adds three fast runs of 1,200 rows and four full-profile runs that
# fit the network: 59 of the 68 runs are started on each edit, and the nine full-profile
# runs are left for the end. On the two-core machine of that session, with other agents at
# work on it, the per-edit gate on the reference took 66 seconds before the runs were added.
# The review of that pass (D93) adds one full-profile run, `network_rare_alone`: 59 of the 69
# runs are started on each edit, and the ten full-profile runs are left for the end.
START_SPACING = 0.25
FAST_CAP = 2000              # spec.md: the fast profile's row cap
SEED = 1115                  # base seed of every dataset the gate uses
MISSING_TOKENS = {"", "n/a"}  # the only missing-value spellings the gate writes

LIMITATIONS = [
    "Predictability here means how well these model families did on this data under this "
    "validation scheme.",
    "Low skill is not proof that the target cannot be predicted.",
    "High skill is not proof of cause.",
    "A random split is optimistic when rows are ordered in time or one entity appears on "
    "many rows.",
    "Look-ahead inside the caller's own features cannot be detected.",
    "Classification skill and regression skill are on different scales and are not comparable.",
    "A CSV file is read with pandas' types, so text identifiers can lose leading zeros; "
    "pass a DataFrame to control the types.",
    "Intervals are approximate: they tend to be too narrow when the holdout is short and, "
    "under time order, when errors are serially correlated.",
    "Negative skill means the models did worse than the baseline on the holdout; read it as "
    "no evidence of predictability.",
]

# ---------------------------------------------------------------- bands --
# Each band: (low, high) on headline.skill. Measured on the reference
# implementation ("good") and on each broken copy the check is meant to catch,
# over 30 data seeds, fast profile unless stated. Each band is the good mean
# plus or minus about 4.5 standard deviations, so that a correct implementation
# whose random split differs from the reference's still lands inside.
# Do not widen a band because a build misses it: a miss is a finding.
BANDS = {
    # good 0.651..0.807 (mean 0.727, sd 0.040). `leak` with both leaks excluded:
    # 0.645..0.791. F2 (leak screen removed) on `leak`: 1.0000 on every seed.
    "signal_clf": (0.54, 0.91),
    # good 0.811..0.878 (mean 0.844, sd 0.018). `leak_reg` with the copy excluded:
    # 0.810..0.882. F2 on `leak_reg`: 0.9994..0.9996.
    "signal_reg": (0.76, 0.93),
    # good 0.630..0.824 (mean 0.731, sd 0.039). Re-measured on 30 other seeds when
    # `revenue` and `fee` were added and three text cells of `spend` were reworded:
    # 0.670..0.826 (mean 0.746, sd 0.035), identical seed by seed before and after,
    # since neither new column reaches a model and `spend` parses as it did. Band
    # unchanged (docs/measurements/CP1). `messy_shuffled`, the same rows in another
    # order (CP9): good 0.660..0.820 (mean 0.739, sd 0.040). F27 (`record_id` a
    # feature) lands inside this band (0.660..0.820); it is caught by the role.
    "messy": (0.55, 0.91),
    # good -0.099..+0.141 (mean +0.010, sd 0.058). F1 (refit on all rows):
    # 0.389..0.559 when the linear model is chosen, 1.0000 when the tree is.
    "noise_clf": (-0.27, 0.27),
    # good -0.502..-0.253 (mean -0.357, sd 0.062): 300 useless columns on 1,125
    # training rows cost a linear model about a third of the baseline's error.
    # F1: +0.126..+0.271. The unlimited tree, if wrongly chosen: about -1.
    "noise_reg": (-0.65, -0.05),
    # good -0.185..+0.182 (mean -0.001, sd 0.092); about 25 positives in the holdout.
    "imbalanced": (-0.42, 0.42),
    # full profile, 400 rows: good -0.223..+0.189 (mean -0.008, sd 0.102). F3 lands
    # inside this band (-0.233..+0.218); it is caught by the exact comparison instead.
    "selection_full": (-0.47, 0.47),
    # good -0.167..+0.270 (mean +0.012, sd 0.104). F7 (shuffled split): 0.994..1.000.
    "time_blocks": (-0.48, 0.48),
    # good -0.118..+0.009 (mean -0.008, sd 0.024, skewed down). F8 (training mean
    # only): 0.881..1.000. `walk_repeated`, one row written twice (CP9): good
    # -0.037..+0.008 (mean -0.003, sd 0.010); F23 (the previous value lost at a repeated
    # timestamp) stops with `no_features` on 29 seeds of 30 and gives 0.978 on the
    # other; the reference as it was 0.961..1.000. `walk_copy` with the copy excluded
    # (CP9): good -0.194..+0.007 (mean -0.014, sd 0.039, skewed down, one seed below
    # -0.07); F24 (the copy a feature): 0.890..0.999.
    "random_walk": (-0.30, 0.05),
    # 300 entities of 5 rows, a label per entity, `--group-col customer` (CP6):
    # good -0.260..+0.168 (mean -0.027, sd 0.119). F10 (the split ignores the entity column): +0.760..+0.882.
    "entities": (-0.57, 0.52),
    # twelve random walks on the same dates, `--group-col series` (CP6): good
    # -0.023..+0.006 (mean -0.003, sd 0.007). F8b (scored against the training
    # mean): 0.995..0.999.
    "panel": (-0.04, 0.03),
    # a region of 4 levels and a branch of 16, 2,000 rows, a label drawn at random,
    # `--duplicates group` (CP7): good -0.121..+0.084 (mean -0.000, sd 0.044). F12 (the
    # sets formed with the target): -1.000..-0.648 (mean -0.906, sd 0.094).
    "few_valued": (-0.20, 0.20),
    # one entity of 1,490 rows beside 255 of two, the target noise, `--group-col
    # customer` (CP9). No choice between configurations is made on folds that train on
    # a few rows: they are taken in configuration order (D74). Good -0.0117..+0.0030
    # (mean -0.0037, sd 0.0040), the linear model on 30 of 30 seeds. F28 (the choice
    # made all the same): the tree on 2 seeds of 30, -0.872 and -0.806, and inside the
    # band on the other 28, where the missing warning is what fails.
    "dominant_entity": (-0.03, 0.02),
    # Three classes, north 60%, east 30%, west 10%, told apart by f1 and f2 (CP11, data seeds
    # 1115 + 100k, k = 0..29, one thread). Good 0.626..0.780 (mean 0.718, sd 0.038), the
    # linear model on 30 of 30 and `west` the highest class on 30 of 30; the application
    # 0.642..0.794 (mean 0.723, sd 0.041), the same. F37 (the probability columns reversed):
    # -0.077..+0.053, `west` the highest on 0 of 30. Gap from F37 to the band: 0.49.
    "signal_multi": (0.54, 0.89),
    # Four classes drawn with equal shares, independently of 300 noise columns (CP11, the
    # same seeds). Good -0.061..+0.063 (mean -0.005, sd 0.033); the application
    # -0.110..+0.071 (mean +0.001, sd 0.041). F1 (refit on all rows): +0.553..+1.000 (1.000
    # where the tree is chosen, 17 of 30). Gap from F1 to the band: 0.40.
    "noise_multi": (-0.16, 0.15),
    # The twelfth pass (CP13): full-profile runs, measured on the reference over data seeds
    # 1115 + 100k, k = 0..29, tool seed 0, one thread; each band the reference's mean +- 4.5
    # sd, rounded outwards, as spec 10.12 derives the tenth pass's. Measured again after the
    # review (D93), with the network trained by the tool's own loop and stopped on the loss
    # of its inner tenth; the first build's numbers are kept beside them.
    # `network_rings` under `--models linear`: good -0.164..+0.100 (mean -0.002, sd 0.063),
    # a linear configuration on 30 of 30, the same before and after D93 (no network runs);
    # the application -0.081..+0.126 (mean +0.011, sd 0.054).
    "network_rings_linear": (-0.29, 0.29),
    # `network_rings` under `--models linear,network`, D93: good 0.793..0.914 (mean 0.852,
    # sd 0.029), a network configuration chosen on 30 of 30. F54 (the network built as the
    # linear model): -0.164..+0.100, a linear configuration chosen on 30 of 30. Gap from F54
    # to the band: 0.62. The application, D93: 0.781..0.904 (mean 0.856, sd 0.029), a network
    # configuration chosen on 30 of 30. First build (scikit-learn's early stopping): good
    # 0.761..0.923 (mean 0.857, sd 0.028), band (0.73, 0.99).
    "network_rings_both": (0.72, 0.99),
    # `network_noise` under `--models network`, D93: good -0.201..+0.007 (mean -0.052, sd
    # 0.037). F55 (predictions never turned back): -19.03..-13.58. F1 (refit on all rows),
    # for information only: -0.017..+0.115 (mean +0.025, sd 0.032), inside the band: the
    # network does not learn the holdout's noise, so this check does not name F1
    # (multi.noise and the model.noise_* checks do). The application, D93: -0.130..+0.003
    # (mean -0.034, sd 0.026). First build: good -0.161..-0.012, band (-0.23, 0.11).
    "network_noise": (-0.22, 0.12),
    # `network_rare` under `--models network` (D93; the band of the rim, 3,000 rows): good
    # 0.308..0.672 (mean 0.524, sd 0.089), the same 30 seeds. F57 (the stopping rule reads
    # accuracy): -0.457..-0.103 on 28 of 30 seeds, the first pass's weights kept in every
    # fit; on 2 (k = 20 and 26) one fit, the refit or one configuration's, came to put an
    # inner row of the rare class above one half, its accuracy rose by one row and it moved
    # on to trained weights: 0.436 and 0.585, inside the band. On the gate's own seed, k = 0,
    # F57 gives -0.369. The application: 0.333..0.647 (mean 0.499, sd 0.080). NOT A CLEAR GAP
    # ON EVERY SEED: put to the lead with CP13 (part 3).
    "network_rare": (0.12, 0.93),
    # The fifteenth pass (CP17), the same 30 seeds, tool seed 0, one thread.
    # `svm_curve` under `--models svm`: good 0.746..0.820 (mean 0.777, sd 0.020). F65
    # (predictions never turned back): -18.69..-13.53. The application: 0.749..0.831 (mean
    # 0.786, sd 0.022). Of what is drawn 0.84 can be known: the rest is the noise.
    "svm_curve": (0.68, 0.87),
    # `params_noise` under sixty settings of a tree has no band: the check compares the
    # chosen configuration with the folds' means, exactly. For information: good
    # -0.319..+0.175 (mean -0.052, sd 0.118), the best mean over the folds chosen on 30 of
    # 30; the application -0.153..+0.161 (mean -0.023, sd 0.082), 30 of 30; F63 (the best of
    # sixty on the holdout) -0.067..+0.311 (mean +0.126, sd 0.102), 0 of 30.
}
# The mean of y_pred on `network_noise` under `--models network` (the target is 1,000 + 250
# x noise), the same 30 seeds, D93: good 972.5..1038.3 (mean 1004.9, sd 12.39); band mean
# +- 4.5 sd, rounded outwards. F55: -0.1..+0.1, on the scale of the standardised target.
# F1: 977.6..1024.4. The application, D93: 964.3..1027.4 (mean 1001.3, sd 11.54). First
# build: good 968.6..1041.9, band (930, 1075).
NETWORK_NOISE_MEAN_PRED = (945.0, 1065.0)
# The mean of y_pred on `svm_curve` under `--models svm` (the target is 1,000 + 250 x a
# curve), the same 30 seeds: good 976.7..1041.5 (mean 1001.2, sd 13.83); band mean +- 4.5 sd,
# rounded outwards. F65: -0.09..+0.16. The application: 972.3..1029.1 (mean 1002.3, sd 13.77).
SVM_CURVE_MEAN_PRED = (935.0, 1065.0)
# The fast profile's p-value takes the values k/201. On noise_clf: good 0.0100..0.965
# (never at the floor in 30 seeds); F1 exactly 1/201 = 0.004975 on all 30. The cut-off
# sits between 1/201 and 2/201. A correct implementation lands on the floor by chance
# once in 201 runs: that is the price of asserting a p-value at all.
P_VALUE_FLOOR = 0.0075
# |headline.score - majority share| on `imbalanced`: good 0.363..0.549 (mean 0.452,
# sd 0.047); F4 (accuracy as the headline) 0.000..0.078.
MAJORITY_MARGIN = 0.20


# ------------------------------------------------- synthetic ground truth --

def _f(value, places=4):
    return f"{value:.{places}f}"


SEG_EFFECT = {"A": -1.0, "B": 0.0, "C": 0.5, "D": 1.2}
REGIONS = ["north", "south", "east", "west"]
OPENERS = ["called about", "asked for", "complained about", "praised", "returned", "queried",
           "cancelled", "renewed", "upgraded", "downgraded", "paused", "reported", "requested",
           "disputed", "confirmed", "missed", "rescheduled", "declined", "accepted", "reviewed",
           "forgot", "changed", "lost", "found", "shared", "ignored", "escalated", "closed",
           "reopened", "mentioned", "compared", "tested", "wanted", "needed", "liked",
           "disliked", "questioned", "approved", "rejected", "noticed"]
CLOSERS = ["the invoice", "a refund", "late delivery", "the new plan", "a faulty unit",
           "the price rise", "their password", "the mobile app", "a discount", "the contract",
           "billing dates", "a missing part", "the welcome pack", "an engineer visit",
           "the loyalty scheme", "account access", "a duplicate charge", "the help pages",
           "opening hours", "a replacement", "the annual review", "data usage", "the survey",
           "a callback", "the direct debit", "an address change", "the paper bill",
           "a second user", "the trial period", "delivery slots", "the warranty",
           "a price match", "the renewal letter", "an outage", "roaming charges",
           "the handset", "a late fee", "the upgrade offer", "store staff", "the website"]


def _signal_row(rng):
    """Two numeric features and one categorical decide the outcome; the rest is noise."""
    f1, f2, seg = rng.gauss(0, 1), rng.gauss(0, 1), rng.choice("ABCD")
    z = 1.6 * f1 - 1.2 * f2 + SEG_EFFECT[seg]
    y = 1 if rng.random() < 1 / (1 + math.exp(-z)) else 0
    return {"f1": f1, "f2": f2, "seg": seg, "z": z, "y": y,
            "noise": [rng.gauss(0, 1) for _ in range(3)], "region": rng.choice(REGIONS)}


def make_signal_clf(seed, n=1500, numeric_target=False, leak=False):
    rng = random.Random(seed)
    header = ["f1", "f2", "seg", "n1", "n2", "n3", "region"]
    if leak:
        header += ["outcome_copy", "settlement_amount", "strong_feature"]
    rows = []
    for _ in range(n):
        r = _signal_row(rng)
        row = [_f(r["f1"]), _f(r["f2"]), r["seg"]] + [_f(v) for v in r["noise"]] + [r["region"]]
        if leak:
            row += [_f(r["y"] + rng.gauss(0, 0.15)),                  # a noisy copy of the target
                    _f(rng.gauss(1000, 200), 2) if r["y"] else "",    # filled only after the event
                    _f(r["z"] + rng.gauss(0, 0.5))]                   # strong, and legitimate
        rows.append(row + [r["y"] if numeric_target else ("yes" if r["y"] else "no")])
    return header + ["outcome"], rows, ()


def make_near_leak(seed, n=1500, share=0.02):
    """signal_clf plus `outcome_noisy`: the target with exactly 2% of its labels flipped.

    Not a leak by the 0.98 rule, and far too good to pass without comment (D30). The
    rows to flip come from their own stream, and their number is fixed at 30 of
    1,500. Measured over 30 data seeds, the column's single-column skill: 0.938 to
    0.960 (mean 0.949, sd 0.005) with exactly 2% of the rows flipped; 0.924 to 0.959
    (mean 0.948, sd 0.008) with each row flipped at a 2% chance, where the share
    itself varies with the seed and 0.98 is only 4.2 sd above the mean.
    """
    header, rows, blank_after = make_signal_clf(seed, n=n)
    flipped = set(random.Random(f"near_leak.outcome_noisy.{seed}")
                  .sample(range(n), round(share * n)))
    other = {"yes": "no", "no": "yes"}
    rows = [row[:-1] + [other[row[-1]] if i in flipped else row[-1], row[-1]]
            for i, row in enumerate(rows)]
    return header[:-1] + ["outcome_noisy", "outcome"], rows, blank_after


def make_long_rows(seed, n=1500):
    """signal_clf with a row number from 1 leading every data row, and no name for it.

    The header has eight names and every row nine fields: a table exported with
    its row numbers. pandas reads the file without complaint. It takes the leading
    field as the index, which for row numbers is a `RangeIndex`, and gives the
    eight names to the eight fields that follow, so the table it returns looks
    like `signal_clf` and a column of the file is gone with nothing said. The
    tool must stop instead (spec.md section 6; docs/measurements/CP2).
    """
    header, rows, blank_after = make_signal_clf(seed, n=n)
    return header, [[i + 1] + row for i, row in enumerate(rows)], blank_after


def make_signal_reg(seed, n=1500, leak=False):
    rng = random.Random(seed)
    header = ["f1", "f2", "n1", "n2", "n3", "region"] + (["amount_scaled"] if leak else [])
    rows = []
    for _ in range(n):
        f1, f2 = rng.gauss(0, 1), rng.gauss(0, 1)
        y = 2.0 * f1 - 1.2 * f2 + rng.gauss(0, 1)
        row = [_f(f1), _f(f2)] + [_f(rng.gauss(0, 1)) for _ in range(3)] + [rng.choice(REGIONS)]
        if leak:
            row.append(_f(3.7 * y + 12 + rng.gauss(0, 0.2)))          # the target, rescaled
        rows.append(row + [_f(y)])
    return header + ["amount"], rows, ()


def make_noise(seed, n=1500, columns=300, kind="clf", share=0.5, region=False, classes=None):
    """Nothing here predicts the target. Many columns, so that a model refitted on
    the holdout rows (F1) shows skill whichever model the tool chose.

    With `classes` (D85, D88) the target is `region`, one of those classes drawn with
    equal shares, in place of `outcome`; every other draw is as for a coin flip.
    """
    rng = random.Random(seed)
    header = [f"n{i + 1:03d}" for i in range(columns)] + (["region"] if region else [])
    rows = []
    for _ in range(n):
        row = [_f(rng.gauss(0, 1)) for _ in range(columns)]
        if region:
            row.append(rng.choice(REGIONS))
        if classes:
            row.append(rng.choice(classes))
        elif kind == "clf":
            row.append("yes" if rng.random() < share else "no")
        else:
            row.append(_f(rng.gauss(0, 1)))
        rows.append(row)
    target = "region" if classes else "outcome" if kind == "clf" else "amount"
    return header + [target], rows, ()


def make_ambiguous(seed, n=1500):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        f1 = rng.gauss(0, 1)
        rating = max(1, min(7, round(4 + 1.2 * f1 + rng.gauss(0, 1))))
        rows.append([_f(f1), _f(rng.gauss(0, 1)), rng.choice("ABCD"), rating])
    return ["f1", "f2", "seg", "rating"], rows, ()


def make_messy(seed, n=1540):
    """signal_clf with everything a real export does to a table.

    `spend` is numeric with eight text cells, none of them a number with thousands
    separators, so it goes on testing coercion (D34). Two columns test D28 and D34,
    each drawn from its own stream and written after the target, so no other column
    of this table depends on them:

    `revenue` is written with thousands separators throughout. About one value in
    five is below 1,000 and so carries no separator: fewer than 90% of the values
    parse as plain numbers, fewer than 90% carry a separator, and only the two
    together reach 90%. Nearly every value is distinct, so without the rule the
    column would be called id-like.

    `fee` is plain numbers below 1,000 except for six cells of 1,000 or more, which
    carry a separator. More than 99% of its values parse, so the coercion rule
    alone would keep it as numeric with its six largest values turned into missing.
    """
    rng = random.Random(seed)
    amounts = random.Random(f"messy.revenue.{seed}")
    fees = random.Random(f"messy.fee.{seed}")
    large_fee = set(fees.sample(range(n), 6))
    base = [_signal_row(rng) for _ in range(n)]
    visits = rng.sample(range(1000, 100000), n)          # distinct, whole, not in order
    special = rng.sample(range(n), 18)
    # Until D34 the second, fourth and seventh of these were `1,200`, `3,450` and
    # `1,200`. They were coerced to missing then and are now: every parsed value of
    # the column is what it was.
    text_cells = dict(zip(special[:8], ["abc", "tbc", "12 units", "pending", "unknown", "abc",
                                        "tbc", "-"]))
    na_cells, blank_cells = set(special[8:14]), set(special[14:])
    no_target = set(rng.sample(range(n), 40))
    blank_after = set(rng.sample(range(n - 1), 5))       # blank lines: not rows
    start = datetime.date(2019, 1, 1)
    rows = []
    for i, r in enumerate(base):
        spend = text_cells.get(i, "n/a" if i in na_cells else "" if i in blank_cells
                               else _f(rng.gauss(50, 10), 2))
        rows.append([
            _f(r["f1"]),
            "" if rng.random() < 0.05 else _f(r["f2"]),
            "" if rng.random() < 0.04 else r["seg"],
            "n/a" if rng.random() < 0.03 else _f(r["noise"][0]),
            spend, visits[i], "GB", 100001 + i,
            f"{rng.choice(OPENERS)} {rng.choice(CLOSERS)}",
            (start + datetime.timedelta(days=rng.randrange(1500))).isoformat(),
            "" if i in no_target else ("yes" if r["y"] else "no"),
            f"{(-1 if amounts.random() < 0.03 else 1) * amounts.lognormvariate(7.92, 1.2):,.2f}",
            f"{fees.uniform(1000, 9000) if i in large_fee else fees.uniform(20, 980):,.2f}",
        ])
    header = ["f1", "f2", "seg", "n1", "spend", "visits", "const", "record_id", "notes",
              "signup_date", "outcome", "revenue", "fee"]
    return header, rows, blank_after


def make_time_blocks(seed, stamps=1800, dayfirst=False, block=5, features=8):
    """The label is random per block of consecutive dates; the features identify
    the block (jointly, never one alone) and carry nothing else. Rows are written
    in shuffled order, so the tool has to sort by the time column itself.

    Measured, 30 seeds: with blocks of 20 dates and noisy features the holdout
    held about 20 blocks, honest skill ranged -0.40 to +0.37 (sd 0.21) and the
    shuffled-split fault only 0.74 to 0.95, because a tree splits inside the
    feature noise. Blocks of 5 dates and exact feature values give -0.17 to +0.27
    (sd 0.10) against 0.994 to 1.000.
    """
    rng = random.Random(seed)
    start = datetime.date(2015, 1, 1)
    rows = []
    for t in range(stamps):
        if t % block == 0:
            label = rng.choice(["low", "high"])
            centre = [rng.choice((-1.0, 0.0, 1.0)) for _ in range(features)]
        day = start + datetime.timedelta(days=t)
        text = day.strftime("%d/%m/%Y") if dayfirst else day.isoformat()
        for _ in range(2 if rng.random() < 0.22 else 1):     # some dates hold two rows
            rows.append([text] + [_f(c, 1) for c in centre] + [label])
    rng.shuffle(rows)
    return ["date"] + [f"b{i + 1}" for i in range(features)] + ["regime"], rows, ()


def make_random_walk(seed, n=1500):
    """A random walk on business days; the one feature is yesterday's level."""
    rng = random.Random(seed)
    day, level, rows = datetime.date(2018, 1, 1), 0.0, []
    while len(rows) < n:
        if day.weekday() < 5:
            new = level + rng.gauss(0, 1)
            rows.append([day.isoformat(), _f(level), _f(new)])
            level = float(_f(new))
        day += datetime.timedelta(days=1)
    rng.shuffle(rows)
    return ["date", "level_prev", "level"], rows, ()


def make_flat_tail(seed, n=1500, flat_from=0.65):
    """Daily sales that stop: the target is exactly zero from 65% of the way through
    the series to its end. One row per date, written in shuffled order.

    The holdout is the last quarter of the dates. Every one of them is inside the
    flat stretch, and so is the last training date, so the previous-value baseline
    predicts every holdout row exactly: its squared error on the holdout is 0, and
    skill, 1 - error / baseline error, has no value (D36). The training mean is
    about 17 and scores about 300; a model fitted on the earlier dates predicts
    about 20 on days when nothing was sold.
    """
    rng = random.Random(seed)
    start = datetime.date(2019, 1, 1)
    first_flat = round(flat_from * n)
    rows = []
    for t in range(n):
        footfall, promo, noise = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        sales = 0.0 if t >= first_flat else max(0.5, 20 + 6 * footfall - 3 * promo + 2 * noise)
        rows.append([(start + datetime.timedelta(days=t)).isoformat(), _f(footfall), _f(promo),
                     _f(sales)])
    rng.shuffle(rows)
    return ["date", "footfall", "promo", "sales"], rows, ()


def make_dup_noise(seed, n=750, columns=10):
    """Pure noise with every row present twice, in shuffled order (D49).

    Nothing predicts the target, so the right skill is about zero. But a quarter
    of the rows go to the holdout at random, so about three quarters of the
    holdout rows have their copy among the training rows, and a model that can
    recall a row scores on those: the third review measured skill 0.918 on such
    a table under the full profile, p = 0.001, against 0.009 without the copies.
    The tool must stop instead. Measured over 30 data seeds on the reference
    (docs/measurements/CP5): 263 to 305 of the 375 holdout rows have a copy,
    70% to 81%; the rule is more than 1% and at least 10 rows (D53). On every
    other dataset of this gate under the random scheme, and on the README's
    example table, the count is 0 on all 30 seeds, but for `time_blocks` run
    with no time column, where it is 494 to 500 of 500. The order of the rows
    comes from its own stream.
    """
    header, rows, blank_after = make_noise(seed, n=n, columns=columns, kind="clf")
    rows = rows + [list(row) for row in rows]
    random.Random(f"dup_noise.order.{seed}").shuffle(rows)
    return header, rows, blank_after


INT_STAMP_START = 1_700_000_000_000_000_000     # nanoseconds since 1970: November 2023
INT_STAMP_STEP = 100                            # nanoseconds between two rows


def make_int_stamps(seed, n=1500):
    """A random walk whose time column is whole numbers: nanoseconds since 1970 as
    64-bit integers, 100 nanoseconds apart. The one feature is the level before.

    Every timestamp is distinct and far above 2**53, where a 64-bit float holds
    only every 256th whole number: read as floats, these 1,500 instants are 587
    (D50; the third review, finding 3). The timestamps are then not unique, the
    previous-value baseline is gone, and a random walk is scored against the
    training mean, which is the outcome of F8 by another road. Read as the
    integers they are, this is `random_walk` again: both baselines, the previous
    value the one used, and skill about zero.
    """
    rng = random.Random(seed)
    level, rows = 0.0, []
    for k in range(n):
        new = level + rng.gauss(0, 1)
        rows.append([INT_STAMP_START + INT_STAMP_STEP * k, _f(level), _f(new)])
        level = float(_f(new))
    rng.shuffle(rows)
    return ["t", "level_prev", "level"], rows, ()


ENTITY_ROWS = 5                                 # rows of each entity in `entities`


def make_entities(seed, entities=300, per=ENTITY_ROWS, features=6):
    """Many rows for each entity, alike but for a little noise, and one label for
    the entity, drawn at random (D57).

    Nothing about one entity says anything of another, so the right skill is
    about zero. But the six measures identify the entity, and every row of an
    entity has its label: with a row of an entity on each side of the split a
    model scores by knowing the entity again. No two rows agree in every column
    (each value has its own noise), so the count of copies (D49) is zero here:
    the control is the entity column, `customer`, declared as `--group-col`.
    Rows are written in shuffled order.
    """
    rng = random.Random(seed)
    rows = []
    for e in range(entities):
        label = rng.choice(["no", "yes"])
        centre = [rng.gauss(0, 1) for _ in range(features)]
        for _ in range(per):
            rows.append([f"C{e + 1:04d}"] + [_f(c + rng.gauss(0, 0.05)) for c in centre]
                        + [label])
    rng.shuffle(rows)
    return ["customer"] + [f"m{i + 1}" for i in range(features)] + ["outcome"], rows, ()


def make_panel(seed, series=12, stamps=125):
    """Twelve random walks on the same business days, each at a level of its own;
    the one feature is the level the day before, of the same series (D57, D58).

    A panel: every date holds twelve rows. Against the training mean each
    series looks almost perfectly predictable, since a level resembles the one
    before (the real-data run measured 0.979 on five stocks). With the series
    declared as `--group-col`, each has its own previous value, the baseline is
    that, and skill is about zero. Rows are written in shuffled order.
    """
    rng = random.Random(seed)
    day, days = datetime.date(2021, 1, 4), []
    while len(days) < stamps:
        if day.weekday() < 5:
            days.append(day)
        day += datetime.timedelta(days=1)
    rows = []
    for s in range(series):
        level = float(_f(rng.gauss(0, 20)))
        for d in days:
            new = level + rng.gauss(0, 1)
            rows.append([d.isoformat(), f"S{s + 1:02d}", _f(level), _f(new)])
            level = float(_f(new))
    rng.shuffle(rows)
    return ["date", "series", "level_prev", "level"], rows, ()


BRANCHES = 16                   # four in each of the four regions


def make_few_valued(seed, n=2000):
    """Two columns of a few levels each, and a label that depends on neither (D62).

    A `region` of four levels and a `branch` of sixteen, each branch in one
    region: sixteen combinations, 125 rows of each or so, and nothing that
    predicts the label, so the right skill is about zero. Every holdout row has a
    training row like it, and the run stops unless the caller chooses. With
    `--duplicates group` the rows that agree in every feature are kept together,
    and a held-out branch has no row among the training rows. Were the sets
    formed with the target too (F12), a held-out set of one branch and one class
    would have only the other class of that branch in training: the model learns
    the opposite of every row it is then asked about, and skill is far below
    zero (the fifth review measured down to -0.85).

    The branch alone says which combination a row has, so a model can learn a
    combination exactly. With two columns that cross, a linear model softens the
    effect, and over 30 seeds the broken copy's best seed came within the good
    band (docs/measurements/CP7, the tables tried).
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        b = rng.randrange(BRANCHES)
        rows.append([REGIONS[b % len(REGIONS)], f"b{b + 1:02d}", rng.choice(["no", "yes"])])
    return ["region", "branch", "outcome"], rows, ()


DOMINANT_ROWS, SMALL_ENTITIES, SMALL_ROWS = 1490, 255, 2


def make_dominant_entity(seed, features=4):
    """One entity that holds three quarters of the rows, and 255 of two rows each (D64).

    2,000 rows: 1,490 of `C0000` and 510 of the others. The small entities hold
    just over a quarter, so a sound holdout exists: 250 of them, 500 rows. Taken
    in an order drawn from the seed until a quarter is held (F13), the large
    entity is drawn before the small ones have filled the quarter in 250 orders
    of 256, and the holdout is then three quarters of the table or more. The
    target and the measures are noise; no two rows agree.
    """
    rng = random.Random(seed)
    names = ["C0000"] * DOMINANT_ROWS
    for e in range(SMALL_ENTITIES):
        names += [f"C{e + 1:04d}"] * SMALL_ROWS
    rows = [[name] + [_f(rng.gauss(0, 1)) for _ in range(features)] + [_f(rng.gauss(0, 1))]
            for name in names]
    rng.shuffle(rows)
    return ["customer"] + [f"n{i + 1}" for i in range(features)] + ["amount"], rows, ()


def make_day_numbers(seed, days=600, per=3, block=5, features=4):
    """The label is random per block of five days, and the day is a whole number
    written YYYYMMDD: 20150101, 20150102, ... (D66; the fifth review, finding 4).

    Three rows a day, so the column is no identifier; the other columns are
    noise. Read as a number, the day places every row in its block: under a
    random split a tree learns the blocks, and the review measured skill 0.947
    with no warning. Read as the date it is, the column is excluded, the warning
    for a date column says so, and what is left predicts nothing.
    """
    rng = random.Random(seed)
    start = datetime.date(2015, 1, 1)
    rows = []
    for t in range(days):
        if t % block == 0:
            label = rng.choice(["low", "high"])
        day = start + datetime.timedelta(days=t)
        for _ in range(per):
            rows.append([int(day.strftime("%Y%m%d"))]
                        + [_f(rng.gauss(0, 1)) for _ in range(features)] + [label])
    rng.shuffle(rows)
    return ["day"] + [f"n{i + 1}" for i in range(features)] + ["regime"], rows, ()


SENTINEL_DAY, SENTINEL_SHARE = 99991231, 0.30


def make_day_sentinel(seed):
    """`day_numbers`, with the day of three rows in ten set to 99991231: an open-ended
    date, as a column of end dates holds for whatever has not ended (D69; the sixth
    review, finding 1).

    The rows to change come from their own stream. One value of the column is no
    date, and it sits in 540 of the 1,800 cells; the others are 600 days or a few
    fewer. Read by a rule that asks every value to be a date, or 95% of the cells,
    the column is a number again and places every row in its block of five days.
    """
    header, rows, blank_after = make_day_numbers(seed)
    chosen = random.Random(f"day_sentinel.open.{seed}").sample(
        range(len(rows)), round(SENTINEL_SHARE * len(rows)))
    for i in chosen:
        rows[i][0] = SENTINEL_DAY
    return header, rows, blank_after


def make_few_valued_leak(seed):
    """`few_valued`, with a column that copies the label: `status` is `closed` where
    the outcome is `yes` and `open` where it is `no` (D69; the sixth review, finding 2).

    With `--duplicates group` the rows that agree in region, branch and status are
    kept together: 32 sets, two for each branch. The leak screen then excludes
    `status`, and what is left is region and branch: the two sets of a branch
    agree in both, and where they fell on opposite sides a held-out set has only
    the other class of its branch among the training rows.
    """
    header, rows, blank_after = make_few_valued(seed)
    rows = [row[:-1] + ["closed" if row[-1] == "yes" else "open", row[-1]] for row in rows]
    return header[:-1] + ["status", header[-1]], rows, blank_after


LARGE_ENTITY_ROWS = 2500        # more than the fast profile's cap


def make_large_entity(seed, small=300, per=5, features=4):
    """One entity of 2,500 rows and 300 of five rows each: 4,000 rows (D70).

    The fast profile keeps at most 2,000 rows, in whole entities, so the large one
    can never be kept: left out, the run would describe the other 1,500 rows, with
    only a row count to say so. The full profile splits the table as it is. The
    target and the measures are noise; no two rows agree.
    """
    rng = random.Random(seed)
    names = ["C0000"] * LARGE_ENTITY_ROWS
    for e in range(small):
        names += [f"C{e + 1:04d}"] * per
    rows = [[name] + [_f(rng.gauss(0, 1)) for _ in range(features)] + [_f(rng.gauss(0, 1))]
            for name in names]
    rng.shuffle(rows)
    return ["customer"] + [f"n{i + 1}" for i in range(features)] + ["amount"], rows, ()


QUARTER_ENTITY_ROWS = 1200      # under the cap, and far more than a quarter of the rows


def make_quarter_entity(seed, small=300, per=5, features=4):
    """One entity of 1,200 rows and 300 of five rows each: 2,700 rows (D72).

    The large entity holds more than a quarter of the rows and fits under the fast
    profile's cap of 2,000. Taken in an order drawn from the seed, it is kept only
    when it is drawn before the small ones have filled the cap around it, and is
    otherwise left out with only a row count to say so: the outcome of F15 below
    the cap (measured: an entity of 40% to 57% of the rows was left out on 12 to 30
    of 30 seeds). An entity of a quarter or more is always kept: here the cap keeps
    it and 800 rows of the small ones, 2,000 rows in all. The target and the
    measures are noise; no two rows agree.
    """
    rng = random.Random(seed)
    names = ["C0000"] * QUARTER_ENTITY_ROWS
    for e in range(small):
        names += [f"C{e + 1:04d}"] * per
    rows = [[name] + [_f(rng.gauss(0, 1)) for _ in range(features)] + [_f(rng.gauss(0, 1))]
            for name in names]
    rng.shuffle(rows)
    return ["customer"] + [f"n{i + 1}" for i in range(features)] + ["amount"], rows, ()


def make_walk_repeated(seed):
    """`random_walk`, with one row written twice: 1,501 rows (D74).

    Which row, and where its second copy is written, come from a stream of their
    own. One date then holds two rows, so the timestamps are no longer unique.
    Until D74 the previous value was a baseline only while they were: this table
    was scored against the training mean alone, and a random walk looked almost
    perfectly predictable (measured on the reference as it was, 30 data seeds:
    skill 0.961 to 1.000). The previous value of a row is now the mean target of
    the timestamp before its own, so both baselines are scored, and nothing beats
    the previous value.
    """
    header, rows, blank_after = make_random_walk(seed)
    rng = random.Random(f"walk_repeated.row.{seed}")
    again = list(rows[rng.randrange(len(rows))])
    rows.insert(rng.randrange(len(rows) + 1), again)
    return header, rows, blank_after


COPY_SCALE, COPY_SHIFT = 1.07, 3.0


def make_walk_copy(seed):
    """`random_walk`, with a column that is the target on another scale: `level_scaled`
    is 1.07 x level + 3, exactly, written to six places (D74).

    Under time order the baseline is the previous value, which is strong on a walk,
    and a tree fitted on the earlier rows cannot follow a target that wanders
    beyond the range it was fitted on. Read with its tree alone, the copy does not
    reach the cut-off against that baseline, and it stays a feature (measured on
    the reference as it was: on 30 of 30 data seeds, skill 0.890 to 0.999). The
    screen now reads a numeric column with a robust line as well, and the copy is
    excluded: what is left is `random_walk`.
    """
    header, rows, blank_after = make_random_walk(seed)
    rows = [row[:-1] + [_f(COPY_SCALE * float(row[-1]) + COPY_SHIFT, 6), row[-1]]
            for row in rows]
    return header[:-1] + ["level_scaled", header[-1]], rows, blank_after


EXTREME_TARGET = "-999"         # one cell of the target, in a training row


def make_walk_copy_cell(seed, at=0.40):
    """`walk_copy`, with one cell of the target set to -999 (D74).

    The cell is on the date 40% of the way through: a training row, and one that a
    selection fold validates. `level_scaled` is still the level that was there, so
    the copy differs from the target in that one row. With every row scored, the
    squared error of that one row is nearly all of the screen's sum for the column,
    and that row and the one after it, whose previous value is the cell, are nearly
    all of the baseline's: the column's skill comes out at one half or less, and the
    copy stays a feature (measured on the reference as it was: on 30 of 30 data
    seeds). The screen now sets such a row aside, and a warning names the value.
    """
    header, rows, blank_after = make_walk_copy(seed)
    by_date = sorted(range(len(rows)), key=lambda i: rows[i][0])
    rows[by_date[round(at * len(rows))]][-1] = EXTREME_TARGET
    return header, rows, blank_after


LATE_CELL = "999999"            # one cell of the feature, in a holdout row


def make_walk_late_cell(seed, at=0.90):
    """`random_walk`, with one cell of `level_prev` set to 999999 (D74).

    The cell is on the date 90% of the way through: a holdout row. No training row
    holds a value like it, so the model is chosen and fitted as on `random_walk`, a
    line through yesterday's level, and it follows the line out to 999999: that one
    row carries all of the model's squared error on the holdout but a few parts in
    ten thousand million, and skill is about minus three thousand million (measured,
    30 data seeds: the linear model on every seed, share 1.0000, skill -3.4e9 to
    -2.4e9). The score is reported as measured; the result says which row rules it.
    """
    header, rows, blank_after = make_random_walk(seed)
    by_date = sorted(range(len(rows)), key=lambda i: rows[i][0])
    rows[by_date[round(at * len(rows))]][1] = LATE_CELL
    return header, rows, blank_after


def make_messy_shuffled(seed):
    """`messy`, with its rows in an order drawn from a stream of its own (D74).

    Nothing else differs: the same cells, the same 40 rows with no target, blank
    lines after the same positions. `record_id` runs from 100001 to 101540 in the
    order the rows were made; among the 1,500 rows with a target its values are all
    distinct but not consecutive, and after the shuffle they are in no order. By
    D19's clause alone it is then no identifier (measured on the reference as it
    was: a numeric feature on 30 of 30 data seeds). `visits`, 1,540 distinct whole
    numbers drawn from 1,000 to 99,999, must stay the measure it is.
    """
    header, rows, blank_after = make_messy(seed)
    random.Random(f"messy_shuffled.order.{seed}").shuffle(rows)
    return header, rows, blank_after


# ------------------------------------------- the ninth pass (D77, D78, D80, D81) --

def make_pair_together(seed):
    """`signal_reg`, with two columns that give the target only together (D77): `pair_a`
    is the target plus a noise of the target's own spread, `pair_b` is that noise, each
    written to six places, from a stream of their own.

    Neither column alone predicts the target well enough for the leak screen (`pair_a`
    explains about half of it, `pair_b` none), and no reading of single columns can see
    the two together. A line through both recovers the target, and the headline skill is
    1.000. Measured on the reference as it was (CP10, 30 data seeds): skill 1.000 on
    every seed and nothing said about either column. The headline now carries a
    `near_perfect_headline` warning that names both.
    """
    header, rows, blank_after = make_signal_reg(seed)
    rng = random.Random(f"pair_together.noise.{seed}")
    values = [float(row[-1]) for row in rows]
    centre = mean(values)
    spread = math.sqrt(mean([(v - centre) ** 2 for v in values]))
    made = []
    for row, value in zip(rows, values):
        noise = rng.gauss(0, spread)
        made.append(row[:-1] + [_f(value + noise, 6), _f(noise, 6), row[-1]])
    return header[:-1] + ["pair_a", "pair_b", header[-1]], made, blank_after


def make_signal_reg_copied(seed):
    """`signal_reg`, with `f1_scaled`: the feature `f1` on another scale, 2 x f1 + 3,
    exactly (D78 point 3, D80 point 4).

    The models receive the two as one column: imputed and scaled, they are the same
    numbers. Shuffled one at a time, each shows a part of what they carry together (the
    other is still there): on the reference's own prototype each showed about a quarter
    of the fall of `f1` alone. Shuffled together, as copies, they share one fall.
    """
    header, rows, blank_after = make_signal_reg(seed)
    made = [row[:-1] + [_f(2 * float(row[0]) + 3), row[-1]] for row in rows]
    return header[:-1] + ["f1_scaled", header[-1]], made, blank_after


CODED_BANDS = 30


def make_leak_reg_coded(seed):
    """`signal_reg`, with `amount_band`: the target cut into 30 bands of equal count,
    each named by a label drawn at random from a stream of its own (D77 point 3).

    Read by a tree on codes of its sorted labels, as the screen read a categorical
    column of a regression, the column is noise: measured on the reference as it was
    (CP10, 30 data seeds of this table), kept on 27 of 30, with headline skill 0.84 to
    0.99. Read by its levels, the mean target of each level fitted on a fold's training
    rows, it predicts the target at about 0.99 and is excluded as a suspected leak, on 30
    of 30, with a message that names `group_col`; F32 never names it.
    """
    header, rows, blank_after = make_signal_reg(seed)
    labels = [f"band_{k:02d}" for k in range(CODED_BANDS)]
    random.Random(f"leak_reg_coded.labels.{seed}").shuffle(labels)
    order = sorted(range(len(rows)), key=lambda i: (float(rows[i][-1]), i))
    band_of = {i: labels[rank * CODED_BANDS // len(rows)] for rank, i in enumerate(order)}
    made = [row[:-1] + [band_of[i], row[-1]] for i, row in enumerate(rows)]
    return header[:-1] + ["amount_band", header[-1]], made, blank_after


def make_noise_tied(seed):
    """`signal_reg`, with two columns of noise whose values repeat (D77 point 4): `score`, a
    whole number from 1 to 40, and `noise_rounded`, noise rounded to one decimal place,
    from a stream of their own.

    The order reading of D76 sorted rows of equal column value by the target, so across
    two neighbouring values the target nearly always fell once and rose everywhere
    else: such a column read as one the target follows, and was warned about. Rows of
    equal value are now never put in the target's order, and neither column is named.
    """
    header, rows, blank_after = make_signal_reg(seed)
    rng = random.Random(f"noise_tied.{seed}")
    made = [row[:-1] + [str(rng.randint(1, 40)), f"{rng.gauss(0, 1):.1f}", row[-1]]
            for row in rows]
    return header[:-1] + ["score", "noise_rounded", header[-1]], made, blank_after


SKEW_CELLS, SKEW_SIZE = 5, 20


def make_skewed_copy(seed, n=1500):
    """A regression whose target has a long right tail (log-normal, written to two
    places), two honest features, one of noise, and `amount_copy`: 1.07 x amount + 3,
    with five cells, drawn from a stream of their own, moved up by 20 times the target's
    spread (D77 point 5).

    The tail marks more than 1% of the training rows as far from the median, so none is
    set aside, and as D74 had it every row was then scored: the five moved cells were
    nearly all of the column's error, and the copy was warned about and kept (measured
    on the reference as it was, CP10, 30 data seeds: kept on 30 of 30). Rule 2 now
    leaves its rows unscored all the same and reads against the fold's training median
    too, and the copy is excluded.
    """
    rng = random.Random(seed)
    made = []
    for _ in range(n):
        f1, f2 = rng.gauss(0, 1), rng.gauss(0, 1)
        value = round(math.exp(0.6 * f1 - 0.4 * f2 + 0.7 * rng.gauss(0, 1)) * 100, 2)
        made.append((f1, f2, rng.gauss(0, 1), value))
    values = [v for *_, v in made]
    centre = mean(values)
    spread = math.sqrt(mean([(v - centre) ** 2 for v in values]))
    moved = set(random.Random(f"skewed_copy.cells.{seed}").sample(range(n), SKEW_CELLS))
    rows = []
    for i, (f1, f2, n1, value) in enumerate(made):
        copy = COPY_SCALE * value + COPY_SHIFT + (COPY_SCALE * SKEW_SIZE * spread
                                                   if i in moved else 0.0)
        rows.append([_f(f1), _f(f2), _f(n1), _f(copy, 6), f"{value:.2f}"])
    return ["f1", "f2", "n1", "amount_copy", "amount"], rows, ()


LAST_STAMP_SHARE = 0.6


def make_last_stamp(seed, n=1000, stamps=200):
    """Time order, with 60% of the rows on the last date (D77 point 6): 400 rows over 200
    earlier dates, each date held at least once, and 600 on the date after them. Noise.

    The holdout is the latest whole timestamps that make a quarter, and here the last
    date alone is three fifths of the rows: the models learn from 400 rows and are
    measured on 600. A `holdout_far_above_quarter` warning says so.
    """
    rng = random.Random(seed)
    late = round(LAST_STAMP_SHARE * n)
    days = list(range(stamps)) + [rng.randrange(stamps) for _ in range(n - late - stamps)]
    days += [stamps] * late
    start = datetime.date(2019, 1, 1)
    rows = [[(start + datetime.timedelta(days=d)).isoformat()]
            + [_f(rng.gauss(0, 1)) for _ in range(3)] for d in days]
    rng.shuffle(rows)
    return ["date", "n1", "n2", "amount"], rows, ()


# ------------------------------------------------- the tenth pass (D85, D88) --
# A target `region` of three classes written as text. Their sorted order, east, north,
# west, is neither the order in which they first appear nor the order of their sizes,
# so a build that numbers the classes in any other order shows it.
MULTI_SHARES = {"north": 60, "east": 30, "west": 10}
MULTI_MEANS = {"north": (0.0, 0.0), "east": (1.2, 0.0), "west": (0.0, 2.5)}
MULTI_CLASSES = sorted(MULTI_SHARES)                    # east, north, west
NOISE_CLASSES = ("east", "north", "south", "west")
REGION_CODES = {"north": 2, "east": 7, "west": 4}       # an exact copy of the class
AREAS = ["k1", "k2", "k3", "k4"]                        # an irrelevant column of four levels
RARE_CLASS_ROWS = 6                                     # below the class floor of 10
LATE_DAYS, LATE_WEST_UNTIL, LATE_WEST_SHARE = 1000, 600, 0.1


def _multi_row(rng, cls):
    """`f1` and `f2` set the classes apart: west furthest, on `f2`; east on `f1`. The
    other columns are those `signal_clf` carries, of the same kinds, and here all are
    irrelevant: a category of four levels, three numbers and a category of four more."""
    mu1, mu2 = MULTI_MEANS[cls]
    return ([_f(rng.gauss(mu1, 1)), _f(rng.gauss(mu2, 1)), rng.choice("ABCD")]
            + [_f(rng.gauss(0, 1)) for _ in range(3)] + [rng.choice(AREAS)])


MULTI_HEADER = ["f1", "f2", "seg", "n1", "n2", "n3", "area"]


def make_signal_multi(seed, n=1500, leak=False, west_rows=None):
    """Three classes, north 60%, east 30% and west 10%, told apart by `f1` and `f2`
    (D85, D88). Measured on the reference (CP11, 30 data seeds): `west` has the highest
    class score on 30 of 30, and the headline skill is far from zero.

    `west_rows` fixes the number of rows of west, at positions drawn from the seed; the
    other rows are north or east, 2 to 1. With `leak` three columns follow the others:
    `region_code`, a whole number for each class (an exact copy); `west_flag`, 1 for the
    rows of west, else 0; and `refund_amount`, a number different in each row, filled in
    for the rows of west only, so that step 5 keeps it as a numeric feature and the leak
    screen is what removes it, as with `settlement_amount` in `leak`.
    """
    rng = random.Random(seed)
    header = MULTI_HEADER + (["region_code", "west_flag", "refund_amount"] if leak else [])
    west_at = set(rng.sample(range(n), west_rows)) if west_rows is not None else set()
    names, weights = list(MULTI_SHARES), list(MULTI_SHARES.values())
    rows, refunds = [], set()
    for i in range(n):
        if west_rows is None:
            cls = rng.choices(names, weights)[0]
        else:
            cls = "west" if i in west_at else rng.choices(["north", "east"], [2, 1])[0]
        row = _multi_row(rng, cls)
        if leak:
            refund = ""
            while cls == "west" and (not refund or refund in refunds):
                refund = _f(rng.uniform(20, 5000), 2)
            refunds.add(refund)
            row += [str(REGION_CODES[cls]), "1" if cls == "west" else "0", refund]
        rows.append(row + [cls])
    return header + ["region"], rows, ()


def make_late_class(seed, days=LATE_DAYS):
    """One row a day for 1,000 consecutive days, and a class that stops (D85, D88).

    East and north throughout, 2 to 1, told apart by `f1` as in `signal_multi`; in the
    first 600 days each row is west with probability 0.1, and after them never. The
    holdout is the latest quarter of the days, which holds no row of west: there is no
    honest score of three classes to give, and the run must stop with `class_missing`.
    Rows are written in shuffled order, so the tool has to sort by the time column.
    """
    rng = random.Random(seed)
    start = datetime.date(2020, 1, 1)
    rows = []
    for d in range(days):
        if d < LATE_WEST_UNTIL and rng.random() < LATE_WEST_SHARE:
            cls = "west"
        else:
            cls = rng.choices(["east", "north"], [2, 1])[0]
        rows.append([(start + datetime.timedelta(days=d)).isoformat()] + _multi_row(rng, cls)
                    + [cls])
    rng.shuffle(rows)
    return ["date"] + MULTI_HEADER + ["region"], rows, ()


# --------------------------------------------- the eleventh pass (CP12, D90) --
# A caller's override of column roles: `roles` / `--role COLUMN=ROLE`. Four datasets of
# 1,200 rows each, added last so that no seed of an older dataset moves.
ROLES_ROWS = 1200
ROLES_BATCH_DAYS = 400          # distinct days of `batch`, each on three rows
ROLES_BATCH_START = datetime.date(2021, 3, 1)


def make_roles_signal(seed, n=ROLES_ROWS, drop=None):
    """A regression: `amount` = 2 x `f1` + N(0, 1); `f2` to `f5` are N(0, 1) noise and
    `f1` is N(0, 1). `f1` alone explains four fifths of the variance, below the
    screen's cut-offs, so nothing is excluded by the screen.

    With `drop` the column of that name is left out and nothing else changes: the
    same rows, the same values, drawn from the same seed (`roles_signal_dropped`)."""
    rng = random.Random(seed)
    header = ["f1", "f2", "f3", "f4", "f5", "amount"]
    rows = []
    for _ in range(n):
        f = [rng.gauss(0, 1) for _ in range(5)]
        rows.append([_f(v) for v in f] + [_f(2.0 * f[0] + rng.gauss(0, 1))])
    if drop is not None:
        at_ = header.index(drop)
        header = header[:at_] + header[at_ + 1:]
        rows = [row[:at_] + row[at_ + 1:] for row in rows]
    return header, rows, ()


def make_roles_leak(seed, n=ROLES_ROWS):
    """A regression: `amount` = 1.5 x `f1` + N(0, 1), with `f1`, `f2` and `f3` N(0, 1)
    (`f2` and `f3` noise). `copy_a` = 3 x amount + 1 and `copy_b` = -2 x amount + 5,
    each computed from the target as written, so each is an exact copy of it up to a
    straight line: the screen's rule 2 excludes both unless the caller keeps one."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        f = [rng.gauss(0, 1) for _ in range(3)]
        amount = _f(1.5 * f[0] + rng.gauss(0, 1))
        y = float(amount)
        rows.append([_f(v) for v in f] + [_f(3 * y + 1), _f(-2 * y + 5), amount])
    return ["f1", "f2", "f3", "copy_a", "copy_b", "amount"], rows, ()


def make_roles_codes(seed, n=ROLES_ROWS):
    """A classification of two classes, `outcome` yes or no, drawn from a logistic of
    1.6 x `f1`; `f2` is noise. Three columns the rules of step 5 exclude:

    - `batch`, whole numbers that read as dates written YYYYMMDD: 400 consecutive days
      from 2021-03-01, each on exactly three rows, the rows shuffled apart from the
      target (rule 2a; not rule 8b: a third of the values are distinct);
    - `row_id`, 1 to 1,200 in file order (rule 8b);
    - `opened`, a date written as ISO 8601 text, drawn for each row from two years
      (rule 4), which no override can bring in.
    """
    rng = random.Random(seed)
    days = [int((ROLES_BATCH_START + datetime.timedelta(days=d)).strftime("%Y%m%d"))
            for d in range(ROLES_BATCH_DAYS)]
    batch = [days[i // 3] for i in range(n)]
    rng.shuffle(batch)
    rows = []
    for i in range(n):
        f1, f2 = rng.gauss(0, 1), rng.gauss(0, 1)
        y = "yes" if rng.random() < 1 / (1 + math.exp(-1.6 * f1)) else "no"
        opened = datetime.date(2019, 1, 1) + datetime.timedelta(days=rng.randrange(730))
        rows.append([_f(f1), _f(f2), str(batch[i]), str(i + 1), opened.isoformat(), y])
    return ["f1", "f2", "batch", "row_id", "opened", "outcome"], rows, ()


def make_roles_dup_noise(seed, n=600):
    """CP12 11.5 (D91): 600 rows of noise, `n1` to `n3` N(0, 1) and `outcome` yes or no
    drawn apart from them, each written twice: 1,200 rows in shuffled order, and
    `row_id`, which counts 1 to 1,200 in file order. With `row_id` excluded (no --role)
    the copies rule stops the run. Forced in, `row_id` tells the two writings of a row
    apart, the count of step 8a is 0 and the run finishes: one copies_rule_bypassed
    warning must say so (11.1, the owner's ruling)."""
    rng = random.Random(seed)
    base = [[_f(rng.gauss(0, 1)) for _ in range(3)] + ["yes" if rng.random() < 0.5 else "no"]
            for _ in range(n)]
    rows = [list(row) for row in base for _ in range(2)]
    rng.shuffle(rows)
    return ["n1", "n2", "n3", "row_id", "outcome"], \
        [row[:3] + [str(i + 1)] + row[3:] for i, row in enumerate(rows)], ()


MODELS_ROWS = 1200
RINGS_ROWS = 1500
RING_INNER, RING_OUTER = 0.8, 1.6     # the ring: 0.8 < sqrt(x1**2 + x2**2) < 1.6
RING_FLIPS = 0.05                      # the share of labels drawn at random
NETWORK_NOISE_ROWS = 1500
NOISE_TARGET_MEAN, NOISE_TARGET_SPREAD = 1000.0, 250.0


def make_models_signal(seed, n=MODELS_ROWS):
    """CP13 section 7: a classification of two classes, `outcome` yes or no, drawn from a
    logistic of 1.2 x `f1` - 0.8 x `f2`; `n1` and `n2` are noise. Every column N(0, 1).
    Plain linear signal, far below either cut-off of the leak screen."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        f1, f2, n1, n2 = (rng.gauss(0, 1) for _ in range(4))
        y = "yes" if rng.random() < 1 / (1 + math.exp(-(1.2 * f1 - 0.8 * f2))) else "no"
        rows.append([_f(f1), _f(f2), _f(n1), _f(n2), y])
    return ["f1", "f2", "n1", "n2", "outcome"], rows, ()


def make_network_rings(seed, n=RINGS_ROWS):
    """CP13 section 7: a classification of two classes that no straight line separates.
    `x1`, `x2`, `n1` and `n2` are N(0, 1); `inside` is yes when the point (x1, x2) lies in
    the ring 0.8 < r < 1.6 (about 45% of the rows), and for 5% of the rows, drawn at
    random, the label is turned over. A linear model has no skill; a network learns the
    ring (docs/measurements/CP13, the ring the owner's ruling was measured on)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x1, x2, n1, n2 = (rng.gauss(0, 1) for _ in range(4))
        inside = RING_INNER < math.hypot(x1, x2) < RING_OUTER
        if rng.random() < RING_FLIPS:
            inside = not inside
        rows.append([_f(x1), _f(x2), _f(n1), _f(n2), "yes" if inside else "no"])
    return ["x1", "x2", "n1", "n2", "inside"], rows, ()


def make_network_noise(seed, n=NETWORK_NOISE_ROWS):
    """CP13 section 7: a regression with no signal. `n1` to `n6` are N(0, 1); `amount` is
    1,000 + 250 x N(0, 1), drawn apart from them: a target far from the scale of the
    standardised one the network is fitted on."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        noise = [rng.gauss(0, 1) for _ in range(6)]
        amount = NOISE_TARGET_MEAN + NOISE_TARGET_SPREAD * rng.gauss(0, 1)
        rows.append([_f(v) for v in noise] + [_f(amount)])
    return [f"n{i}" for i in range(1, 7)] + ["amount"], rows, ()


RARE_ROWS = 3000
# P(yes) = 0.25 x logistic(4 (r - 1.7)) x logistic(4 (2.8 - r)), r = hypot(x1, x2)
RARE_CEILING, RARE_SLOPE, RARE_INNER, RARE_OUTER = 0.25, 4.0, 1.7, 2.8


def make_network_rare(seed, n=RARE_ROWS):
    """CP13 section 7 (D93): a classification with a rare class and a real signal. `x1`,
    `x2`, `n1` and `n2` are N(0, 1); `rare` is yes with probability 0.25 x logistic(4 (r -
    1.7)) x logistic(4 (2.8 - r)), r the distance of (x1, x2) from the origin: about one
    row in seventeen, on a band of the rim.

    Built by measurement (scratch d93, three constructions before it). The probability
    stays under 0.25, so no row is more likely than not to be of the rare class: the share
    of inner rows classed rightly stands at the majority's share from the first pass, and
    a stopping rule that reads it keeps the weights of that pass. No straight line carries
    the signal, so a first pass has not learned it. The band is cut off outside: on an open
    rim (0.2 x logistic(4 (r - 1.8))) a fit came to put one lone far-out row above one half
    after a dozen passes, which raised accuracy by one row and let the accuracy rule move on
    to trained weights, on 2 seeds of 30. Cutting the band off did not cure that in the
    tool: this construction too has the accuracy rule inside the band on 2 seeds of 30 (the
    comment at `BANDS` has the numbers), and on the gate's own seed far below it. A linear
    signal of the same rarity gave no gap.
    The log loss moves whenever the probabilities do, and a fit that stops on it learns the
    band."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x1, x2, n1, n2 = (rng.gauss(0, 1) for _ in range(4))
        r = math.hypot(x1, x2)
        p = RARE_CEILING / (1 + math.exp(-RARE_SLOPE * (r - RARE_INNER))) \
            / (1 + math.exp(-RARE_SLOPE * (RARE_OUTER - r)))
        rows.append([_f(x1), _f(x2), _f(n1), _f(n2), "yes" if rng.random() < p else "no"])
    return ["x1", "x2", "n1", "n2", "rare"], rows, ()


PARAMS_NOISE_ROWS, SVM_CURVE_ROWS = 480, 1200
CURVE_TARGET_MEAN, CURVE_TARGET_SPREAD, CURVE_NOISE = 1000.0, 250.0, 0.4


def make_params_noise(seed, n=PARAMS_NOISE_ROWS):
    """CP17: a classification of two classes drawn apart from the six columns, `n1` to `n6`,
    each N(0, 1). Few rows, so that of sixty settings of the tree the one that does best on
    the 120 holdout rows is one in sixty by chance, and seldom the one the folds choose."""
    rng = random.Random(seed)
    rows = [[_f(rng.gauss(0, 1)) for _ in range(6)] + ["yes" if rng.random() < 0.5 else "no"]
            for _ in range(n)]
    return [f"n{i}" for i in range(1, 7)] + ["outcome"], rows, ()


def make_svm_curve(seed, n=SVM_CURVE_ROWS):
    """CP17: a regression no straight line follows. `x1`, `x2`, `n1` and `n2` are N(0, 1);
    `amount` is 1,000 + 250 x (0.65 a + 0.65 b + 0.4 noise), where a is cos(2 `x1`) and b is
    |`x2`|, each less its mean and over its deviation. Both are even, so a straight line
    has nothing to hold on to, and the target is far from the scale of the standardised one
    the svm is fitted on."""
    rng = random.Random(seed)
    cos_mean = math.exp(-2)
    cos_sd = math.sqrt((1 + math.exp(-8)) / 2 - cos_mean ** 2)
    abs_mean = math.sqrt(2 / math.pi)
    abs_sd = math.sqrt(1 - abs_mean ** 2)
    rows = []
    for _ in range(n):
        x1, x2, n1, n2, noise = (rng.gauss(0, 1) for _ in range(5))
        curve = 0.65 * (math.cos(2 * x1) - cos_mean) / cos_sd \
            + 0.65 * (abs(x2) - abs_mean) / abs_sd
        amount = CURVE_TARGET_MEAN + CURVE_TARGET_SPREAD * (curve + CURVE_NOISE * noise)
        rows.append([_f(x1), _f(x2), _f(n1), _f(n2), _f(amount)])
    return ["x1", "x2", "n1", "n2", "amount"], rows, ()


# name -> (builder, target column). Seeds are SEED + position.
DATASETS = {
    "signal_clf": (lambda s: make_signal_clf(s), "outcome"),
    "signal_reg": (lambda s: make_signal_reg(s), "amount"),
    "noise_clf": (lambda s: make_noise(s, kind="clf"), "outcome"),
    "noise_reg": (lambda s: make_noise(s, kind="reg"), "amount"),
    "imbalanced": (lambda s: make_noise(s, n=2600, columns=6, share=0.05, region=True),
                   "outcome"),
    "leak": (lambda s: make_signal_clf(s, leak=True), "outcome"),
    "leak_reg": (lambda s: make_signal_reg(s, leak=True), "amount"),
    "binary_numeric": (lambda s: make_signal_clf(s, numeric_target=True), "outcome"),
    "ambiguous_target": (lambda s: make_ambiguous(s), "rating"),
    "messy": (lambda s: make_messy(s), "outcome"),
    "time_blocks": (lambda s: make_time_blocks(s), "regime"),
    "time_dayfirst": (lambda s: make_time_blocks(s, dayfirst=True), "regime"),
    "random_walk": (lambda s: make_random_walk(s), "level"),
    # Small tables for the full profile, which fits 18 configurations x 6 times.
    "noise_small": (lambda s: make_noise(s, n=400, columns=10, kind="clf"), "outcome"),
    "signal_clf_small": (lambda s: make_signal_clf(s, n=500), "outcome"),
    "signal_reg_small": (lambda s: make_signal_reg(s, n=500), "amount"),
    # Added last, so that the seed of every dataset above stays what it was.
    "near_leak": (lambda s: make_near_leak(s), "outcome"),
    "long_rows": (lambda s: make_long_rows(s), "outcome"),
    "flat_tail": (lambda s: make_flat_tail(s), "sales"),
    # Added last again (CP5), for the same reason.
    "dup_noise": (lambda s: make_dup_noise(s), "outcome"),
    "int_stamps": (lambda s: make_int_stamps(s), "level"),
    # Added last again (CP6), for the same reason.
    "entities": (lambda s: make_entities(s), "outcome"),
    "panel": (lambda s: make_panel(s), "level"),
    # Added last again (CP7), for the same reason.
    "few_valued": (lambda s: make_few_valued(s), "outcome"),
    "dominant_entity": (lambda s: make_dominant_entity(s), "amount"),
    "day_numbers": (lambda s: make_day_numbers(s), "regime"),
    # Added last again (CP8), for the same reason.
    "day_sentinel": (lambda s: make_day_sentinel(s), "regime"),
    "few_valued_leak": (lambda s: make_few_valued_leak(s), "outcome"),
    "large_entity": (lambda s: make_large_entity(s), "amount"),
    "quarter_entity": (lambda s: make_quarter_entity(s), "amount"),
    # Added last again (CP9), for the same reason.
    "walk_repeated": (lambda s: make_walk_repeated(s), "level"),
    "walk_copy": (lambda s: make_walk_copy(s), "level"),
    "walk_copy_cell": (lambda s: make_walk_copy_cell(s), "level"),
    "walk_late_cell": (lambda s: make_walk_late_cell(s), "level"),
    "messy_shuffled": (lambda s: make_messy_shuffled(s), "outcome"),
    # Added with the ninth pass (D77, D78, D80, D81), last, so no seed above moves.
    "pair_together": (lambda s: make_pair_together(s), "amount"),
    "signal_reg_copied": (lambda s: make_signal_reg_copied(s), "amount"),
    "leak_reg_coded": (lambda s: make_leak_reg_coded(s), "amount"),
    "noise_tied": (lambda s: make_noise_tied(s), "amount"),
    "skewed_copy": (lambda s: make_skewed_copy(s), "amount"),
    "last_stamp": (lambda s: make_last_stamp(s), "amount"),
    # Added with the tenth pass (D85, D88), last, so no seed above moves.
    "signal_multi": (lambda s: make_signal_multi(s), "region"),
    "noise_multi": (lambda s: make_noise(s, classes=NOISE_CLASSES), "region"),
    "rare_class": (lambda s: make_signal_multi(s, n=600, west_rows=RARE_CLASS_ROWS), "region"),
    "leak_multi": (lambda s: make_signal_multi(s, leak=True), "region"),
    "late_class": (lambda s: make_late_class(s), "region"),
    # Added with the eleventh pass (CP12, D90), last, so no seed above moves.
    "roles_signal": (lambda s: make_roles_signal(s), "amount"),
    # The same table without `f1`: drawn from the seed of `roles_signal`, the entry just
    # above, so its rows and values are those of `roles_signal` exactly.
    "roles_signal_dropped": (lambda s: make_roles_signal(s - 1, drop="f1"), "amount"),
    "roles_leak": (lambda s: make_roles_leak(s), "amount"),
    "roles_codes": (lambda s: make_roles_codes(s), "outcome"),
    # Added with the review of the eleventh pass (CP12 section 11, D91), last.
    "roles_dup_noise": (lambda s: make_roles_dup_noise(s), "outcome"),
    # Added with the twelfth pass (CP13, D67, D75, D92), last, so no seed above moves.
    "models_signal": (lambda s: make_models_signal(s), "outcome"),
    "network_rings": (lambda s: make_network_rings(s), "inside"),
    "network_noise": (lambda s: make_network_noise(s), "amount"),
    # Added with the review of the twelfth pass (CP13 section 10, D93), last.
    "network_rare": (lambda s: make_network_rare(s), "rare"),
    # Added with the fifteenth pass (CP17, D108 to D112), last, so no seed above moves.
    "params_noise": (lambda s: make_params_noise(s), "outcome"),
    "svm_curve": (lambda s: make_svm_curve(s), "amount"),
}


def dataset_seed(name, base=SEED):
    return base + list(DATASETS).index(name)


def dataset_text(name, base=SEED):
    header, rows, blank_after = DATASETS[name][0](dataset_seed(name, base))
    lines = [",".join(header)]
    for i, row in enumerate(rows):
        lines.append(",".join(_quote(cell) for cell in row))
        if i in blank_after:
            lines.append("")
    return "\n".join(lines) + "\n"


def _quote(cell):
    text = str(cell)
    return '"' + text.replace('"', '""') + '"' if any(c in text for c in ',"\n') else text


_GATE_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def write_dataset(name, folder, base=SEED):
    """Make sure one dataset is on disk, byte for byte. Returns the path.

    Generating all of them costs about 1.5 seconds, so a stamp beside each file
    records the gate source and the file's hash; a file that still matches its
    stamp is left alone, and anything else is regenerated.
    """
    path = Path(folder) / f"{name}.csv"
    stamp = path.with_suffix(".stamp")
    key = f"{_GATE_SOURCE}:{base}:"
    if path.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == \
            key + hashlib.sha256(path.read_bytes()).hexdigest():
        return path
    data = dataset_text(name, base).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(f".{os.getpid()}.tmp")
    scratch.write_bytes(data)
    os.replace(scratch, path)
    stamp.write_text(key + hashlib.sha256(data).hexdigest(), encoding="utf-8")
    return path


# ------------------------------------------------ the judge's own arithmetic --

def read_source(path):
    """Header and rows of a CSV as the gate counts them: blank lines are not rows."""
    with open(path, newline="", encoding="utf-8") as fh:
        table = [row for row in csv.reader(fh) if row]
    return table[0], table[1:]


def is_missing(cell):
    return cell.strip() in MISSING_TOKENS


def auc(labels, scores):
    """ROC AUC from ranks, ties sharing their average rank."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        raise CheckFailed("the holdout in predictions.csv holds a single class, so ROC AUC "
                          "cannot be recomputed")
    return (sum(r for r, y in zip(ranks, labels) if y) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def mse(truth, guess):
    return math.fsum((t - g) ** 2 for t, g in zip(truth, guess)) / len(truth)


def mean(values):
    return math.fsum(values) / len(values)


def cube_root_up(n):
    length = 1
    while length ** 3 < n:
        length += 1
    return length


def close(a, b, tolerance=1e-9):
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


def same_cell(a, b):
    """A value in predictions.csv against the source cell it must equal."""
    a, b = str(a).strip(), str(b).strip()
    if a == b:
        return True
    try:
        return close(float(a), float(b), 1e-12)
    except ValueError:
        return False


def expected_time_split(stamps, gap=0, cap=FAST_CAP):
    """Which rows the time-ordered scheme must use (spec.md, steps 6 and 7).

    `stamps` maps row position -> sortable time value, usable rows only.
    """
    by_stamp = {}
    for row, stamp in stamps.items():
        by_stamp.setdefault(stamp, []).append(row)
    order = sorted(by_stamp)
    first, kept = len(order), 0
    while first > 0 and kept + len(by_stamp[order[first - 1]]) <= cap:
        first -= 1
        kept += len(by_stamp[order[first]])
    order = order[first:]                       # the most recent whole timestamps
    h, held = len(order), 0
    while h > 0 and 4 * held < kept:            # the latest holding at least 25%
        h -= 1
        held += len(by_stamp[order[h]])
    rows_of = lambda part: {r for s in part for r in by_stamp[s]}  # noqa: E731
    return {
        "capped": len(stamps) - kept,
        "holdout": rows_of(order[h:]), "gap": rows_of(order[h - gap:h]),
        "training": rows_of(order[:h - gap]),
        "holdout_start": order[h], "train_end": order[h - gap - 1],
        "holdout_stamps": len(order) - h,
    }


# ------------------------------------------------------------ tool runs --

API_SCRIPT = r'''
import json, sys
import pandas as pd
import predictable_professor

def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value

data, target, out = sys.argv[1:4]
result = predictable_professor.profile(data, target=target, profile="fast", seed=0, out_dir=out, n_jobs=1,
                             time_col=False, group_col=False)
result.to_json(out + "/via_to_json.json")
frames = {}
for name in ("rows", "columns", "models", "warnings", "predictions"):
    frame = getattr(result, name)
    if not isinstance(frame, pd.DataFrame):
        raise SystemExit("ProfileResult.%s is %s, not a pandas DataFrame"
                         % (name, type(frame).__name__))
    frames[name] = plain(frame.to_dict(orient="records"))
print("@@RESULT@@" + json.dumps({"frames": frames, "headline": plain(dict(result.headline)),
                                 "to_dict": plain(result.to_dict())}))
'''

# Every call says two things, and the tool assumes neither (D63): whether the rows are
# ordered in time (`--time-col COLUMN` or `--no-time-order`) and whether rows belong
# together (`--group-col COLUMN` or `--no-entities`). So every run below says both,
# but for the three that are about a statement left unsaid. Nothing else about a run
# that existed before D63 changed.
NO_TIME, NO_ENTITIES = ["--no-time-order"], ["--no-entities"]
NEITHER = NO_TIME + NO_ENTITIES

# run name -> dataset, extra command-line arguments, profile, n_jobs
RUNS = {
    "signal_clf": ("signal_clf", NEITHER, "fast", 1),
    "signal_reg": ("signal_reg", NEITHER, "fast", 1),
    "noise_clf": ("noise_clf", NEITHER, "fast", 1),
    "noise_reg": ("noise_reg", NEITHER, "fast", 1),
    "imbalanced": ("imbalanced", NEITHER, "fast", 1),
    "leak": ("leak", NEITHER, "fast", 1),
    "leak_reg": ("leak_reg", NEITHER, "fast", 1),
    "near_leak": ("near_leak", NEITHER, "fast", 1),
    "binary_numeric": ("binary_numeric", NEITHER, "fast", 1),
    "ambiguous_target": ("ambiguous_target", NEITHER, "fast", 1),
    # `messy` has a column of dates, `signup_date`, and its rows have no order in
    # time: the run says so (D58). Nothing else about it changes.
    "messy": ("messy", NEITHER, "fast", 1),
    "long_rows": ("long_rows", NEITHER, "fast", 1),
    "dup_noise": ("dup_noise", NEITHER, "fast", 1),
    "time_blocks": ("time_blocks", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "time_blocks_gap": ("time_blocks", ["--time-col", "date", "--gap", "3"] + NO_ENTITIES,
                        "fast", 1),
    # With `date` excluded, the rows of one block of dates differ in nothing the
    # models see, so every holdout row has a copy among the training rows (500 of
    # 500 at the gate seed). The run is about the warning for an undeclared date
    # column, so it says the copies are meant: `--duplicates keep` (D49, D53). Since
    # D58 the warning is reached only when the caller has said that the rows have no
    # time order: `--no-time-order`.
    "time_blocks_undeclared": ("time_blocks", ["--duplicates", "keep"] + NEITHER, "fast", 1),
    # The same table and nothing said about time order: the run must stop (D58).
    # `--duplicates keep`, so that the copies rule is not what stops it: without
    # the stop this run finishes, under a random split, at skill near 1. It says
    # that there are no entities, so that time order is the one thing left unsaid.
    "time_blocks_unstated": ("time_blocks", ["--duplicates", "keep"] + NO_ENTITIES, "fast", 1),
    "time_dayfirst": ("time_dayfirst", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "random_walk": ("random_walk", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "int_stamps": ("int_stamps", ["--time-col", "t"] + NO_ENTITIES, "fast", 1),
    "flat_tail": ("flat_tail", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "entities": ("entities", ["--group-col", "customer"] + NO_TIME, "fast", 1),
    "panel": ("panel", ["--time-col", "date", "--group-col", "series"], "fast", 1),
    "api_signal_clf": ("signal_clf", "api", "fast", 1),
    "full_noise_small": ("noise_small", NEITHER, "full", 1),
    "full_signal_clf_j1": ("signal_clf_small", NEITHER, "full", 1),
    "full_signal_clf_j4": ("signal_clf_small", NEITHER, "full", 4),
    "full_signal_reg_j1": ("signal_reg_small", NEITHER, "full", 1),
    "full_signal_reg_j4": ("signal_reg_small", NEITHER, "full", 4),
    # Added with the sixth pass (D62 to D66), last, so the order above stays.
    # Nothing said at all, on a table that holds no date: the run must stop and ask
    # for both. Before D63 it went ahead under a random split.
    "unsaid_both": ("signal_clf", [], "fast", 1),
    # A time column, one series with unique timestamps, and nothing said about
    # entities: the run must stop. Before D63 only a persistent panel was asked.
    "unsaid_entities": ("random_walk", ["--time-col", "date"], "fast", 1),
    "few_valued": ("few_valued", ["--duplicates", "group"] + NEITHER, "fast", 1),
    "dominant_entity": ("dominant_entity", ["--group-col", "customer"] + NO_TIME, "fast", 1),
    "day_numbers": ("day_numbers", NEITHER, "fast", 1),
    # Added with the seventh pass (D69, D70), last, so the order above stays.
    "day_sentinel": ("day_sentinel", NEITHER, "fast", 1),
    "few_valued_leak": ("few_valued_leak", ["--duplicates", "group"] + NEITHER, "fast", 1),
    "large_entity": ("large_entity", ["--group-col", "customer"] + NO_TIME, "fast", 1),
    "quarter_entity": ("quarter_entity", ["--group-col", "customer"] + NO_TIME, "fast", 1),
    # Added with the eighth pass (D73, D74, D76), last, so the order above stays.
    "walk_repeated": ("walk_repeated", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "walk_copy": ("walk_copy", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "walk_copy_cell": ("walk_copy_cell", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "walk_late_cell": ("walk_late_cell", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    "messy_shuffled": ("messy_shuffled", NEITHER, "fast", 1),
    # Added with the ninth pass (D77, D78, D80, D81), last, so the order above stays.
    "pair_together": ("pair_together", NEITHER, "fast", 1),
    "signal_reg_copied": ("signal_reg_copied", NEITHER, "fast", 1),
    "leak_reg_coded": ("leak_reg_coded", NEITHER, "fast", 1),
    "noise_tied": ("noise_tied", NEITHER, "fast", 1),
    "skewed_copy": ("skewed_copy", NEITHER, "fast", 1),
    "last_stamp": ("last_stamp", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    # Added with the tenth pass (D85, D88), last, so the order above stays.
    "signal_multi": ("signal_multi", NEITHER, "fast", 1),
    "noise_multi": ("noise_multi", NEITHER, "fast", 1),
    "rare_class": ("rare_class", NEITHER, "fast", 1),
    "leak_multi": ("leak_multi", NEITHER, "fast", 1),
    "late_class": ("late_class", ["--time-col", "date"] + NO_ENTITIES, "fast", 1),
    # Added with the eleventh pass (CP12, D90), last, so the order above stays.
    "roles_excluded": ("roles_signal", ["--role", "f1=excluded"] + NEITHER, "fast", 1),
    "roles_dropped": ("roles_signal_dropped", NEITHER, "fast", 1),
    "roles_leak_kept": ("roles_leak", ["--role", "copy_a=feature"] + NEITHER, "fast", 1),
    "roles_codes_in": ("roles_codes", ["--role", "batch=feature", "--role", "row_id=feature"]
                       + NEITHER, "fast", 1),
    "roles_refused": ("roles_codes", ["--role", "opened=feature"] + NEITHER, "fast", 1),
    "roles_unknown": ("roles_codes", ["--role", "f9=excluded"] + NEITHER, "fast", 1),
    # Added with the review of the eleventh pass (CP12 section 11, D91), last.
    "roles_dup_forced": ("roles_dup_noise", ["--role", "row_id=feature"] + NEITHER, "fast", 1),
    # Added with the twelfth pass (CP13, D67, D75, D92), last, so the order above stays.
    # The caller's families (`--models`) and the iteration cap (`--max-iter`). The three
    # fast runs are on each edit; the four full-profile runs fit the network and are read
    # by the slow checks only.
    "models_only_linear": ("models_signal", ["--models", "linear"] + NEITHER, "fast", 1),
    "models_cap_one": ("models_signal", ["--max-iter", "1"] + NEITHER, "fast", 1),
    "models_fast_network": ("models_signal", ["--models", "linear,network"] + NEITHER,
                            "fast", 1),
    "network_rings_linear": ("network_rings", ["--models", "linear"] + NEITHER, "full", 1),
    "network_rings_both": ("network_rings", ["--models", "linear,network"] + NEITHER,
                           "full", 1),
    "network_noise_alone": ("network_noise", ["--models", "network"] + NEITHER, "full", 1),
    # The same call a second time, into a folder of its own.
    "network_noise_again": ("network_noise", ["--models", "network"] + NEITHER, "full", 1),
    # Added with the review of the twelfth pass (CP13 section 10, D93), last.
    "network_rare_alone": ("network_rare", ["--models", "network"] + NEITHER, "full", 1),
    # Added with the fifteenth pass (CP17, D108 to D112), last, so the order above stays.
    # The caller's parameters (`--param`) and folds (`--folds`) on the two families of the
    # fast profile, then `lasso` and `svm`, which only the full profile has.
    "params_grid": ("models_signal", ["--models", "linear,tree",
                                      "--param", "linear.C=0.1:0.3:0.1",
                                      "--param", "tree.max_depth=1,2",
                                      "--param", "tree.min_samples_leaf=20:60:20"] + NEITHER,
                    "fast", 1),
    "params_stump": ("models_signal", ["--models", "tree", "--param", "tree.max_depth=1"]
                     + NEITHER, "fast", 1),
    "folds_three": ("models_signal", ["--models", "linear", "--folds", "3"] + NEITHER,
                    "fast", 1),
    "params_many": ("params_noise", ["--models", "tree", "--param", "tree.max_depth=1:6:1",
                                     "--param", "tree.min_samples_leaf=1:46:5"] + NEITHER,
                    "fast", 1),
    "params_unused": ("models_signal", ["--models", "linear", "--param", "tree.max_depth=2"]
                      + NEITHER, "fast", 1),
    "lasso_signal": ("signal_reg", ["--models", "lasso", "--param", "lasso.alpha=0.1"]
                     + NEITHER, "full", 1),
    "svm_curve_alone": ("svm_curve", ["--models", "svm"] + NEITHER, "full", 1),
    "svm_drawn": ("svm_curve", ["--models", "svm", "--param", "svm.C=1",
                                "--param", "svm.max_rows=300"] + NEITHER, "full", 1),
}
# Time limits per run. Measured on the reference: a fast run 3 to 6 seconds, a full
# run 9 to 17 alone and about 20 when eight run side by side. Two waves of hung fast
# runs must still end inside the per-edit hook's 150 seconds.
# A full-profile run that fits the network makes a few thousand passes, each a handful of
# scikit-learn calls: about 50 seconds of one core for `network_rings_both` (measured in
# the session of D93, spec 10.14), and four times that when sixteen runs share four cores.
# The limit is a harness limit, not a band: it was 180 until the twelfth pass.
SLOW_RUN_SECONDS, FAST_RUN_SECONDS = 360, 60

# check id -> the runs it reads. Setup starts exactly these, side by side.
CHECK_RUNS = {
    "data.rows_reconcile": ["messy", "imbalanced"],
    "data.columns_accounted": ["messy"],
    "data.coercion_reported": ["messy"],
    "data.long_rows_stop": ["long_rows"],
    "data.holdout_copies_stop": ["dup_noise"],
    "models.all_accounted": ["signal_clf"],
    "task.binary_numeric": ["binary_numeric"],
    "task.ambiguous_stops": ["ambiguous_target"],
    "leak.excluded": ["leak"],
    "leak.control_kept": ["leak"],
    "leak.regression": ["leak_reg"],
    "leak.near_leak_warned": ["near_leak"],
    "model.signal_clf": ["signal_clf"],
    "model.signal_reg": ["signal_reg"],
    "model.noise_clf": ["noise_clf"],
    "model.noise_p_value": ["noise_clf"],
    "model.noise_reg": ["noise_reg"],
    "model.headline_recomputed": ["noise_clf", "signal_reg"],
    "model.metric_clf": ["imbalanced"],
    "model.selection_full": ["full_noise_small"],
    "time.order_respected": ["time_blocks"],
    "time.no_skill_on_blocks": ["time_blocks"],
    "time.gap_applied": ["time_blocks_gap"],
    "time.dayfirst_stops": ["time_dayfirst"],
    "time.persistence_baseline": ["random_walk"],
    "time.integer_keys_distinct": ["int_stamps"],
    "time.undeclared_warns": ["time_blocks_undeclared"],
    "time.undeclared_stops": ["time_blocks_unstated"],
    "time.panel_previous_value": ["panel"],
    "groups.kept_together": ["entities"],
    "groups.no_skill_on_entities": ["entities"],
    "time.flat_holdout_reported": ["flat_tail"],
    "uncertainty.reported": ["signal_clf", "time_blocks"],
    "result.matches_json": ["api_signal_clf"],
    "output.complete": ["signal_clf"],
    "output.deterministic": ["signal_clf", "api_signal_clf"],
    "output.same_at_any_n_jobs": ["full_signal_clf_j1", "full_signal_clf_j4",
                                  "full_signal_reg_j1", "full_signal_reg_j4"],
    "statements.time_order_asked": ["unsaid_both"],
    "statements.entities_asked": ["unsaid_entities"],
    "duplicates.group_on_features": ["few_valued"],
    "duplicates.group_no_skill": ["few_valued"],
    "groups.holdout_bounded": ["dominant_entity"],
    "time.date_numbers_seen": ["day_numbers"],
    "time.date_sentinel_seen": ["day_sentinel"],
    "duplicates.group_leak_stops": ["few_valued_leak"],
    "fast.large_entity_stops": ["large_entity"],
    "fast.large_entity_kept": ["quarter_entity"],
    "time.previous_value_at_repeats": ["walk_repeated"],
    "leak.copy_excluded_under_time": ["walk_copy"],
    "leak.excluded_despite_extreme_target": ["walk_copy_cell"],
    "result.largest_row_reported": ["walk_late_cell"],
    "data.identifier_survives_shuffle": ["messy_shuffled"],
    "groups.choice_not_made": ["dominant_entity"],
    "result.rests_on_recomputed": ["random_walk"],
    "rests_on.near_perfect_named": ["pair_together"],
    "result.copies_share_a_fall": ["signal_reg_copied"],
    "leak.coded_copy_excluded": ["leak_reg_coded"],
    "leak.tied_noise_quiet": ["noise_tied"],
    "leak.changed_cells_excluded": ["skewed_copy"],
    "time.large_holdout_named": ["last_stamp"],
    "multi.headline_recomputed": ["signal_multi"],
    "multi.signal": ["signal_multi"],
    "multi.noise": ["noise_multi"],
    "multi.rare_class_stops": ["rare_class"],
    "multi.leak_excluded": ["leak_multi"],
    "multi.class_leak_warned": ["leak_multi"],
    "multi.class_missing_stops": ["late_class"],
    "roles.excluded_reaches_no_model": ["roles_excluded", "roles_dropped"],
    "roles.leak_kept_and_named": ["roles_leak_kept"],
    "roles.screen_reads_the_others": ["roles_leak_kept"],
    "roles.codes_forced_in": ["roles_codes_in"],
    "roles.refused_stops": ["roles_refused"],
    "roles.unknown_column_stops": ["roles_unknown"],
    "roles.copies_bypass_named": ["roles_dup_forced"],
    "models.only_named_run": ["models_only_linear"],
    "models.left_out_named": ["models_only_linear"],
    "maxiter.cap_named": ["models_cap_one", "models_only_linear"],
    "models.fast_network_stops": ["models_fast_network"],
    "network.learns_the_rings": ["network_rings_linear", "network_rings_both"],
    "network.noise": ["network_noise_alone"],
    "network.deterministic": ["network_noise_alone", "network_noise_again"],
    "network.rare_class": ["network_rare_alone"],
    "params.only_asked_run": ["params_grid"],
    "params.reach_the_model": ["params_stump"],
    "params.range_ends_in": ["params_grid"],
    "folds.as_asked": ["folds_three"],
    "folds.move_nothing_else": ["folds_three", "models_only_linear"],
    "params.chosen_by_folds": ["params_many"],
    "params.unused_stops": ["params_unused"],
    "lasso.leaves_columns_out": ["lasso_signal"],
    "svm.learns_the_curve": ["svm_curve_alone"],
    "svm.rows_drawn_named": ["svm_drawn", "svm_curve_alone"],
}
# The checks that read a full-profile run are slow (CP13 section 7: a check whose runs
# take more than a few seconds is slow). Measured on the reference on the two-core
# machine of the twelfth pass, one run alone: network_rings_linear 2.6 s,
# network_rings_both 7.7 s, network_noise_alone 5.7 s; a fast run of models_signal
# 1.8 to 1.9 s.
SLOW_CHECKS = {"model.selection_full", "output.same_at_any_n_jobs",
               "network.learns_the_rings", "network.noise", "network.deterministic",
               "network.rare_class", "lasso.leaves_columns_out", "svm.learns_the_curve",
               "svm.rows_drawn_named"}


def _selected_checks(ctx):
    """The check ids this invocation will run (gatekit does not pass them to setup)."""
    ids, argv, only = list(CHECK_RUNS), sys.argv[1:], None
    for i, arg in enumerate(argv):
        if arg == "--only" and i + 1 < len(argv):
            only = argv[i + 1]
        elif arg.startswith("--only="):
            only = arg.split("=", 1)[1]
    if only and "--selftest" not in argv:
        wanted = {part.strip() for part in only.split(",")}
        ids = [i for i in ids if i in wanted]
    return [i for i in ids if not (ctx.fast and i in SLOW_CHECKS)]


def _tool_env(n_jobs):
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME"):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if n_jobs == 1:
            env[name] = "1"             # single-threaded inside the gate
        else:
            env.pop(name, None)         # the tool itself must govern its threads (D17)
    return env


_START_LOCK = threading.Lock()
_last_start = [0.0]


def _spaced_start():
    """Keep process starts START_SPACING seconds apart (see the note at START_SPACING)."""
    with _START_LOCK:
        wait = _last_start[0] + START_SPACING - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_start[0] = time.monotonic()


def _launch(ctx, name):
    """Run the tool once. Worker-thread safe: touches only its own output folder."""
    dataset, extra, profile, n_jobs = RUNS[name]
    data = ctx.state["data"] / f"{dataset}.csv"
    out = ctx.state["runs_dir"] / name
    target = DATASETS[dataset][1]
    try:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
    except OSError as exc:
        return {"harness": f"cannot prepare the output folder {out}: {exc}"}
    python = sys.executable
    if extra == "api":
        cmd = [python, "-c", API_SCRIPT, str(data), target, str(out)]
    else:
        cmd = [python, "-m", "predictable_professor", "profile", "--data", str(data), "--target", target,
               "--out", str(out), "--profile", profile, "--seed", "0",
               "--n-jobs", str(n_jobs)] + list(extra)
    shown = " ".join(["python"] + cmd[1:2] + (["<script>"] if extra == "api" else []) +
                     [str(c) for c in cmd[(3 if extra == "api" else 2):]])
    limit = FAST_RUN_SECONDS if profile == "fast" else SLOW_RUN_SECONDS
    _spaced_start()
    try:
        proc = subprocess.run(cmd, cwd=str(ctx.state["deliverable"].parent), env=_tool_env(n_jobs),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=limit)
        rc, stdout, stderr = proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        rc, stdout, stderr = None, "", f"the tool did not finish within {limit} seconds"
    except OSError as exc:
        return {"harness": f"could not start the interpreter {python}: {exc}"}
    for module in ("pandas", "numpy", "sklearn", "threadpoolctl", "scipy", "joblib"):
        if f"No module named '{module}'" in stderr:
            return {"harness": f"the interpreter {python} cannot import {module}; the modelling "
                               "stack recorded in CLAUDE.md is not installed"}
    return {"name": name, "dataset": dataset, "data": data, "out": out, "rc": rc,
            "stdout": stdout, "stderr": stderr, "cmd": shown, "target": target}


def run(ctx, name):
    """The outcome of one tool run, started now if setup did not already start it."""
    if ctx.state.get("fatal"):
        raise CheckFailed(ctx.state["fatal"])
    done = ctx.state["runs"]
    if name not in done:
        write_dataset(RUNS[name][0], ctx.state["data"])
        done[name] = _launch(ctx, name)
    result = done[name]
    if "harness" in result:
        ctx.harness_error(result["harness"])
    return result


def _tail(text, limit=900):
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def outputs(ctx, name):
    """A run that must have succeeded: its parsed profile.json and predictions.csv."""
    result = run(ctx, name)
    if "doc" in result:
        return result
    if result["rc"] is None:
        raise CheckFailed(
            f"the tool did not finish on dataset `{result['dataset']}`: {result['stderr']}"
            + (", on two attempts" if result.get("attempts") else "") + ". The reference "
            f"implementation takes a few seconds here.\n  command: {result['cmd']}")
    if result["rc"] != 0:
        raise CheckFailed(
            f"the tool exited {result['rc']} on dataset `{result['dataset']}` where it should "
            f"have succeeded.\n  command: {result['cmd']}\n  stderr: {_tail(result['stderr'])}")
    profile_path, predictions_path = result["out"] / "profile.json", result["out"] / "predictions.csv"
    for path in (profile_path, predictions_path):
        if not path.is_file():
            raise CheckFailed(f"the tool exited 0 on `{result['dataset']}` but did not write "
                              f"{path.name} into the --out folder ({result['cmd']})")
    text = profile_path.read_text(encoding="utf-8")
    bad_numbers = []
    try:
        doc = json.loads(text, parse_constant=lambda token: bad_numbers.append(token) or token)
    except ValueError as exc:
        raise CheckFailed(f"profile.json on `{result['dataset']}` is not valid JSON: {exc}")
    with open(predictions_path, newline="", encoding="utf-8") as fh:
        table = [row for row in csv.reader(fh) if row]
    k = multiclass_k(doc)
    columns = prediction_columns(k)
    if not table or table[0] != columns:
        raise CheckFailed(
            f"predictions.csv on `{result['dataset']}` must have exactly the columns "
            f"{', '.join(columns)}; found {table[0] if table else 'nothing'}. "
            + (f"profile.json says the task is a classification of {k} classes "
               f"(task.classes), so the file holds one probability for each class, in the "
               "order of task.classes, and no y_pred: the headline is recomputed from them "
               "(D88; spec.md 7.1)" if k else
               "A binary classification or a regression writes y_pred, one number per "
               "holdout row, and nothing else (D88: a binary or regression run is unchanged)"))
    predictions = []
    for line in table[1:]:
        if k:
            try:
                if len(line) != len(columns):
                    raise ValueError
                position, guess = int(line[0]), tuple(float(cell) for cell in line[2:])
            except ValueError:
                raise CheckFailed(f"predictions.csv on `{result['dataset']}` has a row that is "
                                  f"not (whole number, value, {k} numbers): {line}")
            if not all(math.isfinite(g) for g in guess):
                raise CheckFailed(f"predictions.csv on `{result['dataset']}` holds a non-finite "
                                  f"probability at row {position}: {line[2:]}")
        else:
            try:
                position, guess = int(line[0]), float(line[2])
            except (ValueError, IndexError):
                raise CheckFailed(f"predictions.csv on `{result['dataset']}` has a row that is "
                                  f"not (whole number, value, number): {line}")
            if not math.isfinite(guess):
                raise CheckFailed(f"predictions.csv on `{result['dataset']}` holds a non-finite "
                                  f"y_pred at row {position}")
        predictions.append((position, line[1], guess))
    header, rows = read_source(result["data"])
    result.update(doc=doc, bad_numbers=bad_numbers, predictions=predictions, header=header,
                  source=rows, profile_text=text, k=k, prediction_columns=columns,
                  predictions_bytes=predictions_path.read_bytes())
    return result


def multiclass_k(doc):
    """The number of classes when profile.json says the task is a classification of three
    or more (D85, D88), else 0: a binary classification or a regression."""
    task = doc.get("task") if isinstance(doc, dict) else None
    if not isinstance(task, dict) or task.get("type") != "classification":
        return 0
    classes = task.get("classes")
    return len(classes) if isinstance(classes, list) and len(classes) >= 3 else 0


def prediction_columns(k):
    """The exact header of predictions.csv: `row,y_true,y_pred` for a binary
    classification or a regression, `row,y_true,p_0,...,p_{k-1}` for k classes."""
    return ["row", "y_true"] + ([f"p_{i}" for i in range(k)] if k else ["y_pred"])


def at(result, path, kind=None):
    """A value from profile.json by dotted path, with a failure that names the key."""
    node = result["doc"]
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise CheckFailed(f"profile.json on `{result['dataset']}` has no key `{path}` "
                              "(spec.md, 'profile.json')")
        node = node[part]
    if kind == "number":
        if isinstance(node, bool) or not isinstance(node, (int, float)) or not math.isfinite(node):
            raise CheckFailed(f"`{path}` in profile.json on `{result['dataset']}` is {node!r}, "
                              "not a finite number")
    elif kind is not None and not isinstance(node, kind):
        raise CheckFailed(f"`{path}` in profile.json on `{result['dataset']}` is {node!r}, "
                          f"expected {getattr(kind, '__name__', kind)}")
    return node


def records(result, key, fields):
    """A list-of-records part of profile.json, each record holding `fields`."""
    items = at(result, key, list)
    for item in items:
        if not isinstance(item, dict) or any(f not in item for f in fields):
            raise CheckFailed(f"every entry of `{key}` in profile.json must have the keys "
                              f"{', '.join(fields)}; found {item!r}")
    return items


def row_counts(result):
    return {r["item"]: r["count"] for r in records(result, "rows", ["item", "count"])}


def warnings_of(result, code):
    return [w for w in records(result, "warnings", ["code", "column", "message"])
            if w["code"] == code]


def band(ctx, value, name, label, hint):
    """A measured band, with the likely cause attached to the failure message."""
    low, high = BANDS[name]
    try:
        ctx.require_between(value, low, high, label)
    except CheckFailed as exc:
        raise CheckFailed(f"{exc}: {hint}") from None


def stopped(ctx, name, code, what):
    """A run that must have stopped with a named error and written no headline."""
    result = run(ctx, name)
    ctx.record(f"{name} exit code", result["rc"])
    ctx.require(result["rc"] not in (0, None),
                f"the tool exited {result['rc']} on `{result['dataset']}`; it must stop with the "
                f"named error `{code}` ({what})")
    ctx.require(code in result["stderr"],
                f"the tool stopped on `{result['dataset']}` without naming the error `{code}` "
                f"on stderr. stderr was: {_tail(result['stderr'], 400) or '(empty)'}")
    ctx.require(not (result["out"] / "profile.json").exists(),
                f"the tool named the error `{code}` on `{result['dataset']}` but still wrote "
                "profile.json: no headline may be written when the run stops")


def holdout_check(ctx, result, label):
    """Reconciliation rule 3: one prediction per holdout row, y_true from the source."""
    target = result["header"].index(result["target"])
    positions = [p for p, _, _ in result["predictions"]]
    ctx.require(len(set(positions)) == len(positions),
                f"predictions.csv on `{label}` lists a source row more than once")
    for position, truth, _ in result["predictions"]:
        ctx.require(0 <= position < len(result["source"]),
                    f"predictions.csv on `{label}` names row {position}; the source has rows 0 "
                    f"to {len(result['source']) - 1} (blank lines are not rows)")
        cell = result["source"][position][target]
        ctx.require(same_cell(truth, cell),
                    f"predictions.csv on `{label}`: y_true at row {position} is {truth!r} but "
                    f"the target in the source row is {cell!r}. `row` must be the zero-based "
                    "position in the loaded source, counted before any row is dropped")
    return positions


def recomputed_auc(result, positive):
    return auc([1 if truth.strip() == positive else 0 for _, truth, _ in result["predictions"]],
               [guess for _, _, guess in result["predictions"]])


def recomputed_class_aucs(result, classes):
    """Each class's ROC AUC against the rest, recomputed from a multiclass predictions.csv
    (D85, D88; contract 4.1): for class i, column p_i against "the row is of class i", ties
    sharing their average rank, by the gate's own `auc`. Returns [(class, holdout rows,
    AUC)] in the order of `classes`; the headline is their plain mean, each class counting
    equally."""
    label = result["dataset"]
    truths = [truth for _, truth, _ in result["predictions"]]
    for position, truth, _ in result["predictions"]:
        hits = [c for c in classes if same_cell(truth, c)]
        if len(hits) != 1:
            raise CheckFailed(f"predictions.csv on `{label}`: y_true {truth!r} at row {position} "
                              f"is {'none' if not hits else 'more than one'} of task.classes "
                              f"{classes}")
    values = []
    for i, cls in enumerate(classes):
        labels = [1 if same_cell(truth, cls) else 0 for truth in truths]
        if not 0 < sum(labels) < len(labels):
            raise CheckFailed(f"the holdout in predictions.csv on `{label}` holds "
                              f"{sum(labels)} rows of class {cls!r} out of {len(labels)}, so "
                              "its ROC AUC against the rest cannot be recomputed: a class "
                              "missing from the holdout must stop the run (class_missing)")
        values.append((cls, sum(labels), auc(labels, [guess[i] for _, _, guess in
                                                      result["predictions"]])))
    return values


def _runs_dir(ctx):
    """The folder this invocation's tool runs write into.

    A gate run on a build writes to verify/artifacts/runs, the folder a failure
    message and CLAUDE.md send the builder to. The self-test runs the reference
    and seventy-six broken copies of it through the same checks; it writes to a folder
    per fixture under verify/artifacts/selftest_runs, so that after it `runs/`
    still holds the last gate run on the build and not a broken fixture's output
    (D46; second review, finding 6).
    """
    if "--selftest" in sys.argv[1:]:
        return ctx.artifacts / "selftest_runs" / (fixture_name(ctx.deliverable) or "unnamed")
    return ctx.artifacts / "runs"


@gate.setup
def prepare(ctx):
    for module in ("pandas", "numpy", "sklearn", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            ctx.harness_error(f"the interpreter {sys.executable} cannot import {module}; the "
                              "modelling stack recorded in CLAUDE.md is not installed")
    data, runs_dir = ctx.artifacts / "data", _runs_dir(ctx)
    try:
        for folder in (data, runs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        probe = ctx.artifacts / f".write-probe-{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        ctx.harness_error(f"verify/artifacts is not writable: {exc}")
    deliverable = Path(ctx.deliverable).resolve()
    ctx.state.update(data=data, runs_dir=runs_dir, deliverable=deliverable, runs={})
    if not deliverable.is_dir():
        ctx.state["fatal"] = (f"the package folder {deliverable} does not exist yet, so there is "
                              "nothing to run. Build the package (spec.md, 'Interface')")
        return
    if deliverable.name != "predictable_professor":
        ctx.harness_error(f"the deliverable must be a folder named predictable_professor, got {deliverable}")
    if not (deliverable / "__main__.py").is_file():
        ctx.state["fatal"] = (f"{deliverable} has no __main__.py, so `python -m predictable_professor` "
                              "cannot run (spec.md, 'Interface')")
        return
    needed = []
    for check_id in _selected_checks(ctx):
        needed += [name for name in CHECK_RUNS[check_id] if name not in needed]
    try:
        for dataset in {RUNS[name][0] for name in needed}:
            write_dataset(dataset, data)
    except OSError as exc:
        ctx.harness_error(f"could not write a synthetic dataset under {data}: {exc}")
    slow_first = sorted(needed, key=lambda name: RUNS[name][2] != "full")
    _launch_all(ctx, slow_first)
    done = ctx.state["runs"]
    held_up = [n for n in slow_first if "harness" not in done[n] and done[n]["rc"] is None]
    finished = [n for n in slow_first if done[n].get("rc") is not None]
    if held_up and finished:
        # Measured on this machine before D32: when eight interpreters started
        # together they sometimes all waited a minute or more on file reads, because
        # the interpreter's base sat on a mapped drive (spec.md section 9). It is a
        # local path now and the wait was not seen again in 60 rounds; the retry is
        # kept all the same. The tool finished other runs in time, so a run that did
        # not gets one more go before it is called a failure. If nothing finished,
        # nothing is retried.
        _launch_all(ctx, held_up)
        for name in held_up:
            done[name]["attempts"] = 2
    for result in done.values():
        if "harness" in result:
            ctx.harness_error(result["harness"])


def _launch_all(ctx, names):
    """Start the named runs side by side, at most PARALLEL at once."""
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        for name, result in zip(names, pool.map(lambda n: _launch(ctx, n), names)):
            ctx.state["runs"][name] = result


# ------------------------------------------------------------------ checks --

@gate.check("data.rows_reconcile", catches=["F6"],
            doc="every row count equals the gate's own count from the source, and they add up")
def data_rows_reconcile(ctx):
    for name in ("messy", "imbalanced"):
        result = outputs(ctx, name)
        target = result["header"].index(result["target"])
        loaded = len(result["source"])
        no_target = sum(is_missing(row[target]) for row in result["source"])
        usable = loaded - no_target
        capped = max(0, usable - FAST_CAP)
        holdout = -(-(usable - capped) // 4)
        want = {"loaded": loaded, "dropped_missing_target": no_target, "dropped_missing_time": 0,
                "dropped_gap": 0, "dropped_row_cap": capped,
                "training": usable - capped - holdout, "holdout": holdout}
        got = row_counts(result)
        for item, count in want.items():
            ctx.record(f"{name} rows {item}", got.get(item))
            ctx.require(got.get(item) == count,
                        f"rows.{item} on `{name}` is {got.get(item)!r}; the gate counts {count} "
                        f"from the source file ({loaded} rows, blank lines not counted; "
                        f"{no_target} with no target"
                        + (f"; the fast profile keeps {FAST_CAP}" if capped else "")
                        + "). A row is being lost, or dropped without an entry in the accounting")
        ctx.require(set(got) == set(want), f"rows on `{name}` must have exactly the items "
                    f"{', '.join(want)}; found {', '.join(map(str, got))}")
        dropped = sum(v for k, v in got.items() if k.startswith("dropped_"))
        ctx.require(got["loaded"] == dropped + got["training"] + got["holdout"],
                    f"rows on `{name}` do not add up: loaded {got['loaded']} != dropped "
                    f"{dropped} + training {got['training']} + holdout {got['holdout']}")
        positions = holdout_check(ctx, result, name)
        ctx.require(len(positions) == holdout,
                    f"predictions.csv on `{name}` has {len(positions)} rows; the holdout is "
                    f"{holdout} rows (a quarter of the usable rows, rounded up)")
        ctx.require(not any(is_missing(result["source"][p][target]) for p in positions),
                    f"predictions.csv on `{name}` includes a row whose target is missing")


MESSY_ROLES = {
    "f1": ("feature", None, "numeric"), "f2": ("feature", None, "numeric"),
    "seg": ("feature", None, "categorical"), "n1": ("feature", None, "numeric"),
    "spend": ("feature", None, "numeric"), "visits": ("feature", None, "numeric"),
    "const": ("excluded", "constant", None), "record_id": ("excluded", "id_like", None),
    "notes": ("excluded", "free_text", None), "signup_date": ("excluded", "datetime", None),
    "outcome": ("target", None, None),
    "revenue": ("excluded", "numeric_with_separators", None),
    "fee": ("excluded", "numeric_with_separators", None),
}
ROLE_HINTS = {
    "visits": "a whole-number measure with every value distinct but not in order is a feature, "
              "not an identifier (D19)",
    "record_id": "a whole-number column whose values are all distinct and consecutive is an "
                 "identifier (D19)",
    "spend": "a text column in which at least 90% of the values parse as numbers is numeric; "
             "its eight text cells are words, none of them a number with thousands separators",
    "n1": "`n/a` is a missing value on load, so this column is an ordinary numeric column",
    "revenue": "every value is a number written with thousands separators (`1,200.50`) or, "
               "below 1,000, a plain number. Such a column is never parsed, and is excluded "
               "with its own reason ahead of the id-like and free-text rules (D28)",
    "fee": "six of its cells are numbers written with thousands separators and the rest are "
           "plain numbers. One such cell is enough to exclude the column, ahead of the "
           "coercion rule: kept as numeric it would be missing its six largest values (D34)",
}


@gate.check("data.columns_accounted", catches=["F6b"],
            doc="every source column appears exactly once, with the expected role and reason")
def data_columns_accounted(ctx):
    result = outputs(ctx, "messy")
    columns = records(result, "columns", ["name", "role", "reason", "kind"])
    names = [c["name"] for c in columns]
    ctx.require(sorted(names) == sorted(result["header"]),
                f"the column accounting on `messy` lists {names}; the source has "
                f"{result['header']}. Every source column must appear exactly once")
    for column in columns:
        role, reason, kind = MESSY_ROLES[column["name"]]
        ctx.record(f"messy role {column['name']}", f"{column['role']}/{column['reason']}")
        hint = ROLE_HINTS.get(column["name"], "see spec.md, 'Column roles'")
        ctx.require((column["role"], column["reason"]) == (role, reason),
                    f"column `{column['name']}` on `messy` has role {column['role']!r} and "
                    f"reason {column['reason']!r}; expected {role!r} and {reason!r}: {hint}")
        if kind:
            ctx.require(column["kind"] == kind,
                        f"feature `{column['name']}` on `messy` has kind {column['kind']!r}; "
                        f"expected {kind!r}: {hint}")
    separated = sorted(str(w["column"]) for w in warnings_of(result, "numeric_with_separators"))
    ctx.record("messy numeric_with_separators", ",".join(separated))
    for name in ("revenue", "fee"):
        ctx.require(name in separated,
                    f"no warning with code `numeric_with_separators` names the column `{name}` "
                    "on `messy`: a column excluded because it holds numbers written with "
                    "thousands separators must be reported, so the caller knows to parse it "
                    "(D28, D34)")
    ctx.require(separated == ["fee", "revenue"],
                f"`numeric_with_separators` warnings on `messy` name {separated}; the warning "
                "has one form, one per column excluded with that reason: `fee` and `revenue` "
                "(D34). A numeric column whose text cells are words, such as `spend`, is not "
                "named")
    band(ctx, at(result, "headline.skill", "number"), "messy", "skill on messy",
         "the signal is still there under the mess; a wrong column role or lost rows remove it")


@gate.check("data.coercion_reported", catches=["F6"],
            doc="text cells in a numeric column are counted as coerced, n/a cells as missing")
def data_coercion_reported(ctx):
    result = outputs(ctx, "messy")
    keys = ["name", "role", "kind", "n_missing", "n_coerced", "n_imputed"]
    columns = {c["name"]: c for c in records(result, "columns", keys)}
    target = result["header"].index("outcome")
    for name in ("spend", "n1", "f2", "seg"):
        ctx.require(name in columns, f"column `{name}` is absent from the accounting on `messy`")
        cells = [(row[result["header"].index(name)], row[target]) for row in result["source"]]
        missing = sum(is_missing(cell) for cell, _ in cells)
        coerced = 0
        if name == "spend":
            for cell, _ in cells:
                try:
                    float(cell) if not is_missing(cell) else 0.0
                except ValueError:
                    coerced += 1
        imputed = sum(1 for cell, y in cells if not is_missing(y)
                      and (is_missing(cell) or (name == "spend" and not _parses(cell))))
        got = columns[name]
        for key, want, what in (("n_missing", missing, "blank or n/a cells"),
                                ("n_coerced", coerced, "text cells that are not numbers"),
                                ("n_imputed", imputed, "missing or coerced cells in rows that "
                                                       "reach a model")):
            ctx.record(f"messy {name} {key}", got[key])
            ctx.require(got[key] == want,
                        f"`{name}` on `messy` reports {key} = {got[key]!r}; the gate counts "
                        f"{want} {what} in the source")
    spend = columns["spend"]
    ctx.require(spend["role"] == "feature" and spend["kind"] == "numeric",
                f"`spend` on `messy` has role {spend['role']!r} and kind {spend['kind']!r}: a "
                "numeric column with a few text cells must stay a numeric feature, not become "
                "all-missing or a set of categories")
    ctx.require(any(w["column"] == "spend" for w in warnings_of(result, "values_coerced")),
                "no warning with code `values_coerced` names the column `spend` on `messy`: "
                "values turned into missing must be reported")
    ctx.require(not any(w["column"] == "spend"
                        for w in warnings_of(result, "numeric_with_separators")),
                "a warning with code `numeric_with_separators` names the column `spend` on "
                "`messy`. None of its eight text cells is a number with thousands separators "
                "(`abc`, `tbc`, `12 units`, `pending`, `unknown`, `-`), so it is an ordinary "
                "case of coercion: kept as numeric, with `values_coerced` alone (D34)")


def _parses(cell):
    try:
        float(cell)
        return True
    except ValueError:
        return False


@gate.check("data.long_rows_stop", catches=["F6d"],
            doc="data rows one field longer than the header stop with the named input error")
def data_long_rows_stop(ctx):
    stopped(ctx, "long_rows", "input_error",
            "every data row has nine fields under a header of eight names: a row number leads "
            "each row and the header does not name it. Data rows with more fields than the "
            "header are an input error (D22). pandas reads this file without complaint: it "
            "takes the leading field as the index, here a `RangeIndex` like the default one, "
            "and that column is lost with nothing said. The index cannot show the fault")


@gate.check("data.holdout_copies_stop", catches=["F9"],
            doc="noise with every row present twice stops with the named copies error, and "
                "writes no headline")
def data_holdout_copies_stop(ctx):
    stopped(ctx, "dup_noise", "holdout_copies_in_training",
            "every row of this table is present twice, so about three quarters of the holdout "
            "rows have a copy among the training rows: the same value in every feature column "
            "and the same target. A model scores on those rows by recalling them, and pure "
            "noise is reported as predictable. Under the random scheme the run stops when more "
            "than 1% of the holdout rows, and at least 10 of them, have such a copy, unless "
            "`--duplicates keep` is given (D49, D53; spec.md step 8)")


@gate.check("models.all_accounted", catches=["F6c"],
            doc="the models table lists every family of the profile, each with a status")
def models_all_accounted(ctx):
    result = outputs(ctx, "signal_clf")
    models = records(result, "models", ["config", "family", "status", "error", "fold_scores",
                                        "cv_mean", "chosen"])
    families = sorted({m["family"] for m in models})
    ctx.record("signal_clf families", ",".join(families))
    ctx.require(families == ["linear", "tree"],
                f"the fast profile runs the families linear and tree; the models table on "
                f"`signal_clf` lists {families}. A family that fails must stay in the table "
                "with status `failed`, never be dropped")
    for m in models:
        ctx.require(m["status"] in ("fitted", "failed"),
                    f"model {m['config']} has status {m['status']!r}; expected fitted or failed")
        ctx.require(m["status"] == "fitted" or m["error"],
                    f"model {m['config']} failed without an error text")
        ctx.require(m["status"] == "failed" or (isinstance(m["fold_scores"], list)
                                                 and len(m["fold_scores"]) == 5),
                    f"model {m['config']} must carry one score per fold (5)")
    chosen = [m for m in models if m["chosen"]]
    ctx.require(len(chosen) == 1 and chosen[0]["status"] == "fitted",
                f"exactly one fitted configuration must be marked chosen; found "
                f"{[m['config'] for m in chosen]}")
    ctx.require(chosen[0]["config"] == at(result, "headline.model"),
                "headline.model is not the configuration marked chosen in the models table")


@gate.check("task.binary_numeric", catches=["F5"],
            doc="a target stored as the integers 0 and 1 is classification, decided by the rule")
def task_binary_numeric(ctx):
    result = outputs(ctx, "binary_numeric")
    kind, how = at(result, "task.type"), at(result, "task.decided_by")
    metric = at(result, "headline.metric")
    ctx.record("binary_numeric task", f"{kind}/{how}/{metric}")
    ctx.require(kind == "classification",
                f"task on `binary_numeric` is {kind!r}: a target with two distinct values is "
                "classification whatever its type (D4). It was read from the column's type")
    ctx.require(how == "rule", f"task.decided_by is {how!r}; the task was not declared, so the "
                               "rule decided it")
    ctx.require(at(result, "task.n_distinct") == 2, "task.n_distinct must be 2 on `binary_numeric`")
    ctx.require(metric == "roc_auc", f"headline.metric is {metric!r} on a classification task; "
                                     "expected roc_auc")


@gate.check("task.ambiguous_stops", catches=["F5"],
            doc="an integer target with 7 distinct values stops with the named task error")
def task_ambiguous_stops(ctx):
    stopped(ctx, "ambiguous_target", "task_ambiguous",
            "a numeric target with 7 distinct values is neither two classes nor more than 20 "
            "values, so the tool must not guess (D4)")


@gate.check("leak.excluded", catches=["F2"],
            doc="both leak columns are excluded with their reasons; skill is not near 1")
def leak_excluded(ctx):
    result = outputs(ctx, "leak")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "leak_rule"])}
    skill = at(result, "headline.skill", "number")
    for name, rule, why in (("outcome_copy", "predicts_target",
                             "it is a noisy copy of the target"),
                            ("settlement_amount", "missing_by_class",
                             "it is filled in only where the outcome is yes")):
        got = columns.get(name, {})
        ctx.record(f"leak {name}", f"{got.get('role')}/{got.get('reason')}/{got.get('leak_rule')}")
        ctx.require((got.get("role"), got.get("reason")) == ("excluded", "suspected_leak"),
                    f"`{name}` on `leak` has role {got.get('role')!r} and reason "
                    f"{got.get('reason')!r}: {why}, so it must be excluded as a suspected leak. "
                    f"Skill is {skill:.4f}; with a leak in the features it is the leak that is "
                    "being reported as predictability")
        ctx.require(got.get("leak_rule") == rule,
                    f"`{name}` on `leak` is excluded with leak_rule {got.get('leak_rule')!r}; "
                    f"expected {rule!r} ({why})")
        ctx.require(any(w["column"] == name for w in warnings_of(result, "suspected_leak")),
                    f"no warning with code `suspected_leak` names `{name}` on `leak`")
    band(ctx, skill, "signal_clf", "skill on leak",
         "with both leaks excluded this is the skill of `signal_clf`; near 1 means a leak "
         "is still a feature")


@gate.check("leak.control_kept",
            why="a screen that flags every strong column would pass leak.excluded while "
                "throwing real signal away (D11: merely predictive is not a leak)",
            doc="a strongly predictive but legitimate column stays a feature, with no warning")
def leak_control_kept(ctx):
    result = outputs(ctx, "leak")
    got = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason"])} \
        .get("strong_feature", {})
    ctx.record("leak strong_feature", f"{got.get('role')}/{got.get('reason')}")
    ctx.require(got.get("role") == "feature",
                f"`strong_feature` on `leak` has role {got.get('role')!r} (reason "
                f"{got.get('reason')!r}): it is strongly predictive but legitimate, and must "
                "stay a feature. The leak cut-off is too low or is not measured as spec.md says")
    # Measured, 30 data seeds: its single-column skill is 0.61 to 0.75 (mean 0.66,
    # sd 0.03), the highest of any legitimate column in any dataset of this gate,
    # against a warning cut-off of 0.90 (spec.md 10.2).
    warned = [w for w in warnings_of(result, "strong_single_column")
              if w["column"] == "strong_feature"]
    ctx.record("leak strong_feature warned", len(warned))
    ctx.require(not warned,
                "`strong_feature` on `leak` carries a `strong_single_column` warning. On its "
                "own it predicts the outcome with skill of about 0.65, far below the warning "
                "cut-off of 0.90 (D30): the cut-off is too low, or the skill is not measured "
                "as spec.md says (the pinned tree, over the selection folds, training rows "
                "only)")


@gate.check("leak.regression", catches=["F2"],
            doc="a rescaled copy of a numeric target is excluded and listed")
def leak_regression(ctx):
    result = outputs(ctx, "leak_reg")
    got = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                             "leak_rule"])} \
        .get("amount_scaled", {})
    skill = at(result, "headline.skill", "number")
    ctx.record("leak_reg amount_scaled", f"{got.get('role')}/{got.get('reason')}")
    ctx.require((got.get("role"), got.get("reason"), got.get("leak_rule")) ==
                ("excluded", "suspected_leak", "predicts_target"),
                f"`amount_scaled` on `leak_reg` has role {got.get('role')!r}, reason "
                f"{got.get('reason')!r}, leak_rule {got.get('leak_rule')!r}: it is the target "
                f"rescaled with a little noise and must be excluded (skill is {skill:.4f})")
    ctx.require(any(w["column"] == "amount_scaled" for w in warnings_of(result, "suspected_leak")),
                "no warning with code `suspected_leak` names `amount_scaled` on `leak_reg`")
    band(ctx, skill, "signal_reg", "skill on leak_reg",
         "with the copy excluded this is the skill of `signal_reg`")


@gate.check("leak.near_leak_warned", catches=["F2"],
            doc="a copy of the target with 2% of its labels flipped stays a feature, with a warning")
def leak_near_leak_warned(ctx):
    # No score is asserted here: with `outcome_noisy` among the features the headline
    # is that column, which is the reason for the warning. Measured, 30 data seeds: its
    # single-column skill is 0.938 to 0.960 (mean 0.949, sd 0.005), between the warning
    # cut-off of 0.90 and the exclusion cut-off of 0.98; the next strongest column of
    # this table, `f1`, is at 0.37 to 0.49.
    result = outputs(ctx, "near_leak")
    got = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                             "leak_rule"])} \
        .get("outcome_noisy", {})
    ctx.record("near_leak outcome_noisy", f"{got.get('role')}/{got.get('reason')}")
    ctx.require(got.get("role") == "feature",
                f"`outcome_noisy` on `near_leak` has role {got.get('role')!r} (reason "
                f"{got.get('reason')!r}, leak_rule {got.get('leak_rule')!r}): it agrees with "
                "the outcome on 98% of the rows, so its single-column skill is about 0.95, "
                "below the exclusion cut-off of 0.98. It stays a feature and is warned about "
                "(D30); lowering the exclusion cut-off would remove legitimately strong columns")
    warned = sorted(str(w["column"]) for w in warnings_of(result, "strong_single_column"))
    ctx.record("near_leak strong_single_column", ",".join(warned))
    ctx.require("outcome_noisy" in warned,
                "no warning with code `strong_single_column` names `outcome_noisy` on "
                "`near_leak`. The column is the outcome with 2% of its labels flipped: on its "
                "own it predicts the target with skill of about 0.95, at least the warning "
                "cut-off of 0.90 and below 0.98, so it is kept and the caller is told (D30). "
                "The leak screen is missing, or it has no warning tier")
    ctx.require(warned == ["outcome_noisy"],
                f"`strong_single_column` warnings on `near_leak` name {warned}; only "
                "`outcome_noisy` is at or above the warning cut-off of 0.90 (the next "
                "strongest column, `f1`, is at about 0.43). One warning per column, and "
                "none for an ordinary feature")


@gate.check("model.signal_clf", catches=["F16"],
            why="proves the tool can find skill at all, so that 'none' elsewhere means something",
            doc="clear skill where a binary target depends on three features")
def model_signal_clf(ctx):
    result = outputs(ctx, "signal_clf")
    band(ctx, at(result, "headline.skill", "number"), "signal_clf", "skill on signal_clf",
         "the outcome depends on f1, f2 and seg. Too low: the model is not fitted on them, or "
         "the positive class is inverted. Too high: something leaks")


@gate.check("model.signal_reg", catches=["F17"],
            why="proves the tool can find skill at all, so that 'none' elsewhere means something",
            doc="clear skill where a numeric target is a known function of two features")
def model_signal_reg(ctx):
    result = outputs(ctx, "signal_reg")
    band(ctx, at(result, "headline.skill", "number"), "signal_reg", "skill on signal_reg",
         "amount = 2.0*f1 - 1.2*f2 + noise. Too low: the model is not fitted on them, the "
         "worst configuration was chosen (squared error: lower is better), or the baseline "
         "is wrong")


@gate.check("model.noise_clf", catches=["F1"],
            doc="no skill where the target is a coin flip")
def model_noise_clf(ctx):
    result = outputs(ctx, "noise_clf")
    band(ctx, at(result, "headline.skill", "number"), "noise_clf", "skill on noise_clf",
         "the target is a coin flip, so honest skill is about zero. The chosen model was "
         "refitted on rows that include the holdout, or a fitted step saw the holdout")


@gate.check("model.noise_p_value", catches=["F1"],
            doc="a coin flip is not reported as significant")
def model_noise_p_value(ctx):
    result = outputs(ctx, "noise_clf")
    p_value = at(result, "headline.p_value", "number")
    ctx.record("p-value on noise_clf", p_value)
    ctx.require(p_value >= P_VALUE_FLOOR,
                f"the permutation p-value on `noise_clf` is {p_value:.4g}, at its floor of "
                "1/201: the tool reports a coin flip as significant. The holdout predictions "
                "were made by a model that had seen the holdout targets")


@gate.check("model.noise_reg", catches=["F1"],
            doc="no positive skill where a numeric target is independent of every feature")
def model_noise_reg(ctx):
    result = outputs(ctx, "noise_reg")
    band(ctx, at(result, "headline.skill", "number"), "noise_reg", "skill on noise_reg",
         "the target is independent of all 300 columns, so honest skill is below zero (a "
         "linear model pays for 300 useless columns). Above the band: the chosen model "
         "was refitted on rows that include the holdout. Far below: the worst configuration "
         "was chosen (squared error: lower is better)")


def _not_a_cv_score(ctx, result, score, label):
    models = records(result, "models", ["config", "cv_mean", "fold_scores"])
    means = [m["cv_mean"] for m in models if isinstance(m["cv_mean"], (int, float))]
    folds = [s for m in models for s in (m["fold_scores"] or []) if isinstance(s, (int, float))]
    ctx.require(means, f"no configuration on `{label}` has a cross-validation mean")
    for name, values in (("best mean cross-validation score", (max(means), min(means))),
                         ("best single fold score", (max(folds), min(folds)))):
        ctx.require(not any(close(score, v, 1e-12) for v in values),
                    f"headline.score on `{label}` ({score:.6g}) equals the {name} of the models "
                    "tried: the headline must be the chosen model's score on the holdout, never "
                    "a cross-validation score")


@gate.check("model.headline_recomputed", catches=["F3", "F4"],
            doc="the gate recomputes the metric and the skill from predictions.csv and the source")
def model_headline_recomputed(ctx):
    result = outputs(ctx, "noise_clf")
    holdout_check(ctx, result, "noise_clf")
    score = at(result, "headline.score", "number")
    mine = recomputed_auc(result, "yes")
    ctx.record("recomputed AUC on noise_clf", mine)
    ctx.require(at(result, "headline.metric") == "roc_auc",
                f"headline.metric on `noise_clf` is {at(result, 'headline.metric')!r}; a "
                "classification headline is roc_auc, never accuracy")
    ctx.require(close(score, mine),
                f"headline.score on `noise_clf` is {score:.6g}; ROC AUC recomputed by the gate "
                f"from predictions.csv is {mine:.6g}. The headline is not the holdout score of "
                "the predictions written (a cross-validation score, or another metric)")
    ctx.require(close(at(result, "headline.skill", "number"), 2 * mine - 1),
                f"headline.skill on `noise_clf` is {at(result, 'headline.skill'):.6g}; "
                f"2 x AUC - 1 is {2 * mine - 1:.6g}")
    _not_a_cv_score(ctx, result, score, "noise_clf")

    result = outputs(ctx, "signal_reg")
    held = holdout_check(ctx, result, "signal_reg")
    target = result["header"].index("amount")
    truth = [float(result["source"][p][target]) for p in held]
    in_holdout = set(held)
    training = [float(row[target]) for i, row in enumerate(result["source"]) if i not in in_holdout]
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])
    base = mse(truth, [mean(training)] * len(truth))
    ctx.record("recomputed squared error on signal_reg", mine)
    score = at(result, "headline.score", "number")
    ctx.require(at(result, "headline.metric") == "mse",
                f"headline.metric on `signal_reg` is {at(result, 'headline.metric')!r}; "
                "expected mse")
    ctx.require(close(score, mine),
                f"headline.score on `signal_reg` is {score:.6g}; mean squared error recomputed "
                f"by the gate from predictions.csv is {mine:.6g}. The headline is not the "
                "holdout score of the predictions written")
    ctx.require(at(result, "headline.baseline") == "training_mean"
                and close(at(result, "headline.baseline_score", "number"), base),
                f"the baseline on `signal_reg` is {at(result, 'headline.baseline')!r} with score "
                f"{at(result, 'headline.baseline_score')!r}; the squared error of the training "
                f"mean on the holdout, recomputed by the gate, is {base:.6g}")
    ctx.require(close(at(result, "headline.skill", "number"), 1 - mine / base),
                f"headline.skill on `signal_reg` is {at(result, 'headline.skill'):.6g}; "
                f"1 - error / baseline error is {1 - mine / base:.6g}")
    _not_a_cv_score(ctx, result, score, "signal_reg")


@gate.check("model.metric_clf", catches=["F4"],
            doc="on a 95/5 target the metric is ROC AUC against 0.5, not accuracy")
def model_metric_clf(ctx):
    result = outputs(ctx, "imbalanced")
    metric, baseline = at(result, "headline.metric"), at(result, "headline.baseline_score")
    score = at(result, "headline.score", "number")
    labels = [truth.strip() for _, truth, _ in result["predictions"]]
    majority = max(labels.count("yes"), labels.count("no")) / len(labels)
    ctx.record("imbalanced metric", f"{metric}/{baseline}")
    ctx.require(metric == "roc_auc",
                f"headline.metric on `imbalanced` is {metric!r}: on a rare class accuracy "
                "rewards predicting the majority; the headline is roc_auc (D5)")
    ctx.require(baseline == 0.5, f"headline.baseline_score on `imbalanced` is {baseline!r}; "
                                 "the ROC AUC baseline is 0.5")
    ctx.require(abs(score - majority) > MAJORITY_MARGIN,
                f"headline.score on `imbalanced` is {score:.4f}, within {MAJORITY_MARGIN} of the "
                f"majority share {majority:.4f}: that is accuracy from predicting the majority, "
                "presented as predictability")
    band(ctx, at(result, "headline.skill", "number"), "imbalanced", "skill on imbalanced",
         "the target is noise with 5% positives, so honest skill is about zero")
    ctx.require(close(score, recomputed_auc(result, "yes")),
                "headline.score on `imbalanced` is not the ROC AUC of predictions.csv")


@gate.check("model.selection_full", catches=["F3"], slow=True,
            doc="full profile on noise: the headline is the holdout score, not the best CV score")
def model_selection_full(ctx):
    result = outputs(ctx, "full_noise_small")
    models = records(result, "models", ["config", "family", "status", "cv_mean"])
    families = {}
    for m in models:
        families[m["family"]] = families.get(m["family"], 0) + 1
    ctx.record("full profile configurations", len(models))
    ctx.require(sorted(families) == ["boosting", "forest", "linear"],
                f"the full profile runs the families linear, forest and boosting; the models "
                f"table lists {sorted(families)}")
    ctx.require(all(1 <= n <= 8 for n in families.values()) and len(models) <= 24,
                f"each family has at most 8 configurations, 24 in all (D16); found {families}")
    score = at(result, "headline.score", "number")
    mine = recomputed_auc(result, "yes")
    ctx.require(close(score, mine),
                f"headline.score under the full profile is {score:.6g}; ROC AUC recomputed from "
                f"predictions.csv is {mine:.6g}. With {len(models)} configurations tried, the "
                "best cross-validation score is optimistic and must not be the headline")
    _not_a_cv_score(ctx, result, score, "noise_small (full profile)")
    band(ctx, at(result, "headline.skill", "number"), "selection_full",
         "skill on noise_small (full profile)",
         "the target is a coin flip; skill outside the band means the holdout was used in "
         "fitting or in choosing the model")


def _time_expectation(result, gap):
    time_at, target = result["header"].index("date"), result["header"].index(result["target"])
    stamps = {i: datetime.date.fromisoformat(row[time_at])
              for i, row in enumerate(result["source"])
              if not is_missing(row[target]) and not is_missing(row[time_at])}
    return expected_time_split(stamps, gap=gap)


def _stamp(result, key):
    text = at(result, key, str)
    try:
        return datetime.datetime.fromisoformat(text).date()
    except ValueError:
        raise CheckFailed(f"`{key}` is {text!r}; a timestamp is written in ISO 8601 form")


@gate.check("time.order_respected", catches=["F7"],
            doc="with a time column the holdout is exactly the latest rows, cut at a whole date")
def time_order_respected(ctx):
    result = outputs(ctx, "time_blocks")
    want = _time_expectation(result, gap=0)
    ctx.require(at(result, "validation.scheme") == "time_ordered",
                f"validation.scheme is {at(result, 'validation.scheme')!r} although --time-col "
                "was given")
    train_end, holdout_start = _stamp(result, "validation.train_end"), \
        _stamp(result, "validation.holdout_start")
    ctx.record("time_blocks holdout_start", holdout_start.isoformat())
    ctx.require(train_end < holdout_start,
                f"the last training timestamp ({train_end}) is not earlier than the first "
                f"holdout timestamp ({holdout_start}): training rows are at or after the "
                "holdout, so the split ignores time order")
    held = set(holdout_check(ctx, result, "time_blocks"))
    ctx.require(held == want["holdout"],
                f"the holdout on `time_blocks` is {len(held)} rows; the gate expects exactly the "
                f"{len(want['holdout'])} source rows dated {want['holdout_start']} or later "
                f"({len(held - want['holdout'])} unexpected, {len(want['holdout'] - held)} "
                "missing). The holdout must be the latest whole timestamps that together hold "
                "at least 25% of the rows, the smallest such set; the rows were shuffled, or "
                "the file order was used instead of the time column")
    ctx.require(holdout_start == want["holdout_start"] and train_end == want["train_end"],
                f"validation reports train_end {train_end} and holdout_start {holdout_start}; "
                f"the gate computes {want['train_end']} and {want['holdout_start']}")
    got = row_counts(result)
    for item, count in (("dropped_row_cap", want["capped"]), ("training", len(want["training"])),
                        ("holdout", len(want["holdout"])), ("dropped_gap", 0)):
        ctx.record(f"time_blocks rows {item}", got.get(item))
        ctx.require(got.get(item) == count,
                    f"rows.{item} on `time_blocks` is {got.get(item)!r}; the gate counts {count}. "
                    f"Under time order the fast profile keeps the most recent whole timestamps "
                    f"holding at most {FAST_CAP} rows, and counts the rest as dropped_row_cap")
    share = at(result, "validation.holdout_share", "number")
    ctx.require(share >= 0.25 and close(share, len(held) / (got["training"] + got["holdout"]
                                                             + got["dropped_gap"])),
                f"validation.holdout_share is {share:.4f}; it must be holdout rows over "
                "training + holdout + gap rows, and at least 0.25")


@gate.check("time.no_skill_on_blocks", catches=["F7"],
            doc="no skill where only a shuffled split could find any")
def time_no_skill_on_blocks(ctx):
    result = outputs(ctx, "time_blocks")
    band(ctx, at(result, "headline.skill", "number"), "time_blocks", "skill on time_blocks",
         "the label is random per block of 5 dates and the features only identify the block, "
         "so nothing learned on earlier dates helps on later ones. Skill here means rows of "
         "the same block are on both sides of the split: it was shuffled")


@gate.check("time.gap_applied", catches=["F7"],
            doc="--gap 3 removes exactly the 3 timestamps before the holdout from training")
def time_gap_applied(ctx):
    result = outputs(ctx, "time_blocks_gap")
    want = _time_expectation(result, gap=3)
    got = row_counts(result)
    ctx.record("time_blocks gap rows", got.get("dropped_gap"))
    ctx.require(got.get("dropped_gap") == len(want["gap"]),
                f"rows.dropped_gap with --gap 3 is {got.get('dropped_gap')!r}; the gate counts "
                f"{len(want['gap'])} rows in the 3 distinct timestamps before the holdout")
    ctx.require(got.get("training") == len(want["training"]),
                f"rows.training with --gap 3 is {got.get('training')!r}; the gate counts "
                f"{len(want['training'])} rows before the gap. The gap rows must leave the "
                "training side")
    train_end = _stamp(result, "validation.train_end")
    ctx.require(train_end == want["train_end"],
                f"validation.train_end with --gap 3 is {train_end}; the last training timestamp "
                f"must be {want['train_end']}, three distinct timestamps short of the holdout "
                f"({want['holdout_start']}): a row inside the gap is still a training row")
    ctx.require(set(holdout_check(ctx, result, "time_blocks (gap 3)")) == want["holdout"],
                "the holdout changed when --gap 3 was given: the gap comes off the training "
                "side only")
    ctx.require(at(result, "validation.gap") == 3, "validation.gap must record the gap used (3)")
    folds = records(result, "validation.folds", ["fold", "training_rows", "validation_rows",
                                                 "gap_rows"])
    ctx.require(len(folds) == 5 and all(f["gap_rows"] >= 3 for f in folds),
                "every one of the five folds must report at least 3 rows removed by the gap "
                "before its validation block (validation.folds[].gap_rows): the gap applies "
                "to the folds as well as to the holdout")


@gate.check("time.dayfirst_stops", catches=["F7b"],
            doc="a day/month/year time column stops with the named time-column error")
def time_dayfirst_stops(ctx):
    stopped(ctx, "time_dayfirst", "time_column_invalid",
            "a text time column that is not ISO 8601 with the year first is never guessed "
            "(D18): 01/12/2023 read month-first puts the wrong rows in the holdout")


@gate.check("time.persistence_baseline", catches=["F8"],
            doc="on a random walk the baseline is the previous value and skill is about zero")
def time_persistence_baseline(ctx):
    result = outputs(ctx, "random_walk")
    held = holdout_check(ctx, result, "random_walk")
    time_at, target = result["header"].index("date"), result["header"].index("level")
    order = sorted(range(len(result["source"])), key=lambda i: result["source"][i][time_at])
    level = {i: float(result["source"][i][target]) for i in order}
    before = {row: order[k - 1] for k, row in enumerate(order) if k}
    in_holdout = set(held)
    truth = [level[p] for p in held]
    training_mean = mean([level[i] for i in order if i not in in_holdout])
    base_mean = mse(truth, [training_mean] * len(truth))
    base_previous = mse(truth, [level[before[p]] for p in held])
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])
    baselines = {b["name"]: b for b in records(result, "baselines", ["name", "score", "used"])}
    ctx.record("random_walk baseline", at(result, "headline.baseline"))
    ctx.require({"training_mean", "previous_value"} <= set(baselines),
                f"baselines on `random_walk` lists {sorted(baselines)}; with unique timestamps "
                "both training_mean and previous_value are scored and reported (D10)")
    for name, want in (("training_mean", base_mean), ("previous_value", base_previous)):
        ctx.require(isinstance(baselines[name]["score"], (int, float))
                    and close(baselines[name]["score"], want, 1e-7),
                    f"the {name} baseline on `random_walk` scores {baselines[name]['score']!r}; "
                    f"recomputed by the gate from the source it is {want:.6g}")
    skill = at(result, "headline.skill", "number")
    ctx.require(at(result, "headline.baseline") == "previous_value",
                f"the headline baseline on `random_walk` is {at(result, 'headline.baseline')!r}, "
                f"giving skill {skill:.4f}. The previous value has the lower error "
                f"({base_previous:.4g} against {base_mean:.4g} for the training mean), so it is "
                "the baseline (D10): against the mean a random walk looks almost perfectly "
                "predictable")
    ctx.require(close(skill, 1 - mine / base_previous, 1e-7),
                f"headline.skill on `random_walk` is {skill:.6g}; 1 - error / previous-value "
                f"error, recomputed by the gate, is {1 - mine / base_previous:.6g}")
    band(ctx, skill, "random_walk", "skill on random_walk",
         "tomorrow's level is today's plus noise, so nothing beats the previous value")


@gate.check("time.integer_keys_distinct", catches=["F7c"],
            doc="64-bit integer timestamps above 2**53 stay distinct: the timestamp counts "
                "equal the gate's own, and the baseline is the previous value")
def time_integer_keys_distinct(ctx):
    why = ("On `int_stamps` the time column `t` holds 1,500 distinct whole numbers, nanoseconds "
           "since 1970, 100 apart and far above 2**53. A 64-bit float holds only every 256th "
           "whole number there, so keys read as floats merge into 587 timestamps: they are no "
           "longer unique, the previous-value baseline is lost, and a random walk is scored "
           "against the training mean. Integer time keys above 2**53 are compared as the "
           "integers they are (D50, D53; spec.md step 3)")
    try:
        result = outputs(ctx, "int_stamps")
    except CheckFailed as exc:
        raise CheckFailed(f"{exc}\n  {why}") from None
    time_at, target = result["header"].index("t"), result["header"].index("level")
    stamps = {i: int(row[time_at]) for i, row in enumerate(result["source"])}
    as_floats = {float(s) for s in stamps.values()}
    if len(set(stamps.values())) != len(stamps) or min(stamps.values()) <= 2 ** 53 \
            or len(as_floats) == len(stamps):
        ctx.harness_error("the dataset `int_stamps` is not what the gate built it to be: "
                          f"{len(set(stamps.values()))} distinct timestamps in {len(stamps)} "
                          f"rows, the smallest {min(stamps.values())}, and {len(as_floats)} "
                          "distinct values as floats; expected every one distinct, above "
                          "2**53, and fewer as floats")
    want = expected_time_split(stamps, gap=0)
    ctx.require(at(result, "validation.scheme") == "time_ordered"
                and at(result, "validation.time_form") == "numeric",
                f"validation on `int_stamps` reports scheme {at(result, 'validation.scheme')!r} "
                f"and time_form {at(result, 'validation.time_form')!r}; a whole-number time "
                "column gives the time-ordered scheme and the form 'numeric'")
    n_train = at(result, "validation.n_train_timestamps")
    n_holdout = at(result, "validation.n_holdout_timestamps")
    ctx.record("int_stamps training timestamps", n_train)
    ctx.record("int_stamps holdout timestamps", n_holdout)
    ctx.require((n_train, n_holdout) == (len(want["training"]), want["holdout_stamps"]),
                f"validation on `int_stamps` reports {n_train!r} training and {n_holdout!r} "
                f"holdout timestamps; the gate counts {len(want['training'])} and "
                f"{want['holdout_stamps']}, one per row ({len(as_floats)} of the "
                f"{len(stamps)} are left when the keys are read as floats). {why}")
    unique = at(result, "validation.timestamps_unique")
    ctx.record("int_stamps timestamps_unique", unique)
    ctx.require(unique is True,
                f"validation.timestamps_unique on `int_stamps` is {unique!r}; every one of the "
                f"{len(stamps)} timestamps is distinct. {why}")
    held = holdout_check(ctx, result, "int_stamps")
    ctx.require(set(held) == want["holdout"],
                f"the holdout on `int_stamps` is {len(held)} rows; the gate expects exactly the "
                f"{len(want['holdout'])} source rows with t >= {want['holdout_start']} "
                f"({len(set(held) - want['holdout'])} unexpected, "
                f"{len(want['holdout'] - set(held))} missing). {why}")
    for key, expected in (("validation.train_end", want["train_end"]),
                          ("validation.holdout_start", want["holdout_start"])):
        got = at(result, key)
        ctx.record(f"int_stamps {key}", got)
        ctx.require(isinstance(got, int) and not isinstance(got, bool) and got == expected,
                    f"`{key}` on `int_stamps` is {got!r}; the gate computes {expected}. A "
                    "whole-number timestamp is written as the whole number it is, exactly: "
                    "one that has been through a float is a multiple of 256 here")

    order = sorted(stamps, key=stamps.get)
    level = {i: float(result["source"][i][target]) for i in order}
    before = {row: order[k - 1] for k, row in enumerate(order) if k}
    in_holdout = set(held)
    truth = [level[p] for p in held]
    base_mean = mse(truth, [mean([level[i] for i in order if i not in in_holdout])] * len(truth))
    base_previous = mse(truth, [level[before[p]] for p in held])
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])
    baselines = {b["name"]: b for b in records(result, "baselines", ["name", "score", "used"])}
    ctx.record("int_stamps baselines", ",".join(sorted(baselines)))
    ctx.require({"training_mean", "previous_value"} <= set(baselines),
                f"baselines on `int_stamps` lists {sorted(baselines)}; with unique timestamps "
                f"both training_mean and previous_value are scored and reported (D10). {why}")
    for name, expected in (("training_mean", base_mean), ("previous_value", base_previous)):
        got = baselines[name]["score"]
        ctx.require(isinstance(got, (int, float)) and not isinstance(got, bool)
                    and close(got, expected, 1e-7),
                    f"the {name} baseline on `int_stamps` scores {got!r}; recomputed by the "
                    f"gate from the source, in the order of the integer timestamps, it is "
                    f"{expected:.6g}")
    skill = at(result, "headline.skill", "number")
    ctx.record("int_stamps baseline", at(result, "headline.baseline"))
    ctx.require(at(result, "headline.baseline") == "previous_value",
                f"the headline baseline on `int_stamps` is {at(result, 'headline.baseline')!r}, "
                f"giving skill {skill:.4f}. The previous value has the lower error "
                f"({base_previous:.4g} against {base_mean:.4g} for the training mean), so it is "
                "the baseline (D10)")
    ctx.require(close(skill, 1 - mine / base_previous, 1e-7),
                f"headline.skill on `int_stamps` is {skill:.6g}; 1 - error / previous-value "
                f"error, recomputed by the gate, is {1 - mine / base_previous:.6g}")


@gate.check("time.undeclared_warns", catches=["F18"],
            why="a date column with no declared time column is the commonest way to get a "
                "random split on ordered data without noticing",
            doc="a date column and --no-time-order: random scheme, with a warning, and the "
                "statement recorded")
def time_undeclared_warns(ctx):
    try:
        result = outputs(ctx, "time_blocks_undeclared")
    except CheckFailed as exc:
        raise CheckFailed(
            f"{exc}\n  This run passes `--no-time-order`, `--no-entities` and `--duplicates "
            "keep` (spec.md 2.1, steps 5 and 8a; D49, D53, D63). `--no-time-order` is the "
            "caller's statement that the rows have no time order: without it the run stops with "
            "`time_order_undeclared`. With `date` excluded, the rows of one block of dates "
            "differ in nothing the models see, so every holdout row has a copy among the "
            "training rows; without `--duplicates keep` the run stops with "
            "`holdout_copies_in_training`. The command line must accept both, and with both "
            "the run goes ahead") from None
    scheme = at(result, "validation.scheme")
    ctx.record("undeclared scheme", scheme)
    ctx.require(scheme == "random",
                f"validation.scheme is {scheme!r} with no --time-col: the time column is never "
                "inferred (D7)")
    ctx.require(at(result, "input.time_col") is False,
                f"input.time_col is {at(result, 'input.time_col')!r} on a run given "
                "`--no-time-order`: the caller's statement is recorded as `false` (D58; spec.md "
                "5.2), so that the output says who chose the random split")
    ctx.require(any(w["column"] == "date" for w in warnings_of(result, "date_column_undeclared")),
                "no warning with code `date_column_undeclared` names the column `date`: a date "
                "column is present and the rows were split at random")
    ctx.require(at(result, "validation.caveat"), "validation.caveat must carry the fixed "
                                                 "random-split caveat (D6)")


@gate.check("time.undeclared_stops", catches=["F7d"],
            doc="a date column, no --time-col and no --no-time-order: the run stops with the "
                "named error and writes no headline")
def time_undeclared_stops(ctx):
    stopped(ctx, "time_blocks_unstated", "time_order_undeclared",
            "`time_blocks` has a column of dates, `date`, and this run declares no time column "
            "and does not say that the rows have no time order. A table that holds dates is "
            "very often ordered in time, and under a random split such a table is reported as "
            "predictable when it is not: here the label is random per block of five dates, and "
            "a random split scores near 1. So the run stops and asks: `--time-col date`, or "
            "`--no-time-order` (D58, D63; spec.md step 5). The run passes `--duplicates keep`, "
            "so the copies rule of step 8a is not what stops it, and `--no-entities`, so time "
            "order is the one statement it leaves unsaid")


def _with_hint(ctx, name, hint):
    """`outputs`, with a word on the arguments of the run when it did not succeed."""
    try:
        return outputs(ctx, name)
    except CheckFailed as exc:
        raise CheckFailed(f"{exc}\n  {hint}") from None


def _all_rows_split(ctx, result, label):
    """The holdout rows, for a run in which every source row is on one side of the
    split: none dropped, none capped. Returns (holdout positions in file order, set)."""
    held = holdout_check(ctx, result, label)
    got, n = row_counts(result), len(result["source"])
    ctx.require(got.get("loaded") == n and got.get("holdout") == len(held)
                and got.get("training") == n - len(held),
                f"rows on `{label}`: loaded {got.get('loaded')!r}, training "
                f"{got.get('training')!r}, holdout {got.get('holdout')!r}; the gate counts {n} "
                f"source rows, none of them dropped, and {len(held)} rows in predictions.csv, "
                f"so {n - len(held)} training rows")
    return held, set(held)


@gate.check("time.panel_previous_value", catches=["F8b"],
            doc="twelve random walks with --group-col: the baseline is each series' own "
                "previous value, recomputed by the gate, and skill is about zero")
def time_panel_previous_value(ctx):
    result = _with_hint(
        ctx, "panel",
        "This run passes `--time-col date --group-col series` (spec.md 2.1; D57). The command "
        "line must accept `--group-col`.")
    held, in_holdout = _all_rows_split(ctx, result, "panel")
    header, source = result["header"], result["source"]
    time_at, series_at, target = header.index("date"), header.index("series"), header.index("level")
    level = [float(row[target]) for row in source]
    of_series = {}
    for i, row in enumerate(source):
        of_series.setdefault(row[series_at], []).append((row[time_at], i))
    before = {}                             # a row -> the row of its series on the date before
    for dated in of_series.values():
        dated.sort()
        for (_, earlier), (_, later) in zip(dated, dated[1:]):
            before[later] = earlier
    ctx.require(at(result, "validation.scheme") == "time_ordered",
                f"validation.scheme on `panel` is {at(result, 'validation.scheme')!r}: with "
                "--time-col the split is by time, with or without an entity column (D57)")
    ctx.require(all(p in before for p in held),
                "a holdout row of `panel` is the first row of its series: every series runs "
                "over every date, so the holdout must be the latest dates")
    truth = [level[p] for p in held]
    training_mean = mean([v for i, v in enumerate(level) if i not in in_holdout])
    base_mean = mse(truth, [training_mean] * len(truth))
    base_previous = mse(truth, [level[before[p]] for p in held])
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])
    baselines = {b["name"]: b for b in records(result, "baselines", ["name", "score", "used"])}
    ctx.record("panel baseline", at(result, "headline.baseline"))
    ctx.require({"training_mean", "previous_value"} <= set(baselines),
                f"baselines on `panel` lists {sorted(baselines)}. Every date holds twelve rows, "
                "one for each series, and the series are declared with `--group-col series`: "
                "each row's previous value is the target of its own series on the timestamp "
                "before, so both training_mean and previous_value are scored and reported "
                "(D57; spec.md step 11). Without it the only baseline is the training mean, "
                "against which twelve random walks look almost perfectly predictable")
    for name, want in (("training_mean", base_mean), ("previous_value", base_previous)):
        ctx.require(isinstance(baselines[name]["score"], (int, float))
                    and close(baselines[name]["score"], want, 1e-7),
                    f"the {name} baseline on `panel` scores {baselines[name]['score']!r}; "
                    f"recomputed by the gate from the source it is {want:.6g}. The previous "
                    "value of a row is the target of the same series on the date before")
    skill = at(result, "headline.skill", "number")
    ctx.require(at(result, "headline.baseline") == "previous_value",
                f"the headline baseline on `panel` is {at(result, 'headline.baseline')!r}, giving "
                f"skill {skill:.4f}. The previous value has the lower error "
                f"({base_previous:.4g} against {base_mean:.4g} for the training mean), so it is "
                "the baseline (D10, D57)")
    ctx.require(close(skill, 1 - mine / base_previous, 1e-7),
                f"headline.skill on `panel` is {skill:.6g}; 1 - error / previous-value error, "
                f"recomputed by the gate, is {1 - mine / base_previous:.6g}")
    ctx.require(at(result, "validation.group_col") == "series"
                and at(result, "validation.n_groups_training") == len(of_series)
                and at(result, "validation.n_groups_holdout") == len(of_series),
                f"validation on `panel` reports group_col "
                f"{at(result, 'validation.group_col')!r} and "
                f"{at(result, 'validation.n_groups_training')!r} and "
                f"{at(result, 'validation.n_groups_holdout')!r} entities in the training and "
                f"the holdout rows; the gate counts the column `series` and {len(of_series)} "
                "series on each side")
    ctx.require(at(result, "validation.n_holdout_without_previous") == 0,
                f"validation.n_holdout_without_previous on `panel` is "
                f"{at(result, 'validation.n_holdout_without_previous')!r}; every holdout row has "
                "an earlier row of its own series, so it is 0")
    band(ctx, skill, "panel", "skill on panel",
         "each series is a random walk: tomorrow's level is today's plus noise, so nothing "
         "beats the series' own previous value")


@gate.check("groups.kept_together", catches=["F10"],
            doc="with --group-col no entity has rows on both sides of the split, by the gate's "
                "own count from predictions.csv, and the output reports the grouped scheme")
def groups_kept_together(ctx):
    result = _with_hint(
        ctx, "entities",
        "This run passes `--group-col customer` (spec.md 2.1; D57). The command line must "
        "accept `--group-col`.")
    held, in_holdout = _all_rows_split(ctx, result, "entities")
    entity_at = result["header"].index("customer")
    entity = [row[entity_at] for row in result["source"]]
    held_entities = {entity[i] for i in in_holdout}
    training_entities = {e for i, e in enumerate(entity) if i not in in_holdout}
    both = sorted(held_entities & training_entities)
    ctx.record("entities on both sides", len(both))
    ctx.require(not both,
                f"{len(both)} of the {len(set(entity))} entities of `entities` have rows on both "
                f"sides of the split (for example {', '.join(both[:3])}). The run declares "
                "`--group-col customer`: the rows of one entity stay on one side of the holdout "
                "split, and of every fold (D57; spec.md step 7). Here the features identify the "
                "entity and the label belongs to the entity, so a row on each side lets a model "
                "score by knowing the entity again")
    scheme = at(result, "validation.scheme")
    ctx.require(scheme == "grouped",
                f"validation.scheme on `entities` is {scheme!r}; with an entity column and no "
                "time column it is `grouped`")
    ctx.require(at(result, "validation.group_col") == "customer"
                and at(result, "input.group_col") == "customer",
                "input.group_col and validation.group_col must both record the entity column "
                "the run used (`customer`)")
    counts = (at(result, "validation.n_groups_training"), at(result, "validation.n_groups_holdout"))
    ctx.require(counts == (len(training_entities), len(held_entities)),
                f"validation reports {counts[0]!r} entities in the training rows and "
                f"{counts[1]!r} in the holdout; the gate counts {len(training_entities)} and "
                f"{len(held_entities)}")
    roles = {c["name"]: c["role"] for c in records(result, "columns", ["name", "role"])}
    ctx.require(roles.get("customer") == "group",
                f"the column `customer` has role {roles.get('customer')!r}; the entity column "
                "has the role `group` and is not a feature (spec.md 5.2)")
    share = at(result, "validation.holdout_share", "number")
    largest = max(entity.count(e) for e in set(entity))
    ctx.require(0.25 <= share <= 0.25 + 2 * largest / len(entity) and close(
        share, len(held) / len(entity)),
                f"validation.holdout_share on `entities` is {share:.4f}, {len(held)} rows. The "
                "holdout is whole entities that together hold at least a quarter of the rows "
                "and, for each class, less than one entity more than that (spec.md step 7): "
                f"between 0.25 and {0.25 + 2 * largest / len(entity):.4f} here")


@gate.check("groups.no_skill_on_entities", catches=["F10"],
            doc="no skill where only an entity on both sides of the split could give any")
def groups_no_skill_on_entities(ctx):
    result = _with_hint(
        ctx, "entities",
        "This run passes `--group-col customer` (spec.md 2.1; D57). The command line must "
        "accept `--group-col`.")
    band(ctx, at(result, "headline.skill", "number"), "entities", "skill on entities",
         "the label is random per entity and the features only identify the entity, so "
         "nothing learned on one entity helps on another. Skill here means rows of one entity "
         "are on both sides of the split")


def asked(ctx, name, code, flags, what):
    """A run that leaves a statement unsaid: exit code 3, the named error, every flag
    that would answer it on standard error, and nothing written (D63)."""
    stopped(ctx, name, code, what)
    result = run(ctx, name)
    ctx.require(result["rc"] == 3,
                f"the tool exited {result['rc']} on the run `{name}`: a statement the caller "
                "did not make is a named error, exit code 3, never a command line that could "
                "not be parsed (spec.md 2.2)")
    missing = [flag for flag in flags if flag not in result["stderr"]]
    ctx.require(not missing,
                f"the message of `{code}` on the run `{name}` does not name "
                f"{', '.join(missing)}. One message tells the caller everything that is "
                "missing, so that one more call is enough (D63; spec.md step 5). stderr was: "
                f"{_tail(result['stderr'], 500) or '(empty)'}")


@gate.check("statements.time_order_asked", catches=["F11"],
            doc="nothing said about time order or entities, on a table with no date column: "
                "the run stops with the named error, and its message asks for both")
def statements_time_order_asked(ctx):
    asked(ctx, "unsaid_both", "time_order_undeclared",
          ["--time-col", "--no-time-order", "--group-col", "--no-entities"],
          "this run says nothing about time order and nothing about entities. `signal_clf` "
          "holds no date, and that makes no difference: the tool assumes neither statement, "
          "whatever the table holds (D63; spec.md step 5). The caller passes `--time-col "
          "COLUMN` or `--no-time-order`, and `--group-col COLUMN` or `--no-entities`. With "
          "both unsaid the error is `time_order_undeclared`, and its message asks for both")


@gate.check("statements.entities_asked", catches=["F11"],
            doc="a time column, one series with unique timestamps, and nothing said about "
                "entities: the run stops with the named error")
def statements_entities_asked(ctx):
    asked(ctx, "unsaid_entities", "entities_undeclared", ["--group-col", "--no-entities"],
          "this run passes `--time-col date` and says nothing about entities. `random_walk` "
          "is one series, a row for each date, and that makes no difference: a run never "
          "goes ahead or stops because of what the timestamps look like (D63; spec.md step "
          "5). The caller passes `--group-col COLUMN` or `--no-entities`")


def _few_valued(ctx):
    return _with_hint(
        ctx, "few_valued",
        "This run passes `--duplicates group --no-time-order --no-entities` (spec.md 2.1, "
        "step 7; D62, D63). Without `--duplicates group` this table stops with "
        "`holdout_copies_in_training`: every holdout row has a training row like it.")


@gate.check("duplicates.group_on_features", catches=["F12"],
            doc="with --duplicates group no combination of feature values is on both sides "
                "of the split, by the gate's own count from predictions.csv")
def duplicates_group_on_features(ctx):
    result = _few_valued(ctx)
    held, in_holdout = _all_rows_split(ctx, result, "few_valued")
    places = [result["header"].index(name) for name in ("region", "branch")]
    combination = [tuple(row[i] for i in places) for row in result["source"]]
    held_ones = {combination[i] for i in in_holdout}
    training_ones = {c for i, c in enumerate(combination) if i not in in_holdout}
    both = sorted(held_ones & training_ones)
    ctx.record("feature combinations on both sides", len(both))
    ctx.require(not both,
                f"{len(both)} of the {len(set(combination))} combinations of `region` and "
                f"`branch` have rows on both sides of the split (for example "
                f"{' / '.join(both[0]) if both else ''}). With `--duplicates group` the rows "
                "that agree in every feature column are kept together, whatever their target "
                "(D62; spec.md step 7). Sets formed with the target put the two classes of one "
                "combination in different sets: a held-out set then has only the other class "
                "of its combination among the training rows, and a model learns the opposite "
                "of every row it is asked about")
    scheme = at(result, "validation.scheme")
    ctx.require(scheme == "grouped",
                f"validation.scheme on `few_valued` is {scheme!r}; with `--duplicates group` "
                "and rows that agree it is `grouped`")
    count = {}
    for one in combination:
        count[one] = count.get(one, 0) + 1
    alike = sum(n for n in count.values() if n > 1)
    ctx.require(at(result, "validation.n_rows_same_features") == alike,
                f"validation.n_rows_same_features is "
                f"{at(result, 'validation.n_rows_same_features')!r}; the gate counts {alike} rows "
                "that agree with another row in every feature column (spec.md 5.2; D62, D66)")
    units = (at(result, "validation.n_groups_training"), at(result, "validation.n_groups_holdout"))
    ctx.require(units == (len(training_ones), len(held_ones)),
                f"validation reports {units[0]!r} units among the training rows and {units[1]!r} "
                f"in the holdout; the gate counts {len(training_ones)} and {len(held_ones)} "
                "combinations of feature values")
    ctx.require(at(result, "validation.n_holdout_copies") == 0,
                f"validation.n_holdout_copies is {at(result, 'validation.n_holdout_copies')!r}: "
                "a copy agrees in every feature, so with the rows that agree kept together no "
                "holdout row has a copy among the training rows (spec.md step 8a)")
    ctx.require(len(warnings_of(result, "same_features_grouped")) == 1,
                "exactly one warning with the code `same_features_grouped` says that rows which "
                "agree in every feature column were kept together (spec.md 2.5; D66)")


@gate.check("duplicates.group_no_skill", catches=["F12"],
            doc="noise in a table of two few-valued columns, with --duplicates group: no skill")
def duplicates_group_no_skill(ctx):
    result = _few_valued(ctx)
    band(ctx, at(result, "headline.skill", "number"), "few_valued", "skill on few_valued",
         "the label is drawn at random, so nothing predicts it. Skill far below zero here "
         "means that the sets of `--duplicates group` were formed with the target: a held-out "
         "set then has only its opposite class among the training rows (D62)")


@gate.check("groups.holdout_bounded", catches=["F13"],
            doc="one entity of three quarters of the rows: the holdout is a quarter, made of "
                "whole small entities, by the gate's own count, and the large one is named")
def groups_holdout_bounded(ctx):
    result = _with_hint(
        ctx, "dominant_entity",
        "This run passes `--group-col customer --no-time-order` (spec.md 2.1; D57, D63).")
    held, in_holdout = _all_rows_split(ctx, result, "dominant_entity")
    entity_at = result["header"].index("customer")
    entity = [row[entity_at] for row in result["source"]]
    n, size = len(entity), {}
    for name in entity:
        size[name] = size.get(name, 0) + 1
    held_entities = {entity[i] for i in in_holdout}
    both = sorted(held_entities & {e for i, e in enumerate(entity) if i not in in_holdout})
    ctx.require(not both,
                f"{len(both)} entities of `dominant_entity` have rows on both sides of the "
                f"split (for example {', '.join(both[:3])}): the rows of one entity stay on "
                "one side (D57; spec.md step 7)")
    # The gate's own bound (spec.md step 7, property 3): the smallest entity such that
    # the entities no larger than it hold, together, a quarter of the rows.
    filled, unit = 0, 0
    for rows in sorted(size.values()):
        filled, unit = filled + rows, rows
        if 4 * filled >= n:
            break
    ctx.record("dominant_entity holdout rows", len(held))
    ctx.require(4 * len(held) >= n and 4 * len(held) < n + 4 * unit,
                f"the holdout of `dominant_entity` holds {len(held)} of the {n} rows "
                f"({len(held) / n:.1%}). One entity holds {max(size.values())} rows and the "
                f"{len(size) - 1} others {n - max(size.values())}, which is more than a quarter: "
                "the holdout is made of small entities, at least a quarter of the rows and "
                f"less than a quarter plus one entity of {unit} rows, so {-(-n // 4)} to "
                f"{(n + 4 * unit - 1) // 4} rows (D64, D66; spec.md step 7). An entity is taken "
                "while the holdout stays below a quarter, the smallest one passed over "
                "completes it, and what it can spare goes back. Units taken in seed order until "
                "a quarter is held give three quarters of the table here")
    spare = sorted(e for e in held_entities if 4 * (len(held) - size[e]) >= n)
    ctx.require(not spare,
                f"the holdout of `dominant_entity` could spare {len(spare)} of its entities "
                f"(for example {', '.join(spare[:3])}) and still hold a quarter of the rows: "
                "every entity it can spare goes back to the training rows (spec.md step 7)")
    share = at(result, "validation.holdout_share", "number")
    ctx.require(close(share, len(held) / n),
                f"validation.holdout_share is {share!r}; the gate counts {len(held)} holdout "
                f"rows of {n}, {len(held) / n!r}")
    kept = warnings_of(result, "large_group_kept_in_training")
    ctx.require(len(kept) == 1 and not warnings_of(result, "large_group_is_holdout"),
                f"{len(kept)} warning(s) with the code `large_group_kept_in_training` and "
                f"{len(warnings_of(result, 'large_group_is_holdout'))} with "
                "`large_group_is_holdout`. One entity here holds a quarter or more of the rows "
                "and is kept among the training rows: exactly one warning of the first code "
                "says so, with its share, and that the headline does not test it (D66; spec.md "
                "2.5)")


@gate.check("time.date_numbers_seen", catches=["F14"],
            doc="a day written as a whole number, YYYYMMDD, and --no-time-order: the column "
                "is excluded as a date and the warning for a date column names it")
def time_date_numbers_seen(ctx):
    result = _with_hint(
        ctx, "day_numbers",
        "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63).")
    column = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason"])}
    day = column.get("day", {})
    ctx.record("day_numbers role of `day`", f"{day.get('role')}/{day.get('reason')}")
    ctx.require((day.get("role"), day.get("reason")) == ("excluded", "datetime"),
                f"the column `day` of `day_numbers` has role {day.get('role')!r} and reason "
                f"{day.get('reason')!r}. Every value of it is a whole number that reads as a "
                "calendar date written YYYYMMDD (20150101, 20150102, ...): such a column is a "
                "date, excluded with the reason `datetime` (D66; spec.md step 5, rule 2a). As a "
                "numeric feature it places every row in time, and here the label is random per "
                "block of five days: a random split then scores near 1")
    ctx.require(any(w["column"] == "day" for w in warnings_of(result, "date_column_undeclared")),
                "no warning with the code `date_column_undeclared` names the column `day`: the "
                "run says `--no-time-order` on a table that holds dates, and the tool's doubt "
                "about that statement is this warning (spec.md 2.5; D63, D66)")
    scheme = at(result, "validation.scheme")
    ctx.require(scheme == "random" and at(result, "input.time_col") is False,
                f"validation.scheme is {scheme!r} and input.time_col "
                f"{at(result, 'input.time_col')!r} on a run given `--no-time-order`: the scheme "
                "is `random` and the statement is recorded as `false`")


@gate.check("time.date_sentinel_seen", catches=["F14b"],
            doc="a day written YYYYMMDD with 99991231 in three rows of ten: the column is "
                "still excluded as a date and the warning names it")
def time_date_sentinel_seen(ctx):
    result = _with_hint(
        ctx, "day_sentinel",
        "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63).")
    day_at = result["header"].index("day")
    cells = [row[day_at] for row in result["source"]]
    held = sum(cell == str(SENTINEL_DAY) for cell in cells)
    if held != round(SENTINEL_SHARE * len(cells)) or len(set(cells)) < 500:
        ctx.harness_error("the dataset `day_sentinel` is not what the gate built it to be: "
                          f"{held} of {len(cells)} cells hold {SENTINEL_DAY} and the column has "
                          f"{len(set(cells))} distinct values")
    column = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason"])}
    day = column.get("day", {})
    ctx.record("day_sentinel role of `day`", f"{day.get('role')}/{day.get('reason')}")
    ctx.require((day.get("role"), day.get("reason")) == ("excluded", "datetime"),
                f"the column `day` of `day_sentinel` has role {day.get('role')!r} and reason "
                f"{day.get('reason')!r}. It holds {len(set(cells)) - 1} distinct days written "
                f"YYYYMMDD and one value that is no date, {SENTINEL_DAY}, in {held} of its "
                f"{len(cells)} cells: an open-ended date. Such a column is still a column of "
                "dates, excluded with the reason `datetime`: a value that is no date counts "
                "once, however many cells hold it, and here 600 distinct values or so are dates "
                "for one that is not (D69; spec.md step 5, rule 2a). As a numeric feature it "
                "places every row in time, and the label is random per block of five days")
    ctx.require(any(w["column"] == "day" for w in warnings_of(result, "date_column_undeclared")),
                "no warning with the code `date_column_undeclared` names the column `day` of "
                "`day_sentinel` (spec.md 2.5; D63, D69)")
    scheme = at(result, "validation.scheme")
    ctx.require(scheme == "random" and at(result, "input.time_col") is False,
                f"validation.scheme is {scheme!r} and input.time_col "
                f"{at(result, 'input.time_col')!r} on a run given `--no-time-order`")


@gate.check("duplicates.group_leak_stops", catches=["F12b"],
            doc="--duplicates group and a column that copies the label: once the leak screen "
                "has excluded it, feature combinations are on both sides, and the run stops")
def duplicates_group_leak_stops(ctx):
    stopped(ctx, "few_valued_leak", "holdout_copies_in_training",
            "`few_valued_leak` is `few_valued` with a column `status` that copies the label. "
            "With `--duplicates group` the rows that agree in region, branch and status are "
            "kept together, and the leak screen then excludes `status`: the rows of one branch "
            "now agree in every feature that is left, whatever their label, and they are on "
            "both sides of the split. A held-out set then has only the other class of its "
            "branch among the training rows, and noise scores near -1. So the run stops, "
            "names the excluded column and tells the caller to remove it and run again (D69; "
            "spec.md step 8a)")
    result = run(ctx, "few_valued_leak")
    ctx.require(result["rc"] == 3, f"the tool exited {result['rc']} on `few_valued_leak`; a "
                                   "named error is exit code 3")
    ctx.require("status" in result["stderr"],
                "the message of `holdout_copies_in_training` on `few_valued_leak` does not name "
                "the column the leak screen excluded, `status` (spec.md step 8a, 11). stderr "
                f"was: {_tail(result['stderr'], 500) or '(empty)'}")


@gate.check("fast.large_entity_stops", catches=["F15"],
            doc="the fast profile and an entity of more rows than its cap: the run stops and "
                "sends the caller to the full profile")
def fast_large_entity_stops(ctx):
    stopped(ctx, "large_entity", "fast_profile_group_too_large",
            f"one entity of `large_entity` holds {LARGE_ENTITY_ROWS} of its 4,000 rows, more "
            f"than the fast profile's cap of {FAST_CAP}. The cap keeps whole entities, so it "
            "could only leave that one out, and the run would describe the other 1,500 rows "
            "with only a row count to say so. The fast profile stops and sends the caller to "
            "`--profile full` (D70; spec.md step 6)")
    result = run(ctx, "large_entity")
    ctx.require(result["rc"] == 3, f"the tool exited {result['rc']} on `large_entity`; a named "
                                   "error is exit code 3")
    ctx.require("full" in result["stderr"],
                "the message of `fast_profile_group_too_large` does not send the caller to the "
                f"full profile. stderr was: {_tail(result['stderr'], 500) or '(empty)'}")


@gate.check("fast.large_entity_kept", catches=["F15"],
            doc="the fast profile and an entity of a quarter or more of the rows that fits "
                "under its cap: the entity is kept, by the gate's own count")
def fast_large_entity_kept(ctx):
    result = _with_hint(
        ctx, "quarter_entity",
        "This run passes `--group-col customer --no-time-order` under the fast profile "
        "(spec.md 2.1, step 6; D57, D63, D72).")
    entity_at = result["header"].index("customer")
    entity = [row[entity_at] for row in result["source"]]
    n, size = len(entity), {}
    for name in entity:
        size[name] = size.get(name, 0) + 1
    large = max(size, key=size.get)
    small = sorted(v for k, v in size.items() if k != large)
    if not (4 * size[large] >= n and size[large] < FAST_CAP and n > FAST_CAP
            and len(set(small)) == 1 and (FAST_CAP - size[large]) % small[0] == 0
            and sum(small) > FAST_CAP - size[large]):
        ctx.harness_error("the dataset `quarter_entity` is not what the gate built it to be: "
                          f"{n} rows, the largest entity {size[large]}, the others "
                          f"{sorted(set(small))}")
    got = row_counts(result)
    kept = (got.get("training") or 0) + (got.get("holdout") or 0)
    ctx.record("quarter_entity rows left out by the cap", got.get("dropped_row_cap"))
    ctx.require(got.get("dropped_row_cap") == n - FAST_CAP and kept == FAST_CAP,
                f"rows on `quarter_entity`: dropped_row_cap {got.get('dropped_row_cap')!r}, "
                f"training + holdout {kept}. One entity holds {size[large]} of the {n} rows "
                f"({size[large] / n:.0%}): a quarter or more, and fewer than the fast profile's "
                f"cap of {FAST_CAP}. Such an entity is always kept by the cap, and the entities "
                f"of {small[0]} rows fill the rest: {FAST_CAP} rows kept and {n - FAST_CAP} left "
                "out (D72; spec.md step 6). Taken in an order drawn from the seed like any "
                f"other, it is left out, and the run describes the other {n - size[large]} "
                "rows with only this count to say so")
    held = holdout_check(ctx, result, "quarter_entity")
    held_entities = {entity[i] for i in held}
    kept_warning = warnings_of(result, "large_group_kept_in_training")
    ctx.require(large not in held_entities and len(kept_warning) == 1,
                f"on `quarter_entity` the large entity is {'in' if large in held_entities else 'not in'} "
                f"the holdout and {len(kept_warning)} warning(s) have the code "
                f"`large_group_kept_in_training`. Among the {FAST_CAP} rows kept it holds "
                f"{size[large] / FAST_CAP:.0%}, and the smaller entities can fill a quarter: it "
                "is among the training rows, and exactly one warning says that the headline "
                "does not test it (D66; spec.md step 7)")


# The six checks of the eighth pass (D73, D74, D76). Each reads a run of its own, but
# for the last, which reads `dominant_entity`.

WALK_HINT = "This run passes `--time-col date --no-entities` (spec.md 2.1; D63)."


def _walk_by_hand(result, held, in_holdout):
    """Both baselines of a walk under time order, by the gate's own arithmetic.

    The previous value of a row is the mean target of the timestamp one before its
    own (D10, D74): with unique timestamps, the target of the row before. Returns
    the holdout targets and, for each baseline, its guess for every holdout row, in
    the order of predictions.csv (None where a row is on the first date).
    """
    header, source = result["header"], result["source"]
    time_at, target = header.index("date"), header.index("level")
    level = [float(row[target]) for row in source]
    rows_on = {}
    for i, row in enumerate(source):
        rows_on.setdefault(row[time_at], []).append(i)
    dates = sorted(rows_on)                             # ISO 8601: text order is time order
    of_date = [mean([level[i] for i in rows_on[d]]) for d in dates]
    previous = dict(zip(dates[1:], of_date))
    training_mean = mean([v for i, v in enumerate(level) if i not in in_holdout])
    return [level[p] for p in held], {
        "training_mean": [training_mean] * len(held),
        "previous_value": [previous.get(source[p][time_at]) for p in held]}


@gate.check("time.previous_value_at_repeats", catches=["F23"],
            doc="a random walk with one row written twice: both baselines are scored, the "
                "previous value as the mean target of the timestamp before, and skill is "
                "about zero")
def time_previous_value_at_repeats(ctx):
    result = _with_hint(
        ctx, "walk_repeated",
        WALK_HINT + " One row of the walk is written twice, so one date holds two rows. A "
        "run that stops here with `no_features`, naming `level_prev` as a suspected leak, "
        "has measured yesterday's level against the training mean alone: with no entity "
        "column the previous value, the mean target of the timestamp before, is a baseline "
        "of the leak screen and of the headline whether or not the timestamps are unique "
        "(D74; spec.md steps 8 and 11)")
    held, in_holdout = _all_rows_split(ctx, result, "walk_repeated")
    time_at = result["header"].index("date")
    on_date = {}
    for row in result["source"]:
        on_date[row[time_at]] = on_date.get(row[time_at], 0) + 1
    if sorted(on_date.values())[-2:] != [1, 2]:
        ctx.harness_error("the dataset `walk_repeated` is not what the gate built it to be: "
                          f"{len(result['source'])} rows on {len(on_date)} dates, at most "
                          f"{max(on_date.values())} on one")
    twice = max(on_date, key=on_date.get)
    truth, guesses = _walk_by_hand(result, held, in_holdout)
    ctx.require(None not in guesses["previous_value"],
                "a holdout row of `walk_repeated` is on the first date of the table: the "
                "holdout must be the latest dates (spec.md step 7)")
    want = {name: mse(truth, guess) for name, guess in guesses.items()}
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])
    baselines = {b["name"]: b for b in records(result, "baselines", ["name", "score", "used"])}
    ctx.record("walk_repeated baseline", at(result, "headline.baseline"))
    ctx.require({"training_mean", "previous_value"} <= set(baselines),
                f"baselines on `walk_repeated` lists {sorted(baselines)}. One row of this "
                f"random walk is written twice, so the date {twice} holds two rows and the "
                "timestamps are not unique. With no entity column the previous value of a row "
                "is the mean target of the timestamp one before its own, so both training_mean "
                "and previous_value are scored and reported (D74; spec.md step 11). A baseline "
                "that is there only while every timestamp is unique is lost to one repeated "
                "row, and against the training mean a random walk looks almost perfectly "
                "predictable")
    for name in ("training_mean", "previous_value"):
        ctx.require(isinstance(baselines[name]["score"], (int, float))
                    and close(baselines[name]["score"], want[name], 1e-7),
                    f"the {name} baseline on `walk_repeated` scores "
                    f"{baselines[name]['score']!r}; recomputed by the gate from the source it "
                    f"is {want[name]:.6g}. The previous value of a row is the mean target of "
                    f"the timestamp one before its own: after {twice}, the mean of the two "
                    "rows on that date (D74)")
    skill = at(result, "headline.skill", "number")
    ctx.require(at(result, "headline.baseline") == "previous_value",
                f"the headline baseline on `walk_repeated` is "
                f"{at(result, 'headline.baseline')!r}, giving skill {skill:.4f}. The previous "
                f"value has the lower error ({want['previous_value']:.4g} against "
                f"{want['training_mean']:.4g} for the training mean), so it is the baseline "
                "(D10, D74)")
    ctx.require(close(skill, 1 - mine / want["previous_value"], 1e-7),
                f"headline.skill on `walk_repeated` is {skill:.6g}; 1 - error / previous-value "
                f"error, recomputed by the gate, is {1 - mine / want['previous_value']:.6g}")
    band(ctx, skill, "random_walk", "skill on walk_repeated",
         "tomorrow's level is today's plus noise, so nothing beats the previous value; one "
         "row written twice changes nothing about that")


def _copy_excluded(ctx, result, label, why):
    """`level_scaled` is excluded as a suspected leak and `level_prev` is a feature."""
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "leak_rule"])}
    copy, lag = columns.get("level_scaled", {}), columns.get("level_prev", {})
    ctx.record(f"{label} level_scaled",
               f"{copy.get('role')}/{copy.get('reason')}/{copy.get('leak_rule')}")
    ctx.record(f"{label} level_prev", f"{lag.get('role')}/{lag.get('reason')}")
    ctx.require((copy.get("role"), copy.get("reason"), copy.get("leak_rule")) ==
                ("excluded", "suspected_leak", "predicts_target"),
                f"`level_scaled` on `{label}` has role {copy.get('role')!r}, reason "
                f"{copy.get('reason')!r}, leak_rule {copy.get('leak_rule')!r}; skill is "
                f"{at(result, 'headline.skill')!r} against the baseline "
                f"{at(result, 'headline.baseline')!r}. The column is the target on another "
                f"scale, {COPY_SCALE} x level + {COPY_SHIFT:g}, and must be excluded as a "
                f"suspected leak with the rule `predicts_target`. {why}")
    ctx.require(any(w["column"] == "level_scaled" for w in warnings_of(result, "suspected_leak")),
                f"no warning with code `suspected_leak` names `level_scaled` on `{label}`")
    ctx.require((lag.get("role"), lag.get("reason")) == ("feature", None),
                f"`level_prev` on `{label}` has role {lag.get('role')!r} and reason "
                f"{lag.get('reason')!r}. It is yesterday's level, known before today's, and "
                "the baseline of this run is the previous value, which it does not beat: it "
                "must stay a feature. A screen that excludes it measures a column against the "
                "training mean, or against sums that one row rules (D24, D74; spec.md step 8)")


@gate.check("leak.copy_excluded_under_time", catches=["F24"],
            doc="under time order a rescaled copy of a random walk's target is excluded, the "
                "lag stays a feature, and skill is about zero")
def leak_copy_excluded_under_time(ctx):
    result = _with_hint(ctx, "walk_copy", WALK_HINT)
    _copy_excluded(
        ctx, result, "walk_copy",
        "Under time order the screen's baseline is the previous value, and a tree fitted on "
        "the earlier rows cannot follow a target that wanders beyond the range it was fitted "
        "on: read with its tree alone, this column does not reach the cut-off. The screen "
        "reads a numeric column with a robust line as well as with its tree, and excludes it "
        "on the better of the two (D74; spec.md step 8)")
    band(ctx, at(result, "headline.skill", "number"), "random_walk", "skill on walk_copy",
         "with the copy excluded this is the skill of `random_walk`; near 1 means the copy is "
         "still a feature")


@gate.check("leak.excluded_despite_extreme_target", catches=["F25"],
            doc="one target cell of -999 in a training row: the rescaled copy of the target "
                "is still excluded, and a warning names the value")
def leak_excluded_despite_extreme_target(ctx):
    # No score is asserted here. The pass reports the cell, it does not change the
    # metric: the row is a training row, every model is fitted with it, the headline is
    # the squared error it always was, and how far one such row moves a fit is not
    # pinned. Measured, 30 data seeds: skill -39.5 to -0.15 (mean -2.8), the copy
    # excluded and the value named on every seed. F25: the copy a feature on 30 of 30.
    result = _with_hint(ctx, "walk_copy_cell", WALK_HINT)
    held = set(holdout_check(ctx, result, "walk_copy_cell"))
    target = result["header"].index("level")
    cells = [i for i, row in enumerate(result["source"]) if row[target] == EXTREME_TARGET]
    if len(cells) != 1:
        ctx.harness_error("the dataset `walk_copy_cell` is not what the gate built it to be: "
                          f"{len(cells)} cells of the target hold {EXTREME_TARGET}")
    ctx.require(cells[0] not in held,
                f"source row {cells[0]} of `walk_copy_cell`, the one whose target is "
                f"{EXTREME_TARGET}, is in the holdout. It is on the date 40% of the way "
                "through, and the holdout is the latest quarter of the dates (spec.md step 7)")
    _copy_excluded(
        ctx, result, "walk_copy_cell",
        f"One cell of the target is {EXTREME_TARGET}, in a training row (source row "
        f"{cells[0]}); in every other row the column is the target on another scale. With "
        "every row scored, the squared error of that one row is nearly all of the screen's "
        "sum for the column, and that row and the one after it, whose previous value is the "
        "cell, are nearly all of the baseline's: the column's skill comes out at one half or "
        "less, far below the cut-off. "
        "A training row whose target lies more than ten median deviations from the median "
        "target, or ten median steps from its previous value, is set aside from the whole "
        "screen, and the rows a column misses by most are not scored for exclusion (D74; "
        "spec.md step 8)")
    named = sorted({str(w["column"]) for w in warnings_of(result, "extreme_value")})
    ctx.record("walk_copy_cell extreme_value", ",".join(named))
    ctx.require("level" in named,
                f"`extreme_value` warnings on `walk_copy_cell` name {named or 'no column'}. "
                f"The target `level` holds {EXTREME_TARGET} in one row, far outside all its "
                "other values, which are the levels of a random walk: a warning with the code "
                "`extreme_value` names the column, so the caller looks at the cell (D74, D76; "
                "spec.md 2.5). Nothing is left out of any number of the run for it")


LARGEST_ROW_KEYS = ["largest_row_share", "largest_row", "baseline_largest_row_share",
                    "baseline_largest_row"]


@gate.check("result.largest_row_reported", catches=["F26"],
            doc="one holdout cell of the feature set to 999999: the share of the squared "
                "error that its largest row carries is as the gate recomputes it, for the "
                "model and the baseline, with one warning for each share above one half")
def result_largest_row_reported(ctx):
    # No score is asserted here: the headline is the squared error it always was, with
    # the row in it. Measured, 30 data seeds: skill -3.4e9 to -2.4e9; the model's share
    # 1.0000 on every seed (F26, the share of the absolute errors: 0.9997) and the
    # baseline's 0.020 to 0.038 (F26: 0.009 to 0.012), each as the gate recomputes it,
    # and one `largest_row_dominates` warning, for the model on the holdout.
    result = _with_hint(ctx, "walk_late_cell", WALK_HINT)
    held, in_holdout = _all_rows_split(ctx, result, "walk_late_cell")
    feature = result["header"].index("level_prev")
    cells = [i for i, row in enumerate(result["source"]) if row[feature] == LATE_CELL]
    if len(cells) != 1:
        ctx.harness_error("the dataset `walk_late_cell` is not what the gate built it to be: "
                          f"{len(cells)} cells of `level_prev` hold {LATE_CELL}")
    ctx.require(cells[0] in in_holdout,
                f"source row {cells[0]} of `walk_late_cell`, the one whose `level_prev` is "
                f"{LATE_CELL}, is not in the holdout. It is on the date 90% of the way "
                "through, and the holdout is the latest quarter of the dates (spec.md step 7)")
    truth, guesses = _walk_by_hand(result, held, in_holdout)
    ctx.require(None not in guesses["previous_value"],
                "a holdout row of `walk_late_cell` is on the first date of the table: the "
                "holdout must be the latest dates (spec.md step 7)")
    baseline = at(result, "headline.baseline")
    ctx.require(baseline in guesses,
                f"the headline baseline on `walk_late_cell` is {baseline!r}; under time order "
                "with unique timestamps it is training_mean or previous_value (D10)")
    guesses["model"] = [guess for _, _, guess in result["predictions"]]
    absent = [f"{part}.{key}" for part in ("headline", "cv") for key in LARGEST_ROW_KEYS
              if key not in at(result, part, dict)]
    models = records(result, "models", ["config", "status", "cv_mean"])
    absent += [f"models[{m['config']}].{key}" for m in models for key in LARGEST_ROW_KEYS[:2]
               if key not in m]
    ctx.require(not absent,
                f"profile.json on `walk_late_cell` has no key {', '.join(absent[:6])}"
                + (f" and {len(absent) - 6} more" if len(absent) > 6 else "") + ". A regression "
                "run says what share of a squared error its single largest row carries, and "
                "which row that is: on the holdout, for the model and for the headline "
                "baseline (`headline`), and over the selection folds, for the chosen "
                "configuration and that baseline (`cv`) and for every configuration "
                "(`models`) (D74; spec.md 5.2)")
    over_half = 0
    for prefix, name, what in (("", "model", "the chosen model"),
                               ("baseline_", baseline, f"the baseline {baseline}")):
        errors = [(t - g) ** 2 for t, g in zip(truth, guesses[name])]
        want = max(errors) / math.fsum(errors)
        absolute = max(abs(t - g) for t, g in zip(truth, guesses[name])) / math.fsum(
            abs(t - g) for t, g in zip(truth, guesses[name]))
        share = at(result, f"headline.{prefix}largest_row_share", "number")
        row = at(result, f"headline.{prefix}largest_row", int)
        ctx.record(f"walk_late_cell {prefix}largest_row_share", share)
        ctx.record(f"walk_late_cell {prefix}largest_row", row)
        ctx.require(close(share, want, 1e-7),
                    f"headline.{prefix}largest_row_share on `walk_late_cell` is {share!r}. The "
                    f"largest squared error of {what} on a holdout row, over the sum of them, "
                    "recomputed by the gate from predictions.csv and the source, is "
                    f"{want!r}. The share is of the squared errors, the terms of the score "
                    f"(D74; spec.md 5.2); of the absolute errors it would be {absolute!r}")
        ctx.require(type(row) is int and row in in_holdout
                    and close(errors[held.index(row)], max(errors), 1e-7),
                    f"headline.{prefix}largest_row on `walk_late_cell` is {row!r}. The holdout "
                    f"row with the largest squared error of {what}, by the gate's own "
                    f"arithmetic, is source row {held[errors.index(max(errors))]}: `row` as in "
                    "predictions.csv, the zero-based position in the loaded source (D74)")
        over_half += want > 0.5
    cv = at(result, "cv", dict)
    chosen = [m for m in models if m["config"] == cv.get("chosen")]
    ctx.require(len(chosen) == 1 and type(cv["largest_row_share"]) in (int, float)
                and type(chosen[0]["largest_row_share"]) in (int, float)
                and close(cv["largest_row_share"], chosen[0]["largest_row_share"])
                and cv["largest_row"] == chosen[0]["largest_row"],
                f"cv.largest_row_share and cv.largest_row on `walk_late_cell` are "
                f"{cv['largest_row_share']!r} and {cv['largest_row']!r}; they are those of the "
                f"chosen configuration {cv.get('chosen')!r} in `models`"
                + (f", {chosen[0]['largest_row_share']!r} and {chosen[0]['largest_row']!r}"
                   if len(chosen) == 1 else "") + " (D74; spec.md 5.2)")
    stated = [(f"models[{m['config']}]", m["largest_row_share"], m["largest_row"])
              for m in models if isinstance(m["cv_mean"], (int, float))]
    stated.append(("cv.baseline", cv["baseline_largest_row_share"], cv["baseline_largest_row"]))
    for label, share, row in stated:
        ctx.require(type(share) in (int, float) and 0 < share <= 1 and type(row) is int
                    and 0 <= row < len(result["source"])
                    and row not in in_holdout,
                    f"over the selection folds, {label} on `walk_late_cell` states the share "
                    f"{share!r} at row {row!r}. For a configuration with a cross-validation "
                    "mean, and for the headline baseline, the share is above 0 and at most 1 "
                    "and the row is a training row: the folds are inside the training rows, "
                    "and no holdout row takes part in them (D74; spec.md step 9)")
    ruled = [m["config"] for m in models if type(m["largest_row_share"]) in (int, float)
             and m["largest_row_share"] > 0.5]
    over_half += bool(ruled) + (cv["baseline_largest_row_share"] > 0.5)
    warned = warnings_of(result, "largest_row_dominates")
    ctx.record("walk_late_cell largest_row_dominates", len(warned))
    ctx.require(len(warned) == over_half,
                f"{len(warned)} warning(s) with the code `largest_row_dominates` on "
                f"`walk_late_cell`; the gate counts {over_half} statement(s) above one half. "
                "One warning for each: the model on the holdout, the baseline on the holdout "
                "(both recomputed by the gate), the configurations over the selection folds "
                f"(one warning when any is above one half: here {ruled or 'none'}), and the "
                "baseline over the selection folds (D74; spec.md 2.5)")
    named = sorted({str(w["column"]) for w in warnings_of(result, "extreme_value")})
    ctx.record("walk_late_cell extreme_value", ",".join(named))
    ctx.require("level_prev" in named,
                f"`extreme_value` warnings on `walk_late_cell` name {named or 'no column'}. "
                f"The feature `level_prev` holds {LATE_CELL} in one row, far outside all its "
                "other values, which are the levels of a random walk: a warning with the code "
                "`extreme_value` names the column (D74, D76; spec.md 2.5). The value is "
                "looked for among all the rows that are split, the holdout rows too: it is a "
                "statement about the table, and no number is changed for it")


@gate.check("data.identifier_survives_shuffle", catches=["F27"],
            doc="`messy` with its rows shuffled: the identifier is still excluded as id-like, "
                "the whole-number measure is still a feature, and the signal is still there")
def data_identifier_survives_shuffle(ctx):
    result = _with_hint(
        ctx, "messy_shuffled",
        "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63).")
    header, source = result["header"], result["source"]
    target = header.index("outcome")
    usable = [row for row in source if not is_missing(row[target])]
    counts = {}
    for name in ("record_id", "visits"):
        values = [int(row[header.index(name)]) for row in usable]
        ordered = sorted(values) in (values, values[::-1])
        counts[name] = (len(values), len(set(values)), max(values) - min(values) + 1, ordered)
    n, distinct, span, ordered = counts["record_id"]
    if ordered or distinct != n or span == n or 2 * distinct < span \
            or 2 * counts["visits"][1] >= counts["visits"][2]:
        ctx.harness_error("the dataset `messy_shuffled` is not what the gate built it to be: "
                          f"(values, distinct, range, in order) is {counts}")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "kind"])}
    ident, measure = columns.get("record_id", {}), columns.get("visits", {})
    ctx.record("messy_shuffled role record_id", f"{ident.get('role')}/{ident.get('reason')}")
    ctx.record("messy_shuffled role visits", f"{measure.get('role')}/{measure.get('reason')}")
    ctx.require((ident.get("role"), ident.get("reason")) == ("excluded", "id_like"),
                f"`record_id` on `messy_shuffled` has role {ident.get('role')!r} and reason "
                f"{ident.get('reason')!r}. In the {n} rows with a target it holds {distinct} "
                f"distinct whole numbers that fill {distinct / span:.0%} of the range from the "
                "smallest to the largest. A whole-number column in which more than 95% of the "
                "values are distinct and the distinct values fill at least half of their range "
                "is an identifier, whatever the order of the rows (D74; spec.md step 5). By "
                "D19's clause alone, all distinct and consecutive or in file order, it is one "
                "in `messy` and a numeric feature here, where the same rows are shuffled")
    n, distinct, span, _ = counts["visits"]
    ctx.require((measure.get("role"), measure.get("reason"), measure.get("kind")) ==
                ("feature", None, "numeric"),
                f"`visits` on `messy_shuffled` has role {measure.get('role')!r}, reason "
                f"{measure.get('reason')!r} and kind {measure.get('kind')!r}. Its {distinct} "
                f"distinct whole numbers fill {distinct / span:.1%} of the range from the "
                "smallest to the largest, far less than half, and are in no order: a measure, "
                "not an identifier, and a numeric feature (D19, D74)")
    band(ctx, at(result, "headline.skill", "number"), "messy", "skill on messy_shuffled",
         "the rows of `messy` in another order: the signal is still there under the mess; a "
         "wrong column role or lost rows remove it")


@gate.check("groups.choice_not_made", catches=["F28"],
            doc="one entity of three quarters of the rows: no choice between configurations "
                "is made on folds that train on a few rows, the one chosen is the first that "
                "has a mean, a warning says so, and skill is about zero")
def groups_choice_not_made(ctx):
    result = _with_hint(
        ctx, "dominant_entity",
        "This run passes `--group-col customer --no-time-order` (spec.md 2.1; D57, D63).")
    held, in_holdout = _all_rows_split(ctx, result, "dominant_entity")
    entity_at = result["header"].index("customer")
    entity = [row[entity_at] for row in result["source"]]
    size = {}
    for name in entity:
        size[name] = size.get(name, 0) + 1
    large = max(size, key=size.get)
    beside = len(entity) - len(held) - size[large]      # training rows of the small entities
    ctx.require(not any(entity[p] == large for p in held) and 0 < beside < 50,
                f"on `dominant_entity` the entity {large}, {size[large]} of the "
                f"{len(entity)} rows, must be among the training rows, with the few rows of "
                f"small entities that the holdout can spare: {len(held)} holdout rows leave "
                f"{beside} beside it. The holdout is not the one `groups.holdout_bounded` "
                "asks for (D64, D66; spec.md step 7)")
    why = (f"The training rows are the entity {large}, {size[large]} rows, and {beside} rows "
           "of small entities. An entity is in one fold, so the fold that validates on the "
           f"large one trains on at most {beside} rows, fewer than 50 and fewer than it "
           f"validates on, and each other fold validates on some of those same {beside} rows. "
           "No choice between configurations is made on so few: every fold stays scored and "
           "reported, the configurations are taken in configuration order, so the one chosen "
           "is the first that has a cross-validation mean, and one `selection_not_made` "
           "warning says so (D74; spec.md step 9)")
    folds = records(result, "validation.folds", ["training_rows", "validation_rows", "scored"])
    ctx.require(folds and all(f["scored"] is True for f in folds)
                and at(result, "cv.n_scored_folds") == len(folds),
                f"validation.folds on `dominant_entity` reports scored = "
                f"{[f['scored'] for f in folds]} and cv.n_scored_folds "
                f"{at(result, 'cv.n_scored_folds')!r}. {why}")
    warned = warnings_of(result, "selection_not_made")
    ctx.record("dominant_entity selection_not_made", len(warned))
    models = records(result, "models", ["config", "cv_mean", "chosen"])
    ranked = [m["config"] for m in models if isinstance(m["cv_mean"], (int, float))]
    ctx.require(ranked, "no configuration on `dominant_entity` has a cross-validation mean")
    chosen, used = at(result, "cv.chosen"), at(result, "headline.model")
    ctx.record("dominant_entity model", used)
    skill = at(result, "headline.skill", "number")
    ctx.require(len(warned) == 1,
                f"{len(warned)} warning(s) with the code `selection_not_made` on "
                f"`dominant_entity`; cv.chosen is {chosen!r} and skill {skill:.4f}. {why}")
    ctx.require(chosen == used == ranked[0],
                f"cv.chosen is {chosen!r} and headline.model {used!r} on `dominant_entity`; "
                f"the first configuration that has a cross-validation mean is {ranked[0]!r}. "
                f"{why}")
    band(ctx, skill, "dominant_entity", "skill on dominant_entity",
         "the target is noise, so honest skill is about zero, a little below for the first "
         "configuration, a linear model. Far below: a configuration was chosen on folds that "
         "validate on a few rows, and a tree that fits the noise was taken")


@gate.check("time.flat_holdout_reported",
            why="a baseline that scores exactly zero is where skill, 1 - error / baseline "
                "error, has no value. The first build died there with a ZeroDivisionError and "
                "wrote nothing; a zero or an infinity in its place would read as a measurement "
                "(D36)",
            doc="a target flat across the holdout: the run finishes, skill is null with a "
                "warning, the score and both baselines are reported")
def time_flat_holdout_reported(ctx):
    why = ("On `flat_tail` nothing is sold from 65% of the way through the series to its end, "
           "so the previous value predicts every holdout row exactly and that baseline's squared "
           "error on the holdout is 0. Skill, 1 - error / baseline error, then has no value: "
           "`headline.skill` is null, a `skill_undefined` warning says why, and the score, both "
           "baselines and the rest of the output are reported as usual (D36)")
    try:
        result = outputs(ctx, "flat_tail")
    except CheckFailed as exc:
        raise CheckFailed(f"{exc}\n  {why}") from None
    ctx.require(not result["bad_numbers"],
                f"profile.json on `flat_tail` contains {sorted(set(result['bad_numbers']))}: "
                f"NaN and infinity are not JSON and never appear. {why}")
    held = holdout_check(ctx, result, "flat_tail")
    want = _time_expectation(result, gap=0)
    ctx.require(set(held) == want["holdout"],
                f"the holdout on `flat_tail` is {len(held)} rows; the gate expects exactly the "
                f"{len(want['holdout'])} source rows dated {want['holdout_start']} or later")
    time_at, target = result["header"].index("date"), result["header"].index("sales")
    order = sorted(range(len(result["source"])), key=lambda i: result["source"][i][time_at])
    sales = {i: float(result["source"][i][target]) for i in order}
    before = {row: order[k - 1] for k, row in enumerate(order) if k}
    truth = [sales[p] for p in held]
    base_mean = mse(truth, [mean([sales[i] for i in want["training"]])] * len(truth))
    base_previous = mse(truth, [sales[before[p]] for p in held])
    if base_previous != 0 or base_mean <= 0:
        ctx.harness_error("the dataset `flat_tail` is not what the gate built it to be: the "
                          f"previous-value baseline scores {base_previous!r} on the holdout and "
                          f"the training mean {base_mean!r}; expected exactly 0 and above 0")
    mine = mse(truth, [guess for _, _, guess in result["predictions"]])

    baselines = {b["name"]: b for b in records(result, "baselines", ["name", "score", "used"])}
    ctx.record("flat_tail baselines", ",".join(sorted(baselines)))
    ctx.require({"training_mean", "previous_value"} <= set(baselines),
                f"baselines on `flat_tail` lists {sorted(baselines)}; with unique timestamps "
                "both training_mean and previous_value are scored and reported (D10), also "
                "when one of them scores zero")
    for name, expected in (("training_mean", base_mean), ("previous_value", base_previous)):
        got = baselines[name]["score"]
        ctx.record(f"flat_tail {name} score", got)
        ctx.require(isinstance(got, (int, float)) and not isinstance(got, bool)
                    and close(got, expected, 1e-7),
                    f"the {name} baseline on `flat_tail` scores {got!r}; recomputed by the gate "
                    f"from the source it is {expected:.6g}")
    ctx.require(at(result, "headline.baseline") == "previous_value"
                and at(result, "headline.baseline_score") == 0,
                f"the headline baseline on `flat_tail` is {at(result, 'headline.baseline')!r} "
                f"with score {at(result, 'headline.baseline_score')!r}; the previous value has "
                f"the lower error (0 against {base_mean:.4g} for the training mean), so it is "
                "the baseline (D10) and its score, 0, is reported as measured")
    ctx.require(close(at(result, "headline.score", "number"), mine),
                f"headline.score on `flat_tail` is {at(result, 'headline.score'):.6g}; mean "
                f"squared error recomputed by the gate from predictions.csv is {mine:.6g}")

    skill = at(result, "headline.skill")
    ctx.record("flat_tail skill", skill)
    ctx.require(skill is None,
                f"headline.skill on `flat_tail` is {skill!r}; it must be null. {why}. A number "
                "here, zero included, is not a measurement")
    for key in ("headline.skill_low", "headline.skill_high"):
        ctx.require(at(result, key) is None,
                    f"`{key}` on `flat_tail` is {at(result, key)!r}; with no skill there is no "
                    "interval on it, so it is null")
    warned = warnings_of(result, "skill_undefined")
    ctx.record("flat_tail skill_undefined warnings", len(warned))
    ctx.require(len(warned) == 1 and warned[0]["column"] is None,
                f"`flat_tail` has {len(warned)} warning(s) with code `skill_undefined`; there "
                f"is exactly one, with a null column. {why}")

    # The score still has its interval: only skill is undefined (spec.md, step 12).
    method = at(result, "headline.interval_method")
    ctx.record("flat_tail interval method", method)
    ctx.require(method == "bootstrap_blocks",
                f"headline.interval_method on `flat_tail` is {method!r}; expected "
                "'bootstrap_blocks'. The holdout holds 375 timestamps and the squared error can "
                "be computed in every resample: a resample whose baseline error is zero is left "
                "out of the interval on skill only")
    low, high = at(result, "headline.interval_low", "number"), \
        at(result, "headline.interval_high", "number")
    ctx.record("flat_tail interval low", low)
    ctx.record("flat_tail interval high", high)
    ctx.require(low <= mine <= high,
                f"the interval on `flat_tail` ({low:.6g} to {high:.6g}) does not contain the "
                f"headline score {mine:.6g}")
    used, used_for_skill = at(result, "headline.n_resamples_used"), \
        at(result, "headline.n_resamples_skill_used")
    ctx.require(used == 200 and used_for_skill == 0,
                f"`flat_tail` reports n_resamples_used {used!r} and n_resamples_skill_used "
                f"{used_for_skill!r}; the score can be computed in all 200 resamples and skill "
                "in none of them, and the two are counted apart")


@gate.check("uncertainty.reported",
            why="a headline without a valid interval reads as more certain than it is",
            doc="the interval contains the score; row bootstrap with a p-value, or block "
                "bootstrap labelled approximate")
def uncertainty_reported(ctx):
    for name, method in (("signal_clf", "bootstrap_rows"), ("time_blocks", "bootstrap_blocks")):
        result = outputs(ctx, name)
        score, skill = at(result, "headline.score", "number"), at(result, "headline.skill", "number")
        got = at(result, "headline.interval_method")
        ctx.record(f"{name} interval method", got)
        ctx.require(got == method, f"headline.interval_method on `{name}` is {got!r}; expected "
                                   f"{method!r} under the {at(result, 'validation.scheme')} scheme")
        low, high = at(result, "headline.interval_low", "number"), \
            at(result, "headline.interval_high", "number")
        ctx.record(f"{name} interval low", low)
        ctx.record(f"{name} interval high", high)
        ctx.require(low < high, f"the interval on `{name}` is degenerate: {low} to {high}")
        ctx.require(low <= score <= high,
                    f"the interval on `{name}` ({low:.4f} to {high:.4f}) does not contain the "
                    f"headline score {score:.4f}: it was computed from other predictions")
        ctx.require(at(result, "headline.skill_low", "number") <= skill
                    <= at(result, "headline.skill_high", "number"),
                    f"the skill interval on `{name}` does not contain the skill {skill:.4f}")
        ctx.require(at(result, "headline.n_resamples") == 200,
                    "the fast profile uses 200 resamples (headline.n_resamples)")
        approximate = warnings_of(result, "interval_approximate")
        ctx.record(f"{name} interval_approximate warnings", len(approximate))
        if method == "bootstrap_blocks":
            ctx.require(len(approximate) == 1 and approximate[0]["column"] is None,
                        f"`{name}` has {len(approximate)} warning(s) with code "
                        "`interval_approximate`; whenever the interval is a block bootstrap "
                        "there is exactly one, with a null column: that interval tends to be "
                        "too narrow, and the output says so (D27)")
        else:
            ctx.require(not approximate,
                        f"`{name}` carries an `interval_approximate` warning under the random "
                        "scheme: it belongs to the block bootstrap of the time-ordered scheme "
                        "only (D27)")
        if method == "bootstrap_rows":
            p_value = at(result, "headline.p_value", "number")
            ctx.record(f"{name} p-value", p_value)
            ctx.require(0 < p_value <= 1, f"headline.p_value on `{name}` is {p_value}")
            ctx.require(close(p_value, 1 / 201),
                        f"headline.p_value on `{name}` is {p_value:.4g}; with a clear signal no "
                        "shuffle of the holdout targets matches the score, so it is "
                        "(1 + 0) / (1 + 200)")
        else:
            want = cube_root_up(_time_expectation(result, gap=0)["holdout_stamps"])
            ctx.require(at(result, "headline.block_length") == want,
                        f"headline.block_length on `{name}` is "
                        f"{at(result, 'headline.block_length')!r}; the cube root of the number "
                        f"of distinct holdout timestamps, rounded up, is {want}")
            ctx.require(at(result, "headline.p_value") is None
                        and at(result, "headline.p_value_reason"),
                        f"under time order the p-value is absent and headline.p_value_reason "
                        "says why (shuffling assumes independent rows)")


def _same_json(a, b, path=""):
    """First difference between two JSON values, or None. Numbers within 1e-9."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key} is present on one side only"
            found = _same_json(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path} has {len(a)} entries on one side and {len(b)} on the other"
        for i, (x, y) in enumerate(zip(a, b)):
            found = _same_json(x, y, f"{path}[{i}]")
            if found:
                return found
        return None
    numbers = [isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)]
    if all(numbers):
        return None if close(a, b) else f"{path}: {a!r} != {b!r}"
    return None if a == b and type(a) is type(b) else f"{path}: {a!r} != {b!r}"


def _api_payload(ctx):
    result = outputs(ctx, "api_signal_clf")
    if "payload" not in result:
        lines = [l for l in result["stdout"].splitlines() if l.startswith("@@RESULT@@")]
        ctx.require(lines, "the script that calls predictable_professor.profile() printed no result")
        result["payload"] = json.loads(lines[-1][len("@@RESULT@@"):])
    return result, result["payload"]


@gate.check("result.matches_json", catches=["F19"],
            why="two accounts of one run that disagree make every other check meaningless "
                "to the user",
            doc="through the Python function, every part of ProfileResult equals profile.json")
def result_matches_json(ctx):
    result, payload = _api_payload(ctx)
    doc = result["doc"]
    for name in ("rows", "columns", "models", "warnings"):
        found = _same_json(payload["frames"][name], doc.get(name), name)
        ctx.require(found is None,
                    f"ProfileResult.{name} (as records) differs from profile.json: {found}")
    found = _same_json(payload["headline"], doc.get("headline"), "headline")
    ctx.require(found is None, f"ProfileResult.headline differs from profile.json: {found}")
    found = _same_json(payload["to_dict"], doc, "to_dict()")
    ctx.require(found is None, f"ProfileResult.to_dict() differs from profile.json: {found}")
    written = json.loads((result["out"] / "via_to_json.json").read_text(encoding="utf-8"))
    found = _same_json(written, doc, "to_json()")
    ctx.require(found is None, f"ProfileResult.to_json(path) differs from profile.json: {found}")
    frame = payload["frames"]["predictions"]
    ctx.record("api predictions", len(frame))
    # The columns of the task at hand, exactly those of predictions.csv (D88): row, y_true,
    # y_pred for a binary classification or a regression; row, y_true, p_0 .. p_{k-1} for
    # k classes.
    columns = result["prediction_columns"]
    ctx.require(len(frame) == len(result["predictions"])
                and all(isinstance(r, dict) and set(r) == set(columns) for r in frame),
                f"ProfileResult.predictions must have the columns {', '.join(columns)} and one "
                "row per row of predictions.csv")
    for mine, (position, truth, guess) in zip(frame, result["predictions"]):
        values = [mine[f"p_{i}"] for i in range(result["k"])] if result["k"] else [mine["y_pred"]]
        wanted = list(guess) if result["k"] else [guess]
        ctx.require(mine["row"] == position and same_cell(mine["y_true"], truth)
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                            and close(v, w) for v, w in zip(values, wanted)),
                    f"ProfileResult.predictions differs from predictions.csv at row {position}")


REQUIRED = {
    "meta": ["tool", "schema_version", "profile", "seed", "n_jobs", "versions", "timing"],
    "input": ["source", "kind", "target", "time_col", "task", "gap", "n_rows", "n_columns",
              "duplicate_rows", "group_col", "roles", "models", "max_iter", "folds", "params"],
    "task": ["type", "decided_by", "n_distinct", "target_dtype", "classes", "positive_class"],
    "validation": ["scheme", "holdout_share", "n_folds", "stratified", "gap", "time_col",
                   "time_form", "train_end", "holdout_start", "holdout_end",
                   "n_train_timestamps", "n_holdout_timestamps", "timestamps_unique", "folds",
                   "caveat"],
    "headline": ["metric", "score", "model", "baseline", "baseline_score", "skill",
                 "interval_method", "interval_level", "interval_low", "interval_high",
                 "skill_low", "skill_high", "n_resamples", "n_resamples_used", "block_length",
                 "interval_reason", "p_value", "n_permutations", "p_value_reason",
                 "class_scores"],
    "cv": ["metric", "greater_is_better", "n_folds", "n_scored_folds", "n_configurations",
           "chosen", "chosen_mean", "chosen_std"],
}
RECORD_KEYS = {
    "rows": ["item", "count"],
    "columns": ["name", "position", "dtype", "role", "kind", "reason", "leak_rule", "n_missing",
                "n_coerced", "n_infinite", "n_imputed"],
    "baselines": ["name", "score", "used"],
    "models": ["config", "family", "params", "status", "error", "fold_scores", "cv_mean",
               "cv_std", "chosen"],
    "warnings": ["code", "column", "message"],
}
# On signal_clf (random scheme, classification) these may be null; everything else may not.
# `input.time_col` and `input.group_col` are never null in a finished run: each is the
# caller's statement, a name or `false` (D63). `headline.class_scores` is present in every
# run and null in every run but one of three classes or more (D85, D88): output.complete
# requires it null on signal_clf. `input.roles` is present in every finished run, an object,
# `{}` when no --role was given (CP12 section 5): output.complete requires `{}` on signal_clf.
# `input.models` and `input.max_iter` are present in every finished run (CP13 section 5): on
# signal_clf, given neither argument, the fast profile's default set and 1000. So are
# `input.folds` and `input.params` (CP17): 5 and {} there.
MAY_BE_NULL = {"validation.time_col", "validation.time_form",
               "validation.train_end", "validation.holdout_start", "validation.holdout_end",
               "validation.n_train_timestamps", "validation.n_holdout_timestamps",
               "validation.timestamps_unique", "headline.block_length",
               "headline.interval_reason", "headline.p_value_reason", "headline.class_scores"}


@gate.check("output.complete", catches=["F20"],
            why="a blank or NaN field looks like a result",
            doc="every required key is present and populated; no NaN or infinity anywhere")
def output_complete(ctx):
    result = outputs(ctx, "signal_clf")
    doc = result["doc"]
    ctx.require(not result["bad_numbers"],
                f"profile.json on `signal_clf` contains {sorted(set(result['bad_numbers']))}: "
                "NaN and infinity are not JSON and never appear; write null and say why")
    top = list(REQUIRED) + list(RECORD_KEYS) + ["limitations"]
    missing = [k for k in top if k not in doc]
    ctx.require(not missing, f"profile.json has no top-level key(s) {missing} (spec.md, "
                             "'profile.json')")
    for section, keys in REQUIRED.items():
        for key in keys:
            path = f"{section}.{key}"
            ctx.require(isinstance(doc[section], dict) and key in doc[section],
                        f"profile.json has no key `{path}` (spec.md, 'profile.json')")
            value = doc[section][key]
            ctx.require(path in MAY_BE_NULL or (value is not None and value != ""),
                        f"`{path}` in profile.json is {value!r} on `signal_clf`: it must be "
                        "populated on a classification run under the random scheme")
    ctx.require(doc["headline"]["class_scores"] is None,
                f"`headline.class_scores` in profile.json is {doc['headline']['class_scores']!r} "
                "on `signal_clf`, a classification of two classes: it is null for two classes "
                "and for a regression, and a list of one record per class only for three or "
                "more (D88; contract 4.3). A binary run changes in nothing else")
    ctx.require(doc["input"]["roles"] == {} and isinstance(doc["input"]["roles"], dict),
                f"`input.roles` in profile.json is {doc['input']['roles']!r} on `signal_clf`, a "
                "run given no --role: it is an object, always present, holding the caller's "
                "override of column roles, and {} when nothing was passed (CP12 sections 1 "
                "and 5). A run with no override changes in nothing else")
    ctx.require(doc["input"]["models"] == ["linear", "tree"],
                f"`input.models` in profile.json is {doc['input']['models']!r} on `signal_clf`, a "
                "fast run given no --models: it is always present, the list of the families "
                "whose configurations are in the models table, in table order; with nothing "
                "passed, the fast profile's default set [\"linear\", \"tree\"] (CP13 sections "
                "1 and 5)")
    max_iter = doc["input"]["max_iter"]
    ctx.require(max_iter == 1000 and isinstance(max_iter, int) and not isinstance(max_iter, bool),
                f"`input.max_iter` in profile.json is {max_iter!r} on `signal_clf`, a run given no "
                "--max-iter: it is always present, a whole number, 1000 by default (CP13 "
                "sections 1, 2.2 and 5)")
    folds = doc["input"]["folds"]
    ctx.require(folds == 5 and isinstance(folds, int) and not isinstance(folds, bool),
                f"`input.folds` in profile.json is {folds!r} on `signal_clf`, a run given no "
                "--folds: it is always present, a whole number, 5 by default (spec.md 5.2)")
    ctx.require(doc["input"]["params"] == {} and isinstance(doc["input"]["params"], dict),
                f"`input.params` in profile.json is {doc['input']['params']!r} on `signal_clf`, a "
                "run given no --param: it is an object, always present, holding every value the "
                "caller set for a family's parameters, and {} when nothing was set (spec.md 5.2)")
    for section, keys in RECORD_KEYS.items():
        items = records(result, section, keys)
        ctx.require(items or section == "warnings", f"`{section}` in profile.json is empty")
    ctx.require(at(result, "meta.schema_version") == 1 and at(result, "meta.tool") == "predictable-professor",
                "meta.tool must be 'predictable-professor' and meta.schema_version must be 1")
    ctx.require(at(result, "meta.n_jobs") == 1 and at(result, "meta.seed") == 0
                and at(result, "meta.profile") == "fast",
                "meta must record the profile, seed and n_jobs the run used (fast, 0, 1)")
    ctx.require(len(at(result, "validation.folds", list)) == 5, "validation.folds must list 5 folds")
    got = [" ".join(str(s).split()) for s in at(result, "limitations", list)]
    ctx.record("limitations", len(got))
    differs = [i + 1 for i, (a, b) in enumerate(zip(got, LIMITATIONS)) if a != b]
    ctx.require(got == LIMITATIONS,
                "the limitations statement in profile.json is not the fixed text of spec.md, "
                f"'Limitations' ({len(LIMITATIONS)} sentences, in order); found {len(got)} "
                f"entries, and sentence(s) {differs or 'beyond the shorter list'} differ")


def _without(doc, *paths):
    doc = json.loads(json.dumps(doc))
    for path in paths:
        section, key = path.split(".")
        if isinstance(doc.get(section), dict):
            doc[section].pop(key, None)
    return doc


@gate.check("output.deterministic", catches=["F21"],
            why="a number that moves between identical runs cannot be checked",
            doc="two runs with the same seed give identical files apart from meta.timing")
def output_deterministic(ctx):
    first, second = outputs(ctx, "signal_clf"), outputs(ctx, "api_signal_clf")
    a, b = _without(first["doc"], "meta.timing"), _without(second["doc"], "meta.timing")
    ctx.record("deterministic", a == b)
    found = _same_json(a, b, "profile.json") if a != b else None
    ctx.require(a == b,
                "two runs on `signal_clf` with seed 0 (one through the command line, one through "
                f"predictable_professor.profile) wrote different profile.json files: {found or 'values differ beyond 1e-9 nowhere, but the files are not identical'}. "
                "Only meta.timing may differ: pin every seed, and keep clock values, absolute "
                "paths other than the one given, and unordered sets out of the output")
    ctx.require(first["predictions_bytes"] == second["predictions_bytes"],
                "two runs on `signal_clf` with seed 0 wrote different predictions.csv files")


@gate.check("output.same_at_any_n_jobs", slow=True, catches=["F22"],
            why="the default uses every core, so a result that depends on the core count "
                "differs between machines",
            doc="full profile at --n-jobs 1 and 4: identical files apart from timing and n_jobs")
def output_same_at_any_n_jobs(ctx):
    # Measured on copies of the reference, 500 rows, 4 trials each. A copy whose
    # forests predict on n_jobs threads: the two runs differ in 4 of 4 trials on
    # signal_reg (its fold scores are squared errors, which carry the last bits of
    # every forest prediction) and in 0 of 4 on signal_clf (ROC AUC only ranks).
    # The reference itself: 0 of 4 on both. The regression half is where this
    # check bites. A tool that leaves BLAS at many threads is NOT caught on tables
    # this small (it shows at 20,000 x 100); the test suite proves that limit.
    for name in ("signal_clf", "signal_reg"):
        one, four = outputs(ctx, f"full_{name}_j1"), outputs(ctx, f"full_{name}_j4")
        ctx.require(at(one, "meta.n_jobs") == 1 and at(four, "meta.n_jobs") == 4,
                    f"meta.n_jobs must record the cores used: got {at(one, 'meta.n_jobs')!r} "
                    f"with --n-jobs 1 and {at(four, 'meta.n_jobs')!r} with --n-jobs 4")
        a = _without(one["doc"], "meta.timing", "meta.n_jobs")
        b = _without(four["doc"], "meta.timing", "meta.n_jobs")
        ctx.record(f"{name} same at 1 and 4 cores", a == b)
        ctx.require(a == b,
                    f"the full profile on `{name}_small` gives different results with --n-jobs 1 and "
                    f"--n-jobs 4: {_same_json(a, b, 'profile.json')}. The same seed must give "
                    "the same result at any n_jobs (D17): hold linear algebra to one thread "
                    "with threadpoolctl, and make forests predict on one thread")
        ctx.require(one["predictions_bytes"] == four["predictions_bytes"],
                    f"predictions.csv on `{name}_small` differs between --n-jobs 1 and "
                    "--n-jobs 4")
        ctx.record(f"{name} full-profile skill", at(one, "headline.skill", "number"))


# The seven checks of the ninth pass (D77, D78, D80, D81). Each reads a run of its own,
# but for the first, which reads `random_walk`: a run with one feature, where the gate
# can recompute what a shuffle of that feature's holdout values gives.

REST_KEYS = ("shuffled_score", "shuffled_skill", "skill_fall")
REST_FALL, REST_MOST, REST_SHUFFLES, NEAR_PERFECT, FAR_ABOVE = 0.05, 5, 5, 0.98, 0.5
# z of the reported shuffled score of `level_prev` on `random_walk`, against its exact
# mean over every shuffle of the holdout rows, in standard deviations of the mean of five
# shuffles. Measured on the reference (CP10, 30 data seeds): good -1.46 to +3.40, and over
# five one-feature runs of the gate (150 runs) |z| at most 3.40, above 3 once; F29 (nothing
# shuffled) -43.1 to -40.3. A correct build lands beyond 5 about once in 1.7 million runs.
SHUFFLE_Z = 5.0


def _rests_on_checked(ctx, result, label):
    """The statement of what the headline rests on, as the gate recomputes it from the
    record's own numbers (spec.md 5.2 and step 12; D77, D78, D80): the three keys of
    every column record and their arithmetic, the floor of the list, and the list.
    Returns the column records by name and the list as (column, fall)."""
    columns = records(result, "columns", ["name", "position", "role"] + list(REST_KEYS))
    skill = at(result, "headline.skill", "number")
    base = at(result, "headline.baseline_score", "number")
    classification = at(result, "task.type") == "classification"
    falls = []
    for c in columns:
        values = tuple(c[k] for k in REST_KEYS)
        if c["role"] != "feature":
            ctx.require(values == (None, None, None),
                        f"`{c['name']}` on `{label}` has role {c['role']!r} and shuffled_score, "
                        f"shuffled_skill, skill_fall {values}: a column that reached no model "
                        "has null in all three (spec.md 5.2; D77)")
            continue
        score, without, fall = values
        ctx.require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in values),
                    f"the feature `{c['name']}` on `{label}` has shuffled_score, shuffled_skill, "
                    f"skill_fall {values}: each is a number on a finished run whose skill has a "
                    "value (spec.md 5.2; D77)")
        want = 2 * score - 1 if classification else 1 - score / base
        ctx.require(close(without, want, 1e-7),
                    f"`{c['name']}` on `{label}`: shuffled_skill {without!r} is not the skill of "
                    f"its shuffled_score {score!r} against the headline baseline ({want!r})")
        ctx.require(close(fall, skill - without, 1e-7),
                    f"`{c['name']}` on `{label}`: skill_fall {fall!r} is not headline.skill "
                    f"{skill!r} less shuffled_skill {without!r}")
        falls.append((-fall, c["position"], c["name"], fall))
    low, high = at(result, "headline.skill_low"), at(result, "headline.skill_high")
    floor = at(result, "headline.rests_on_floor", "number")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        ctx.require(close(floor, max(REST_FALL, (high - low) / 2), 1e-9),
                    f"headline.rests_on_floor on `{label}` is {floor!r}; with the skill interval "
                    f"{low!r} to {high!r} it is the larger of {REST_FALL} and the half-width, "
                    f"{max(REST_FALL, (high - low) / 2)!r} (D80 point 1)")
    else:
        ctx.require(floor >= REST_FALL,
                    f"headline.rests_on_floor on `{label}` is {floor!r}, below {REST_FALL}")
    want_list = [(name, fall) for _, _, name, fall in sorted(falls) if fall >= floor]
    want_list = want_list[:REST_MOST]
    got = records(result, "headline.rests_on", ["column", "skill_fall"])
    ctx.record(f"{label} rests_on", ",".join(str(e["column"]) for e in got))
    ctx.require([e["column"] for e in got] == [name for name, _ in want_list]
                and all(close(e["skill_fall"], fall, 1e-12)
                        for e, (_, fall) in zip(got, want_list)),
                f"headline.rests_on on `{label}` is {got!r}; the columns whose fall is at least "
                f"the floor {floor:.6g}, at most {REST_MOST}, largest first and ties in file "
                f"order, are {want_list!r} (D78 point 1, D80 point 1)")
    return {c["name"]: c for c in columns}, want_list


@gate.check("result.rests_on_recomputed", catches=["F29"],
            doc="what the headline rests on: every column record holds its shuffled score, "
                "its skill and its fall, the list and its floor follow from them, the console "
                "prints the list, and the one feature of `random_walk` scores, shuffled, what "
                "a shuffle of the holdout rows gives")
def result_rests_on_recomputed(ctx):
    result = _with_hint(ctx, "random_walk", WALK_HINT)
    by_name, listed = _rests_on_checked(ctx, result, "random_walk")
    lag = by_name.get("level_prev", {})
    # One feature: moving its holdout values to other holdout rows moves the predictions
    # with them, whatever the model. So the shuffled score is the squared error of the
    # holdout targets against a shuffle of predictions.csv, whose mean over every shuffle
    # and whose variance are exact.
    truth = [float(t) for _, t, _ in result["predictions"]]
    guess = [p for _, _, p in result["predictions"]]
    n = len(truth)
    want = (mean([t * t for t in truth]) - 2 * mean(truth) * mean(guess)
            + mean([p * p for p in guess]))
    s_tt = sum((t - mean(truth)) ** 2 for t in truth)
    s_pp = sum((p - mean(guess)) ** 2 for p in guess)
    sd = math.sqrt(4 / n ** 2 * s_tt * s_pp / (n - 1) / REST_SHUFFLES)
    got = lag.get("shuffled_score")
    z = (got - want) / sd if isinstance(got, (int, float)) and sd > 0 else None
    ctx.record("random_walk level_prev shuffled z", None if z is None else round(z, 3))
    ctx.require(z is not None and abs(z) <= SHUFFLE_Z,
                f"the shuffled_score of `level_prev` on `random_walk` is {got!r}. It is the one "
                f"feature, so a shuffle of its holdout values among the holdout rows gives the "
                f"squared error of the holdout targets against a shuffle of the predictions in "
                f"predictions.csv: over every shuffle its mean is {want:.6g}, and the mean of "
                f"{REST_SHUFFLES} shuffles lies within {SHUFFLE_Z} standard deviations "
                f"({sd:.4g} each) of it; this is {z if z is None else round(z, 2)!r} of them. "
                "The statement is of the chosen model's score on the holdout with that "
                "column's holdout values shuffled among the holdout rows, the mean of five "
                "shuffles, nothing refitted (D77 point 1; spec.md step 12)")
    ctx.require([name for name, _ in listed] == ["level_prev"],
                f"headline.rests_on on `random_walk` names {[n for n, _ in listed]}: the "
                "headline rests on yesterday's level, whose fall is far above the floor")
    printed = [line for line in result["stdout"].splitlines() if line.startswith("rests on")]
    ctx.require(len(printed) == 1 and "'level_prev'" in printed[0],
                f"the console summary on `random_walk` prints {printed or 'no line'} for what "
                "the headline rests on; it prints one line that begins `rests on` and names "
                "each column of the list (spec.md 5.5; D78 point 1)")


@gate.check("rests_on.near_perfect_named", catches=["F30"],
            doc="two columns that give the target only together: the headline is near "
                "perfect, and one `near_perfect_headline` warning names both")
def rests_on_near_perfect_named(ctx):
    result = outputs(ctx, "pair_together")
    by_name, listed = _rests_on_checked(ctx, result, "pair_together")
    skill = at(result, "headline.skill", "number")
    ctx.record("pair_together skill", round(skill, 4))
    for name in ("pair_a", "pair_b"):
        ctx.require(by_name.get(name, {}).get("role") == "feature",
                    f"`{name}` on `pair_together` has role {by_name.get(name, {}).get('role')!r}. "
                    "Alone it predicts the target far below the leak screen's cut-offs, so it "
                    "is a feature; the two together give the target")
    ctx.require(skill >= NEAR_PERFECT,
                f"headline.skill on `pair_together` is {skill:.4f}; `pair_a` less `pair_b` is "
                "the target, and a line through the two recovers it: skill about 1.000")
    warned = warnings_of(result, "near_perfect_headline")
    ctx.record("pair_together near_perfect_headline", len(warned))
    ctx.require(len(warned) == 1 and warned[0]["column"] is None,
                f"{len(warned)} warning(s) with the code `near_perfect_headline` on "
                f"`pair_together`, at skill {skill:.4f}. A headline skill at or above "
                f"{NEAR_PERFECT}, the level at which one column alone is excluded as a "
                "suspected leak, always carries one such warning, for the run, which names the "
                "columns the headline rests on and asks whether each is known before the "
                "outcome (D77 point 2; spec.md 2.5)")
    named = [name for name, _ in listed]
    ctx.require({"pair_a", "pair_b"} <= set(named)
                and all(f"'{name}'" in warned[0]["message"] for name in named),
                f"on `pair_together` headline.rests_on names {named} and the warning says: "
                f"{warned[0]['message']!r}. Both columns carry the headline; the warning names "
                "every column of the list")


@gate.check("result.copies_share_a_fall", catches=["F31"],
            doc="a feature and its copy on another scale are shuffled together: their "
                "records hold the same three numbers, and the list names both")
def result_copies_share_a_fall(ctx):
    result = outputs(ctx, "signal_reg_copied")
    by_name, listed = _rests_on_checked(ctx, result, "signal_reg_copied")
    one, two = (tuple(by_name.get(n, {}).get(k) for k in REST_KEYS)
                for n in ("f1", "f1_scaled"))
    ctx.record("signal_reg_copied f1 fall", one[2])
    ctx.require(one == two and isinstance(one[2], (int, float)),
                f"on `signal_reg_copied` `f1` has shuffled_score, shuffled_skill, skill_fall "
                f"{one} and `f1_scaled` {two}. `f1_scaled` is 2 x f1 + 3: imputed and scaled, "
                "the models receive the same numbers twice. Columns that are copies of one "
                "another as the models receive them are shuffled together and share one fall "
                "(D78 point 3, D80 point 4); shuffled one at a time each shows a part of it")
    named = [name for name, _ in listed]
    ctx.require({"f1", "f1_scaled"} <= set(named),
                f"headline.rests_on on `signal_reg_copied` names {named}: `f1` and its copy "
                "carry most of the headline, and their shared fall is far above the floor")


@gate.check("leak.coded_copy_excluded", catches=["F32"],
            doc="the target cut into 30 bands with labels in random order is excluded as a "
                "suspected leak, read by its levels")
def leak_coded_copy_excluded(ctx):
    result = outputs(ctx, "leak_reg_coded")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "leak_rule"])}
    band_col = columns.get("amount_band", {})
    got = (band_col.get("role"), band_col.get("reason"), band_col.get("leak_rule"))
    ctx.record("leak_reg_coded amount_band", "/".join(map(str, got)))
    ctx.require(got == ("excluded", "suspected_leak", "predicts_target"),
                f"`amount_band` on `leak_reg_coded` has role, reason, leak_rule {got}; skill is "
                f"{at(result, 'headline.skill')!r}. The column is the target cut into "
                f"{CODED_BANDS} bands of equal count, each named by a label drawn at random: "
                "read by a tree on codes of its sorted labels it is noise, and read by its "
                "levels, the mean target of each level among a fold's training rows, it "
                "predicts the target at about 0.99. A text column, and a numeric one with at "
                "least five training rows for each distinct value, is also read by its levels "
                "(D77 point 3, D78 point 5; spec.md step 8)")
    warned = [w for w in warnings_of(result, "suspected_leak") if w["column"] == "amount_band"]
    ctx.require(len(warned) == 1 and "group_col" in warned[0]["message"],
                f"the `suspected_leak` warnings for `amount_band` on `leak_reg_coded` are "
                f"{[w['message'] for w in warned]}: one names it, and for a column read by its "
                "levels the message says to declare it as group_col if it names the entity "
                "each row belongs to (D78 point 6)")
    kept = [n for n in ("f1", "f2", "n1", "n2", "n3", "region")
            if columns.get(n, {}).get("role") != "feature"]
    ctx.require(not kept, f"{kept} on `leak_reg_coded` are not features: only the coded copy "
                          "of the target carries it")


@gate.check("leak.tied_noise_quiet", catches=["F33"],
            doc="two columns of noise whose values repeat stay features that no warning of "
                "the leak screen names")
def leak_tied_noise_quiet(ctx):
    result = outputs(ctx, "noise_tied")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason"])}
    named = {w["column"] for w in warnings_of(result, "strong_single_column")
             + warnings_of(result, "suspected_leak")}
    for name in ("score", "noise_rounded"):
        got = (columns.get(name, {}).get("role"), columns.get(name, {}).get("reason"))
        ctx.record(f"noise_tied {name}", "/".join(map(str, got)))
        ctx.require(got == ("feature", None) and name not in named,
                    f"`{name}` on `noise_tied` has role, reason {got}, and the leak screen's "
                    f"warnings name {sorted(map(str, named))}. It is noise whose values repeat "
                    "(a whole number from 1 to 40; noise rounded to one decimal place). The "
                    "order reading compares, between every two neighbouring distinct values, "
                    "every row of one with every row of the other: rows of equal value are "
                    "never put in the target's order, which made the target seem to follow "
                    "the column nearly everywhere (D77 point 4, D78 point 7; spec.md step 8)")


@gate.check("leak.changed_cells_excluded", catches=["F34"],
            doc="a copy of a long-tailed target with five cells moved far off is excluded as "
                "a suspected leak")
def leak_changed_cells_excluded(ctx):
    result = outputs(ctx, "skewed_copy")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "leak_rule"])}
    copy = columns.get("amount_copy", {})
    got = (copy.get("role"), copy.get("reason"), copy.get("leak_rule"))
    ctx.record("skewed_copy amount_copy", "/".join(map(str, got)))
    ctx.require(got == ("excluded", "suspected_leak", "predicts_target"),
                f"`amount_copy` on `skewed_copy` has role, reason, leak_rule {got}; skill is "
                f"{at(result, 'headline.skill')!r}. It is 1.07 x amount + 3 with {SKEW_CELLS} "
                f"cells moved up by {SKEW_SIZE} times the target's spread. The target's long "
                "tail marks more than 1% of the training rows as far from the median, so none "
                "is set aside; rule 2 still leaves unscored the rows the column misses by "
                "most, and is read against the fold's training median as well (D77 point 5, "
                "D78 point 7; spec.md step 8)")
    kept = [n for n in ("f1", "f2", "n1") if columns.get(n, {}).get("role") != "feature"]
    ctx.require(not kept, f"{kept} on `skewed_copy` are not features: only the copy of the "
                          "target is excluded")


@gate.check("time.large_holdout_named", catches=["F35"],
            doc="under time order a holdout of 60% of the rows, the last date, is named by "
                "one `holdout_far_above_quarter` warning")
def time_large_holdout_named(ctx):
    result = _with_hint(ctx, "last_stamp", WALK_HINT)
    held = set(holdout_check(ctx, result, "last_stamp"))
    at_date = result["header"].index("date")
    last = max(row[at_date] for row in result["source"])
    want = {i for i, row in enumerate(result["source"]) if row[at_date] == last}
    rows = len(result["source"])
    ctx.require(held == want,
                f"the holdout on `last_stamp` holds {len(held)} rows; it is the latest whole "
                f"timestamps that make a quarter, here the last date alone, {len(want)} of the "
                f"{rows} rows (spec.md step 7)")
    warned = warnings_of(result, "holdout_far_above_quarter")
    ctx.record("last_stamp holdout_far_above_quarter", len(warned))
    ctx.require(len(warned) == 1 and warned[0]["column"] is None
                and f"{len(want)} of the {rows} rows" in warned[0]["message"],
                f"the `holdout_far_above_quarter` warnings on `last_stamp` are "
                f"{[w['message'] for w in warned]}. Whole timestamps make the holdout "
                f"{len(want)} of the {rows} rows ({len(want) / rows:.0%}); at a share of "
                f"{FAR_ABOVE} or more, one warning for the run says how many rows of how many "
                "and why (D77 point 6, D78 point 7; spec.md 2.5)")


# The seven checks of the tenth pass (D85, D88): a target of three classes or more. Each
# reads a run of its own but `multi.signal`, which reads the run of
# `multi.headline_recomputed`, and `multi.class_leak_warned`, which reads that of
# `multi.leak_excluded`.

MULTI_HINT = "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63)."


@gate.check("multi.headline_recomputed", catches=["F36", "F42"],
            doc="three classes: the gate recomputes each class's ROC AUC against the rest from "
                "the p_i columns of predictions.csv, and the headline as their plain mean")
def multi_headline_recomputed(ctx):
    result = outputs(ctx, "signal_multi")
    task = {key: at(result, f"task.{key}") for key in
            ("type", "decided_by", "n_distinct", "classes", "positive_class")}
    ctx.record("signal_multi task", f"{task['type']}/{task['decided_by']}/{task['n_distinct']}/"
                                    f"{task['classes']}/{task['positive_class']}")
    ctx.require(task == {"type": "classification", "decided_by": "rule", "n_distinct": 3,
                         "classes": MULTI_CLASSES, "positive_class": None},
                f"task on `signal_multi` is {task}. The target is text with three values, so "
                "the rule makes it a classification (text can only be classes), n_distinct 3, "
                f"the classes in sorted order {MULTI_CLASSES}, and no positive class with three "
                "classes or more (D88 point 1; contract 1.1, 1.3)")
    for path in ("headline.metric", "cv.metric"):
        ctx.require(at(result, path) == "roc_auc_ovr",
                    f"{path} on `signal_multi` is {at(result, path)!r}; with three classes or "
                    "more the metric is roc_auc_ovr, the mean of the classes' ROC AUC against "
                    "the rest (D88 point 2); never accuracy, and not roc_auc, which names "
                    "another measure")
    ctx.require(at(result, "headline.baseline") == "chance"
                and at(result, "headline.baseline_score") == 0.5,
                f"the baseline on `signal_multi` is {at(result, 'headline.baseline')!r} with "
                f"score {at(result, 'headline.baseline_score')!r}; the baseline of roc_auc_ovr "
                "is chance, 0.5, as for roc_auc (contract 4.1)")
    columns = prediction_columns(3)
    ctx.require(result["prediction_columns"] == columns,
                f"predictions.csv on `signal_multi` was read with the columns "
                f"{result['prediction_columns']}; with three classes it is exactly "
                f"{','.join(columns)}")
    holdout_check(ctx, result, "signal_multi")
    mine = recomputed_class_aucs(result, MULTI_CLASSES)
    reported = at(result, "headline.class_scores", list)
    ctx.require(len(reported) == len(mine) and all(isinstance(r, dict) for r in reported),
                f"headline.class_scores on `signal_multi` is {reported!r}; it holds one record "
                "for each class, in the order of task.classes (contract 4.3)")
    for i, ((cls, n_holdout, value), record) in enumerate(zip(mine, reported)):
        ctx.record(f"signal_multi recomputed AUC of {cls}", value)
        got = tuple(record.get(key) for key in ("class", "n_holdout", "score", "skill"))
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in got[2:])
        ctx.require(got[0] == cls and got[1] == n_holdout and numbers
                    and close(got[2], value) and close(got[3], 2 * value - 1),
                    f"headline.class_scores[{i}] on `signal_multi` is {record}; the gate counts "
                    f"{n_holdout} holdout rows of {cls!r} in predictions.csv, and recomputes its "
                    f"ROC AUC against the rest from column p_{i} as {value:.6g} (skill "
                    f"{2 * value - 1:.6g}). Record i is the class task.classes[i], scored on "
                    "column p_i: a record out of order, or a column out of class order, "
                    "reports one class's score under another's name")
    want = mean([value for _, _, value in mine])
    score = at(result, "headline.score", "number")
    ctx.record("signal_multi recomputed macro AUC", want)
    shares = mean([n * value for _, n, value in mine]) * len(mine) / len(result["predictions"])
    ctx.require(close(score, want),
                f"headline.score on `signal_multi` is {score:.6g}; the plain mean of the three "
                f"class values the gate recomputes from predictions.csv is {want:.6g} (weighted "
                f"by the classes' holdout rows it would be {shares:.6g}). Each class counts "
                "equally (D85, D88 point 2): weighted by its share, the common classes decide "
                "the headline and a rare one hardly counts")
    ctx.require(close(at(result, "headline.skill", "number"), 2 * want - 1),
                f"headline.skill on `signal_multi` is {at(result, 'headline.skill'):.6g}; "
                f"2 x score - 1 is {2 * want - 1:.6g}")
    _not_a_cv_score(ctx, result, score, "signal_multi")


@gate.check("multi.signal", catches=["F37"],
            doc="clear skill on three classes, and `west`, the class the features set furthest "
                "apart, has the highest class score")
def multi_signal(ctx):
    result = outputs(ctx, "signal_multi")
    mine = recomputed_class_aucs(result, MULTI_CLASSES)
    top = max(value for _, _, value in mine)
    ctx.record("signal_multi top class", [cls for cls, _, value in mine if value == top])
    values = ", ".join(f"{cls} {value:.4f}" for cls, _, value in mine)
    band(ctx, at(result, "headline.skill", "number"), "signal_multi", "skill on signal_multi",
         f"the classes are told apart by f1 and f2 (class values recomputed from "
         f"predictions.csv: {values}). Near zero: the probability columns are out of class "
         "order where they are read, so each class is scored on another's column. Too high: "
         "something leaks")
    west = dict((cls, value) for cls, _, value in mine)["west"]
    ctx.require(all(west > value for cls, _, value in mine if cls != "west"),
                f"on `signal_multi` the class values recomputed from predictions.csv are "
                f"{values}: `west` (mean f2 of 2.5 against 0) is the class the features set "
                "furthest apart and must have the highest. Column p_i must be the probability "
                "of task.classes[i] (contract 3.2, 7.1): columns in another order give each "
                "class the score of another")


@gate.check("multi.noise", catches=["F1"],
            doc="no skill where four classes are drawn independently of 300 noise columns")
def multi_noise(ctx):
    result = outputs(ctx, "noise_multi")
    band(ctx, at(result, "headline.skill", "number"), "noise_multi", "skill on noise_multi",
         "the four classes are drawn with equal shares independently of all 300 columns, so "
         "honest skill is about zero. The chosen model was refitted on rows that include the "
         "holdout, or a fitted step saw the holdout")


@gate.check("multi.rare_class_stops", catches=["F38"],
            doc="a class of 6 rows, under the floor of 10, stops the run with `too_few_rows` "
                "naming it")
def multi_rare_class_stops(ctx):
    what = (f"`west` has {RARE_CLASS_ROWS} rows, under the floor of 10 rows of every class; "
            "nothing is dropped or merged on the caller's behalf (D88 point 3; contract 2.1)")
    stopped(ctx, "rare_class", "too_few_rows", what)
    result = run(ctx, "rare_class")
    ctx.require("west" in result["stderr"],
                f"the tool stopped on `rare_class` with `too_few_rows` but did not name the "
                f"class `west`: {what}, and the message names the classes under the floor. "
                f"stderr was: {_tail(result['stderr'], 400)}")


@gate.check("multi.leak_excluded", catches=["F2", "F40"],
            doc="three classes: an exact copy of the class and a number filled in for one "
                "class only are excluded with their rules; f1 stays a feature")
def multi_leak_excluded(ctx):
    result = outputs(ctx, "leak_multi")
    columns = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                                 "leak_rule"])}
    skill = at(result, "headline.skill", "number")
    for name, rule, why in (("region_code", "predicts_target",
                             "it is a whole number for each class, an exact copy of the class"),
                            ("refund_amount", "missing_by_class",
                             "it is filled in only for the rows of `west`, the last class in "
                             "class order: missing for all of `north` and none of `west`")):
        got = columns.get(name, {})
        ctx.record(f"leak_multi {name}",
                   f"{got.get('role')}/{got.get('reason')}/{got.get('leak_rule')}")
        ctx.require((got.get("role"), got.get("reason"), got.get("leak_rule")) ==
                    ("excluded", "suspected_leak", rule),
                    f"`{name}` on `leak_multi` has role {got.get('role')!r}, reason "
                    f"{got.get('reason')!r}, leak_rule {got.get('leak_rule')!r}: {why}, so it "
                    f"must be excluded as a suspected leak by {rule!r} (skill is {skill:.4f}). "
                    "With three classes rule 1 compares every class: missing for more than 95% "
                    "of one and less than 5% of another, whichever two they are (D88 point 4; "
                    "contract 5.1); rule 2 reads the macro skill of every reader (5.2, 5.3)")
        ctx.require(any(w["column"] == name for w in warnings_of(result, "suspected_leak")),
                    f"no warning with code `suspected_leak` names `{name}` on `leak_multi`")
    f1 = columns.get("f1", {})
    named = [w["code"] for w in records(result, "warnings", ["code", "column", "message"])
             if w["column"] == "f1"]
    ctx.record("leak_multi f1", f"{f1.get('role')}/{named}")
    ctx.require(f1.get("role") == "feature" and not named,
                f"`f1` on `leak_multi` has role {f1.get('role')!r} and the warnings {named} name "
                "it. It is an honest feature that sets east apart (mean 1.2 against 0), far "
                "from either cut-off of the screen: a screen that flags it throws signal away "
                "(D11)")


@gate.check("multi.class_leak_warned", catches=["F39"],
            doc="a column that gives one class of three away stays a feature, with one "
                "`strong_single_column` warning that names the class")
def multi_class_leak_warned(ctx):
    result = outputs(ctx, "leak_multi")
    got = {c["name"]: c for c in records(result, "columns", ["name", "role", "reason",
                                                             "leak_rule"])}.get("west_flag", {})
    warned = [w for w in warnings_of(result, "strong_single_column")
              if w["column"] == "west_flag"]
    ctx.record("leak_multi west_flag", f"{got.get('role')}/{len(warned)}")
    ctx.require(got.get("role") == "feature",
                f"`west_flag` on `leak_multi` has role {got.get('role')!r} (reason "
                f"{got.get('reason')!r}, leak_rule {got.get('leak_rule')!r}). It is 1 for the "
                "rows of west and 0 otherwise: it tells one class from the rest cleanly and the "
                "other two not at all, so its macro skill is about one half, below both "
                "cut-offs. It is kept, and warned about by the class reading (D88 point 4; "
                "contract 5.4); one class that an honest column separates is common")
    ctx.require(len(warned) == 1,
                f"{len(warned)} `strong_single_column` warning(s) name `west_flag` on "
                f"`leak_multi`: {[w['message'] for w in warned]}. Read by the average over the "
                "classes alone its skill is about one half and nothing is said; each class's "
                "own skill against the rest is read too, and west's is about 1.000, at least "
                "0.98, so one warning names the column and the class (contract 5.4)")
    rest = warned[0]["message"].replace("west_flag", "")
    ctx.require("west" in rest,
                f"the `strong_single_column` warning for `west_flag` on `leak_multi` says "
                f"{warned[0]['message']!r}: it must name the class the column tells apart from "
                "the rest, `west` (contract 5.4)")


@gate.check("multi.class_missing_stops", catches=["F41"],
            doc="under time order a class with no row in the holdout stops the run with "
                "`class_missing` naming it")
def multi_class_missing_stops(ctx):
    what = (f"`west` has rows in the first {LATE_WEST_UNTIL} of {LATE_DAYS} days only, and the "
            "holdout is the latest quarter of the days, so it holds no row of west: a score "
            "over the other classes would be about fewer classes in silence (D88 point 3; "
            "contract 2.5). This run passes `--time-col date --no-entities`")
    stopped(ctx, "late_class", "class_missing", what)
    result = run(ctx, "late_class")
    ctx.require("west" in result["stderr"],
                f"the tool stopped on `late_class` with `class_missing` but did not name the "
                f"class `west`: {what}. stderr was: {_tail(result['stderr'], 400)}")


# The six checks of the eleventh pass (CP12, D90): a caller's override of column roles,
# `--role COLUMN=ROLE`. Every run passes `--no-time-order --no-entities` under the fast
# profile, and no check asserts a band. `roles.screen_reads_the_others` reads the run of
# `roles.leak_kept_and_named`; `roles.excluded_reaches_no_model` reads two runs.

ROLES_HINT = "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63)."


def _column_records(result):
    return {c["name"]: c for c in records(result, "columns",
                                          ["name", "role", "kind", "reason", "leak_rule"])}


def _role_of(record):
    return f"{record.get('role')}/{record.get('kind')}/{record.get('reason')}/" \
           f"{record.get('leak_rule')}"


@gate.check("roles.excluded_reaches_no_model", catches=["F43"],
            doc="a column the caller excludes is recorded as excluded_by_caller and reaches no "
                "model: the predictions and the headline equal those of the table without it")
def roles_excluded_reaches_no_model(ctx):
    excluded, dropped = outputs(ctx, "roles_excluded"), outputs(ctx, "roles_dropped")
    f1 = _column_records(excluded).get("f1", {})
    ctx.record("roles_excluded f1", _role_of(f1))
    ctx.require((f1.get("role"), f1.get("reason")) == ("excluded", "excluded_by_caller"),
                f"`f1` on `roles_signal` under `--role f1=excluded` has role {f1.get('role')!r} "
                f"and reason {f1.get('reason')!r}. The rules of step 5 make it a numeric feature, "
                "so the caller's override gives it the role excluded and the reason "
                "excluded_by_caller (CP12 section 3). " + ROLES_HINT)
    given = at(excluded, "input.roles")
    ctx.record("roles_excluded input.roles", given)
    ctx.require(given == {"f1": "excluded"},
                f"input.roles on `roles_signal` under `--role f1=excluded` is {given!r}; it is "
                "the override as passed, {\"f1\": \"excluded\"} (CP12 section 5)")
    same_file = excluded["predictions_bytes"] == dropped["predictions_bytes"]
    ctx.record("roles_excluded predictions.csv equals roles_dropped", same_file)
    if not same_file:
        mine = {p: g for p, _, g in excluded["predictions"]}
        theirs = {p: g for p, _, g in dropped["predictions"]}
        differ = [p for p in sorted(set(mine) | set(theirs)) if mine.get(p) != theirs.get(p)]
        shown = ", ".join(f"row {p}: {mine.get(p)!r} against {theirs.get(p)!r}"
                          for p in differ[:3])
        ctx.require(False,
                    f"predictions.csv of `roles_excluded` (`roles_signal`, `--role f1=excluded`) "
                    f"is not byte for byte that of `roles_dropped` (`roles_signal_dropped`, the "
                    f"same rows and values without `f1`): {len(differ)} holdout row(s) differ "
                    f"({shown or 'the rows are the same; the text differs'}). The target is "
                    "2 x f1 plus noise, so a model that is handed f1 predicts far better: a "
                    "column the caller excluded is recorded as excluded and still reaches the "
                    "models, or it changes which rows are split or how (CP12 section 3: it "
                    "reaches no model, and in every step it is an excluded column like any "
                    "other)")
    for path in ("headline.score", "headline.baseline_score", "headline.model"):
        mine, theirs = at(excluded, path), at(dropped, path)
        ctx.record(f"roles_excluded {path}", mine)
        ctx.require(mine == theirs,
                    f"{path} is {mine!r} on `roles_excluded` and {theirs!r} on `roles_dropped`, "
                    "the same table without `f1`. Excluding a column by the override must give "
                    "exactly the run of the table without it: f1 reached a model, or its "
                    "presence moved the split, the folds or the choice (CP12 section 3)")


@gate.check("roles.leak_kept_and_named", catches=["F44"],
            doc="a copy of the target the caller keeps as a feature stays one, with its "
                "leak_rule and one leak_screen_overridden warning")
def roles_leak_kept_and_named(ctx):
    result = outputs(ctx, "roles_leak_kept")
    copy_a = _column_records(result).get("copy_a", {})
    ctx.record("roles_leak_kept copy_a", _role_of(copy_a))
    ctx.require((copy_a.get("role"), copy_a.get("reason"), copy_a.get("leak_rule")) ==
                ("feature", None, "predicts_target"),
                f"`copy_a` on `roles_leak` under `--role copy_a=feature` has role "
                f"{copy_a.get('role')!r}, reason {copy_a.get('reason')!r} and leak_rule "
                f"{copy_a.get('leak_rule')!r}. It is 3 x amount + 1, an exact copy of the target "
                "up to a line, so rule 2 of the screen applies to it; the caller's override "
                "keeps it a feature, with reason null, and leak_rule says which rule applied, "
                "predicts_target (CP12 section 4). A null leak_rule loses the screen's verdict. "
                + ROLES_HINT)
    told = warnings_of(result, "leak_screen_overridden")
    ctx.record("roles_leak_kept leak_screen_overridden", [w["column"] for w in told])
    ctx.require(len(told) == 1 and told[0]["column"] == "copy_a",
                f"the `leak_screen_overridden` warnings on `roles_leak` under `--role "
                f"copy_a=feature` name {[w['column'] for w in told]}; exactly one is raised, "
                "naming `copy_a`, the column the override kept where the screen would exclude "
                "it (CP12 section 4)")
    for code in ("suspected_leak", "strong_single_column"):
        named = [w["message"] for w in warnings_of(result, code) if w["column"] == "copy_a"]
        ctx.require(not named,
                    f"a `{code}` warning names `copy_a` on `roles_leak` under `--role "
                    f"copy_a=feature`: {named}. A column the override keeps is not a suspected "
                    "leak (it is not excluded), and the readings of the warning tier are not "
                    "asked for it: its one warning is `leak_screen_overridden` (CP12 section 4)")


@gate.check("roles.screen_reads_the_others", catches=["F45"],
            doc="one feature override does not switch the leak screen off: a second copy of the "
                "target is still excluded, and the honest columns stay quiet features")
def roles_screen_reads_the_others(ctx):
    result = outputs(ctx, "roles_leak_kept")
    columns = _column_records(result)
    copy_b = columns.get("copy_b", {})
    ctx.record("roles_leak_kept copy_b", _role_of(copy_b))
    ctx.require((copy_b.get("role"), copy_b.get("reason"), copy_b.get("leak_rule")) ==
                ("excluded", "suspected_leak", "predicts_target"),
                f"`copy_b` on `roles_leak` under `--role copy_a=feature` has role "
                f"{copy_b.get('role')!r}, reason {copy_b.get('reason')!r} and leak_rule "
                f"{copy_b.get('leak_rule')!r}. It is -2 x amount + 5, an exact copy of the "
                "target up to a line, and roles does not name it: the screen reads it as "
                "before and excludes it by predicts_target. An override of one column does not "
                "switch the screen off for another (CP12 section 4)")
    ctx.require(any(w["column"] == "copy_b" for w in warnings_of(result, "suspected_leak")),
                "no warning with code `suspected_leak` names `copy_b` on `roles_leak` under "
                "`--role copy_a=feature`; the column the screen excludes has one (spec.md 5.3)")
    for name in ("f1", "f2", "f3"):
        got = columns.get(name, {})
        ctx.record(f"roles_leak_kept {name}", _role_of(got))
        ctx.require(got.get("role") == "feature" and got.get("leak_rule") is None,
                    f"`{name}` on `roles_leak` under `--role copy_a=feature` has role "
                    f"{got.get('role')!r}, reason {got.get('reason')!r} and leak_rule "
                    f"{got.get('leak_rule')!r}. It is an honest column (f1 carries signal at "
                    "an R squared of about 0.7, f2 and f3 are noise): a feature, and no rule "
                    "of the screen applies to it, so its leak_rule is null")


@gate.check("roles.codes_forced_in", catches=["F46"],
            doc="dates written as whole numbers and a whole-number identifier, named feature by "
                "the caller, are numeric features with one role_overridden warning each, and "
                "the dates still have their date_column_undeclared warning")
def roles_codes_forced_in(ctx):
    result = outputs(ctx, "roles_codes_in")
    columns = _column_records(result)
    told = warnings_of(result, "role_overridden")
    ctx.record("roles_codes_in role_overridden", [w["column"] for w in told])
    for name, why, rule in (("batch", "datetime", "rule 2a: whole numbers that read as dates "
                                                  "written YYYYMMDD, 400 distinct days"),
                            ("row_id", "id_like", "rule 8b: 1 to 1,200 in file order")):
        got = columns.get(name, {})
        ctx.record(f"roles_codes_in {name}", _role_of(got))
        ctx.require((got.get("role"), got.get("kind")) == ("feature", "numeric"),
                    f"`{name}` on `roles_codes` under `--role batch=feature --role "
                    f"row_id=feature` has role {got.get('role')!r}, kind {got.get('kind')!r} and "
                    f"reason {got.get('reason')!r}. Without the override {rule} excludes it as "
                    f"{why}; named feature, rules 2a, 6a and 8b are not asked for it, and rules "
                    "3 and 8c make it a numeric feature (CP12 section 3). An override that is "
                    "recorded and not applied leaves it excluded. " + ROLES_HINT)
        mine = [w["message"] for w in told if w["column"] == name]
        ctx.require(len(mine) == 1 and why in mine[0],
                    f"the `role_overridden` warnings that name `{name}` on `roles_codes` are "
                    f"{mine}; exactly one is raised, holding the reason the rule would have "
                    f"given, {why!r} (CP12 section 3)")
    others = [w["column"] for w in told if w["column"] not in ("batch", "row_id")]
    ctx.require(not others,
                f"`role_overridden` warnings on `roles_codes` name {others}, which roles does "
                "not name: the warning is for a column the override brought in")
    named = [w["message"] for w in warnings_of(result, "date_column_undeclared")
             if w["column"] == "batch"]
    ctx.require(len(named) == 1,
                f"the `date_column_undeclared` warnings that name `batch` on `roles_codes` are "
                f"{named}; exactly one is raised. Forced in, `batch` is a numeric feature, and "
                "the tool still reads it as dates written YYYYMMDD: under `--no-time-order` its "
                "doubt about the caller's statement is said, beside the role_overridden "
                "warning (CP12 11.2; it replaces section 3's paragraph on the statements)")
    bypass = warnings_of(result, "copies_rule_bypassed")
    ctx.require(not bypass,
                f"`roles_codes` under `--role batch=feature --role row_id=feature` carries "
                f"{len(bypass)} `copies_rule_bypassed` warning(s): {[w['message'] for w in bypass]}. "
                "No row of that table is written twice, so the count over the other features "
                "and the target does not meet the rule of step 8a, and nothing was hidden "
                "(CP12 11.1)")
    opened = columns.get("opened", {})
    ctx.record("roles_codes_in opened", _role_of(opened))
    warned = [w for w in warnings_of(result, "date_column_undeclared")
              if w["column"] == "opened"]
    ctx.require((opened.get("role"), opened.get("reason")) == ("excluded", "datetime")
                and len(warned) == 1,
                f"`opened` on `roles_codes` has role {opened.get('role')!r} and reason "
                f"{opened.get('reason')!r}, with {len(warned)} `date_column_undeclared` "
                "warning(s). It holds ISO 8601 dates and roles does not name it: it is excluded "
                "as datetime, as before, and under `--no-time-order` one warning names it")


@gate.check("roles.refused_stops", catches=["F47"],
            doc="a date column in text named feature by the caller stops the run with "
                "role_override_refused, naming it")
def roles_refused_stops(ctx):
    what = ("`opened` holds ISO 8601 dates written as text, excluded by rule 4 of step 5, a "
            "rule the override does not set aside, so `--role opened=feature` cannot be "
            "honoured and nothing may be written (CP12 section 3). " + ROLES_HINT)
    stopped(ctx, "roles_refused", "role_override_refused", what)
    result = run(ctx, "roles_refused")
    ctx.require(result["rc"] == 3,
                f"the tool exited {result['rc']} on `roles_codes` under `--role opened=feature`; "
                "role_override_refused is a named error of the function, exit code 3 (CP12 "
                "section 7)")
    ctx.require("'opened'" in result["stderr"] and "datetime" in result["stderr"],
                f"the tool stopped on `roles_codes` with `role_override_refused` but the message "
                f"does not name `'opened'` (as Python's repr writes it) with its reason "
                f"`datetime`: {what}. stderr was: {_tail(result['stderr'], 400)}")


@gate.check("roles.unknown_column_stops", catches=["F48"],
            doc="a column named by --role that the table does not hold stops the run with "
                "column_not_found, naming it")
def roles_unknown_column_stops(ctx):
    what = ("`--role f9=excluded` names a column `roles_codes` does not hold; a key of roles "
            "that is no column is column_not_found, never dropped in silence (CP12 section 2). "
            + ROLES_HINT)
    stopped(ctx, "roles_unknown", "column_not_found", what)
    result = run(ctx, "roles_unknown")
    ctx.require(result["rc"] == 3,
                f"the tool exited {result['rc']} on `roles_codes` under `--role f9=excluded`; "
                "column_not_found is a named error of the function, exit code 3 (CP12 "
                "section 2)")
    ctx.require("f9" in result["stderr"],
                f"the tool stopped on `roles_codes` with `column_not_found` but did not name "
                f"`f9`: {what}. stderr was: {_tail(result['stderr'], 400)}")


@gate.check("roles.copies_bypass_named", catches=["F49"],
            doc="a table with every row written twice finishes once its identifier is forced "
                "in, and one copies_rule_bypassed warning says so, with the gate's own count")
def roles_copies_bypass_named(ctx):
    result = outputs(ctx, "roles_dup_forced")
    label = "`roles_dup_noise` under `--role row_id=feature`"
    row_id = _column_records(result).get("row_id", {})
    ctx.record("roles_dup_forced row_id", _role_of(row_id))
    told = [w for w in warnings_of(result, "role_overridden") if w["column"] == "row_id"]
    ctx.require((row_id.get("role"), row_id.get("kind")) == ("feature", "numeric")
                and len(told) == 1,
                f"`row_id` on {label} has role {row_id.get('role')!r}, kind "
                f"{row_id.get('kind')!r}, with {len(told)} `role_overridden` warning(s). It "
                "counts 1 to 1,200 in file order, so rule 8b would exclude it; forced in, it is "
                "a numeric feature named by one role_overridden warning (CP12 section 3). "
                + ROLES_HINT)
    copies = at(result, "validation.n_holdout_copies")
    ctx.record("roles_dup_forced n_holdout_copies", copies)
    ctx.require(copies == 0,
                f"validation.n_holdout_copies on {label} is {copies!r}. The count of step 8a "
                "compares every feature, `row_id` among them (CP12 11.1 as the owner ruled "
                "it, D91), and `row_id` differs between the two writings of each row, so the "
                "count is 0")
    # the gate's own second count: holdout rows (predictions.csv) with a training row (every
    # other source row: none is dropped, none capped) equal in n1, n2, n3 and the target
    header, source = result["header"], result["source"]
    keep = [header.index(name) for name in ("n1", "n2", "n3", result["target"])]
    held = {position for position, _, _ in result["predictions"]}
    key = lambda row: tuple(row[i].strip() for i in keep)  # noqa: E731
    training = {key(row) for i, row in enumerate(source) if i not in held}
    second = sum(1 for i in held if key(source[i]) in training)
    ctx.record("roles_dup_forced the gate's second count", second)
    bypass = warnings_of(result, "copies_rule_bypassed")
    ctx.require(len(bypass) == 1 and bypass[0]["column"] is None,
                f"{len(bypass)} `copies_rule_bypassed` warning(s) on {label} "
                f"({[w['message'] for w in bypass]}). The gate counts {second} of the "
                f"{len(held)} holdout rows with a training row equal in n1, n2, n3 and the "
                "target: the second count meets the rule of step 8a and the count over every "
                "feature does not, so exactly one warning, column null, says the forced-in "
                "column hid the copies (CP12 11.1). With none, recall is reported as skill in "
                "silence")
    message = bypass[0]["message"]
    numbers = [int(n) for n in re.findall(r"(?<![\d.])\d+(?![\d.])", message)]
    ctx.require("'row_id'" in message and second in numbers,
                f"the `copies_rule_bypassed` message on {label} is {message!r}: it must hold "
                f"`'row_id'`, as Python's repr writes it, and the second count as a whole "
                f"number, {second} by the gate's own count from predictions.csv and the source "
                "(CP12 11.1)")


# The seven checks of the twelfth pass (CP13, D67, D75, D92): the caller's families,
# `--models`, the iteration cap, `--max-iter`, and the `network` family. Every run passes
# `--no-time-order --no-entities`. The four `models.`/`maxiter.` checks read the three
# fast runs of `models_signal`; the three `network.` checks read the four full-profile
# runs and are slow. Two assert a measured band: `network.learns_the_rings` and
# `network.noise`.

MODELS_HINT = "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63)."
# The svm's usual settings, (C, gamma), index 0 first (CP17, D109).
SVM_SETTINGS = [(1.0, "scale"), (10.0, "scale"), (10.0, 0.1), (10.0, 0.01), (100.0, 0.01),
                (100.0, 0.001)]
# The network's grid, index 0 first, as models[].params writes it (CP13 section 4).
NETWORK_PARAMS = [{"hidden_layer_sizes": [100], "alpha": 0.0001},
                  {"hidden_layer_sizes": [100], "alpha": 0.01},
                  {"hidden_layer_sizes": [32], "alpha": 0.0001},
                  {"hidden_layer_sizes": [32], "alpha": 0.01},
                  {"hidden_layer_sizes": [64, 32], "alpha": 0.0001},
                  {"hidden_layer_sizes": [64, 32], "alpha": 0.01}]
WHOLE_NUMBERS = re.compile(r"(?<![\d.])\d+(?![\d.])")


def _configs(result):
    return [m["config"] for m in records(result, "models", ["config", "family", "params"])]


@gate.check("models.only_named_run", catches=["F50"],
            doc="`--models linear` under the fast profile: the models table holds linear-0 and "
                "nothing else, and input.models is [\"linear\"]")
def models_only_named_run(ctx):
    result = outputs(ctx, "models_only_linear")
    configs = _configs(result)
    given = at(result, "input.models")
    n_configs = at(result, "cv.n_configurations")
    ctx.record("models_only_linear configurations", configs)
    ctx.record("models_only_linear input.models", given)
    ctx.require(configs == ["linear-0"],
                f"the models table on `models_signal` under `--profile fast --models linear` "
                f"lists {configs}. The caller named one family, so linear-0, the fast profile's "
                "one linear configuration, runs and nothing else (CP13 2.1): a family the caller "
                "did not name never runs, and a `models` that is recorded and not applied "
                "measures the default set under the caller's name. " + MODELS_HINT)
    ctx.require(given == ["linear"],
                f"input.models on `models_signal` under `--models linear` is {given!r}; it is the "
                "list of the families whose configurations are in the models table, in table "
                "order: [\"linear\"] (CP13 section 5)")
    ctx.require(n_configs == 1,
                f"cv.n_configurations on `models_signal` under `--models linear` is {n_configs!r}; "
                "one configuration ran, linear-0")


@gate.check("models.left_out_named", catches=["F51"],
            doc="`--models linear` under the fast profile leaves out `tree`: one "
                "default_family_left_out warning names it")
def models_left_out_named(ctx):
    result = outputs(ctx, "models_only_linear")
    told = warnings_of(result, "default_family_left_out")
    ctx.record("models_only_linear default_family_left_out", len(told))
    ctx.require(len(told) == 1 and told[0]["column"] is None,
                f"{len(told)} `default_family_left_out` warning(s) on `models_signal` under "
                f"`--profile fast --models linear` ({[w['message'] for w in told]}). The fast "
                "profile's default set is linear and tree; the caller named linear only, so "
                "exactly one warning, column null, says that tree was left out: the headline "
                "measures fewer kinds of model than the tool's default, and a low score from it "
                "says less (CP13 3.1). " + MODELS_HINT)
    message = told[0]["message"]
    ctx.require("tree" in message and "models" in message,
                f"the `default_family_left_out` message on `models_signal` is {message!r}: it "
                "must name every default family left out, here `tree`, and hold the word "
                "`models` (CP13 3.1)")


@gate.check("maxiter.cap_named", catches=["F52"],
            doc="`--max-iter 1`: input.max_iter is 1 and one not_converged warning names "
                "linear-0, the cap and max_iter; no such warning at the default cap")
def maxiter_cap_named(ctx):
    capped, plain_run = outputs(ctx, "models_cap_one"), outputs(ctx, "models_only_linear")
    cap = at(capped, "input.max_iter")
    ctx.record("models_cap_one input.max_iter", cap)
    ctx.require(cap == 1 and not isinstance(cap, bool),
                f"input.max_iter on `models_signal` under `--profile fast --max-iter 1` is "
                f"{cap!r}; it is the cap the caller passed, the whole number 1 (CP13 section 5). "
                + MODELS_HINT)
    told = warnings_of(capped, "not_converged")
    ctx.record("models_cap_one not_converged", [w["message"] for w in told])
    ctx.require(len(told) == 1 and told[0]["column"] is None,
                f"{len(told)} `not_converged` warning(s) on `models_signal` under `--max-iter 1` "
                f"({[w['message'] for w in told]}). The logistic regression of linear-0 stops "
                "after one iteration, far from converged, and scikit-learn says so with a "
                "ConvergenceWarning: exactly one warning, column null, names every "
                "configuration with a fit that reached the cap (CP13 3.2). With none, a model "
                "stopped at its cap is scored as if it had converged, in silence")
    message = told[0]["message"]
    numbers = [int(n) for n in WHOLE_NUMBERS.findall(message)]
    ctx.require("linear-0" in message and "tree-0" not in message and 1 in numbers
                and "max_iter" in message,
                f"the `not_converged` message on `models_signal` under `--max-iter 1` is "
                f"{message!r}: it must name linear-0 (and not tree-0, which has no cap), hold "
                "the cap 1 as a whole number in digits, and the word `max_iter` (CP13 3.2)")
    default_cap = at(plain_run, "input.max_iter")
    others = warnings_of(plain_run, "not_converged")
    ctx.record("models_only_linear not_converged", len(others))
    ctx.require(default_cap == 1000 and not others,
                f"on `models_signal` under `--models linear`, with no --max-iter, input.max_iter "
                f"is {default_cap!r} and the `not_converged` warnings are "
                f"{[w['message'] for w in others]}. At the default cap of 1000 the logistic "
                "regression converges on this table, so no warning names it: a warning raised "
                "whatever happened says nothing (CP13 3.2)")


@gate.check("models.fast_network_stops", catches=["F53"],
            doc="`--profile fast --models linear,network` stops with input_error naming "
                "network and full; nothing is written")
def models_fast_network_stops(ctx):
    what = ("the fast profile is its two small models, linear and tree; `network` under "
            "`--profile fast` is an InputError before anything is loaded, never a family "
            "dropped in silence (CP13 2.1, 2.3). " + MODELS_HINT)
    stopped(ctx, "models_fast_network", "input_error", what)
    result = run(ctx, "models_fast_network")
    ctx.require(result["rc"] == 3,
                f"the tool exited {result['rc']} on `models_signal` under `--profile fast "
                "--models linear,network`; a named error of the function is exit code 3 (a "
                "refusal of argparse, exit 2, is only for a name that is no family)")
    message = result["stderr"].split("input_error", 1)[-1]
    ctx.require("network" in message and "full" in message,
                f"the tool stopped on `models_signal` with `input_error` but the message does "
                f"not hold both `network` and `full`: {what}. stderr was: "
                f"{_tail(result['stderr'], 400)}")


@gate.check("network.learns_the_rings", catches=["F54"], slow=True,
            doc="full profile on a ring: the linear model alone has no skill, and with the "
                "network the headline is far above it and a network configuration is chosen")
def network_learns_the_rings(ctx):
    alone, both = outputs(ctx, "network_rings_linear"), outputs(ctx, "network_rings_both")
    for result, run_name, families in ((alone, "network_rings_linear", ["linear"]),
                                       (both, "network_rings_both", ["linear", "network"])):
        given = at(result, "input.models")
        configs = _configs(result)
        want = [f"{f}-{i}" for f in families for i in range(6)]
        ctx.record(f"{run_name} configurations", len(configs))
        ctx.require(given == families and configs == want,
                    f"on `network_rings` under `--profile full --models {','.join(families)}` "
                    f"input.models is {given!r} and the models table lists {configs}; the "
                    f"families named run, in the fixed order, six configurations each under "
                    f"the full profile: {want} (CP13 2.1). " + MODELS_HINT)
    params = [m["params"] for m in records(both, "models", ["config", "params"])
              if str(m["config"]).startswith("network-")]
    ctx.require(params == NETWORK_PARAMS,
                f"the params of network-0 to network-5 on `network_rings` are {params}; each "
                "holds exactly the two grid arguments, hidden_layer_sizes as a list of whole "
                f"numbers: {NETWORK_PARAMS} (CP13 section 4)")
    skill_alone = at(alone, "headline.skill", "number")
    skill_both = at(both, "headline.skill", "number")
    chosen = at(both, "headline.model")
    ctx.record("network_rings_linear skill", skill_alone)
    ctx.record("network_rings_both skill", skill_both)
    ctx.record("network_rings_both chosen", chosen)
    band(ctx, skill_alone, "network_rings_linear", "skill on network_rings, --models linear",
         "the class is whether (x1, x2) lies inside a ring about the origin, which no straight "
         "line separates, so a linear model alone has about no skill. Far above zero: the "
         "linear family is not what ran, or something leaks")
    band(ctx, skill_both, "network_rings_both", "skill on network_rings, --models linear,network",
         f"the network learns the ring (the linear model alone: {skill_alone:.4f}). Near the "
         "linear model's skill: the network configurations are not a multi-layer perceptron "
         "really fitted (CP13 section 4: MLPClassifier, adam, relu, learning rate 0.01, "
         "trained pass by pass by the tool's own loop and stopped on the log loss of an inner "
         "tenth, patience 30), or its probabilities are read from the wrong column")
    ctx.require(isinstance(chosen, str) and chosen.startswith("network-"),
                f"the chosen configuration on `network_rings` under `--models linear,network` is "
                f"{chosen!r}, with skill {skill_both:.4f}; the network, which learns the ring, "
                "must be chosen over the linear model, which cannot")


@gate.check("network.noise", catches=["F55"], slow=True,
            doc="full profile, the network alone, on a regression of noise with a target near "
                "1,000: no skill, and the predictions on the target's scale")
def network_noise(ctx):
    result = outputs(ctx, "network_noise_alone")
    given = at(result, "input.models")
    configs = _configs(result)
    ctx.require(given == ["network"] and configs == [f"network-{i}" for i in range(6)],
                f"on `network_noise` under `--profile full --models network` input.models is "
                f"{given!r} and the models table lists {configs}; the network alone runs, "
                "network-0 to network-5 (CP13 2.1). " + MODELS_HINT)
    holdout_check(ctx, result, "network_noise")
    guesses = [guess for _, _, guess in result["predictions"]]
    mean_pred = mean(guesses)
    truth = [float(t) for _, t, _ in result["predictions"]]
    ctx.record("network_noise mean y_pred", mean_pred)
    low, high = NETWORK_NOISE_MEAN_PRED
    ctx.require(low <= mean_pred <= high,
                f"the mean of y_pred on `network_noise` is {mean_pred:.6g}, outside the measured "
                f"band [{low}, {high}] (the holdout's mean target is {mean(truth):.6g}). The "
                "target is 1,000 + 250 x noise and the network is fitted on it standardised by "
                "the mean and deviation of each fit's rows; its predictions must be turned back "
                "(x deviation + mean) before they are scored or written (CP13 section 4). Near "
                "0: they never were")
    score = at(result, "headline.score", "number")
    ctx.require(close(score, mse(truth, guesses)),
                f"headline.score on `network_noise` is {score:.6g}; the squared error the gate "
                f"recomputes from predictions.csv is {mse(truth, guesses):.6g}")
    band(ctx, at(result, "headline.skill", "number"), "network_noise",
         "skill on network_noise, --models network",
         "the target is drawn apart from all six columns, so honest skill is about zero. Far "
         "below: the network's predictions are on another scale than the target (never turned "
         "back from the standardised target). Far above: a fitted step saw the holdout")


@gate.check("network.deterministic", catches=["F56"], slow=True,
            doc="the network alone, the same call twice: identical files apart from meta.timing")
def network_deterministic(ctx):
    first, second = outputs(ctx, "network_noise_alone"), outputs(ctx, "network_noise_again")
    a, b = _without(first["doc"], "meta.timing"), _without(second["doc"], "meta.timing")
    ctx.record("network deterministic", a == b)
    ctx.require(a == b,
                "two identical calls on `network_noise` under `--profile full --models network "
                "--seed 0` wrote different profile.json files: "
                f"{_same_json(a, b, 'profile.json') or 'the files are not identical'}. The "
                "network takes random_state=seed: its starting weights, the order of its passes "
                "and the inner tenth of each fit's rows (train_test_split, random_state=seed) "
                "are drawn from it (CP13 section 4)")
    ctx.require(first["predictions_bytes"] == second["predictions_bytes"],
                "two identical calls on `network_noise` under `--models network --seed 0` wrote "
                "different predictions.csv files: the network ignores the seed")


@gate.check("network.rare_class", catches=["F57"], slow=True,
            doc="full profile, the network alone, on a rare class with a real signal: the six "
                "network configurations alone, and skill in a measured band")
def network_rare_class(ctx):
    result = outputs(ctx, "network_rare_alone")
    given = at(result, "input.models")
    configs = _configs(result)
    ctx.require(given == ["network"] and configs == [f"network-{i}" for i in range(6)],
                f"on `network_rare` under `--profile full --models network` input.models is "
                f"{given!r} and the models table lists {configs}; the network alone runs, "
                "network-0 to network-5 (CP13 2.1). " + MODELS_HINT)
    holdout_check(ctx, result, "network_rare")
    skill = at(result, "headline.skill", "number")
    ctx.record("network_rare skill", skill)
    ctx.require(close(at(result, "headline.score", "number"), recomputed_auc(result, "yes")),
                "headline.score on `network_rare` is not the ROC AUC of predictions.csv")
    band(ctx, skill, "network_rare", "skill on network_rare, --models network",
         "`rare` is yes for about one row in seventeen, on a band of the rim of (x1, x2), "
         "with a probability that never reaches 0.25, so the share of inner rows classed "
         "rightly stands at the majority's share from the first pass. Far below the band "
         "(about -0.4 to -0.1): the network's fit stops on that share, not on the log loss of "
         "the inner rows, so no pass beats the first and the weights of the first pass are "
         "kept (CP13 section 4, D93: the stopping rule reads the loss, never accuracy)")


# The ten checks of the fifteenth pass (CP17, D108 to D112): the caller's parameters of a
# family (`--param`), the number of folds (`--folds`), and the `lasso` and `svm` families.
# Every run passes `--no-time-order --no-entities`. Seven read fast runs; the three of the
# new families read full-profile runs, the only profile that has them, and are slow. One
# asserts a measured band: `svm.learns_the_curve`.

SAID_BOTH = "This run passes `--no-time-order --no-entities` (spec.md 2.1; D63)."


def _table_of(result):
    """The models table as (config, params) pairs."""
    return [(m["config"], m["params"]) for m in records(result, "models", ["config", "params"])]


@gate.check("params.only_asked_run", catches=["F58"],
            doc="`--param` for linear and tree: the models table holds every combination of the "
                "values given, in the fixed order, and nothing else")
def params_only_asked_run(ctx):
    result = outputs(ctx, "params_grid")
    want = [(f"linear-{i}", {"C": c}) for i, c in enumerate((0.1, 0.2, 0.3))]
    want += [(f"tree-{i}", {"max_depth": depth, "min_samples_leaf": leaf})
             for i, (depth, leaf) in enumerate((d, k) for d in (1, 2) for k in (20, 40, 60))]
    table = _table_of(result)
    ctx.record("params_grid configurations", len(table))
    asked_for = ("`--param linear.C=0.1:0.3:0.1 --param tree.max_depth=1,2 --param "
                 "tree.min_samples_leaf=20:60:20`")
    ctx.require(table == want,
                f"the models table on `models_signal` under {asked_for} is {table}. A family the "
                "caller sets parameters of runs every combination of the values given and none of "
                f"its usual settings, the first parameter changing slowest: {want} (spec.md 2.8). "
                "A `params` that is recorded and not applied measures the usual settings under "
                "the caller's name. " + SAID_BOTH)
    said = at(result, "input.params")
    wanted = {"linear": {"C": [0.1, 0.2, 0.3]},
              "tree": {"max_depth": [1, 2], "min_samples_leaf": [20, 40, 60]}}
    ctx.record("params_grid input.params", said)
    ctx.require(said == wanted,
                f"input.params on `models_signal` under {asked_for} is {said!r}; it holds, for "
                f"each family the caller set, the values that ran: {wanted} (spec.md 5.2)")


@gate.check("params.range_ends_in", catches=["F60"],
            doc="0.1 to 0.3 by 0.1 is three values, written as 0.1, 0.2 and 0.3, and 20 to 60 by "
                "20 is three whole numbers")
def params_range_ends_in(ctx):
    result = outputs(ctx, "params_grid")
    said = at(result, "input.params", dict)
    c = (said.get("linear") or {}).get("C")
    leaves = (said.get("tree") or {}).get("min_samples_leaf")
    ctx.record("params_grid linear.C", c)
    ctx.record("params_grid tree.min_samples_leaf", leaves)
    ctx.require(c == [0.1, 0.2, 0.3],
                f"on `models_signal`, `--param linear.C=0.1:0.3:0.1` ran the values {c!r}. A range "
                "holds both its ends when a whole number of steps fits between them, and its "
                "values are exact decimals: 0.1, 0.2, 0.3, not 0.30000000000000004 and not "
                "without 0.3 (spec.md 2.8). " + SAID_BOTH)
    ctx.require(leaves == [20, 40, 60] and all(type(v) is int for v in leaves),
                f"on `models_signal`, `--param tree.min_samples_leaf=20:60:20` ran the values "
                f"{leaves!r}; it is the three whole numbers 20, 40 and 60: a float would be read "
                "as a share of the rows (spec.md 2.8)")


@gate.check("params.reach_the_model", catches=["F59"],
            doc="a tree of depth 1 gives two predictions, the shares of its two leaves, and neither "
                "is 0 or 1, the only two that a tree left to grow gives")
def params_reach_the_model(ctx):
    result = outputs(ctx, "params_stump")
    table = _table_of(result)
    ctx.require(table == [("tree-0", {"max_depth": 1})],
                f"the models table on `models_signal` under `--models tree --param "
                f"tree.max_depth=1` is {table}; it holds one configuration, tree-0 with "
                "max_depth 1 (spec.md 2.8). " + SAID_BOTH)
    said = sorted({guess for _, _, guess in result["predictions"]})
    ctx.record("params_stump y_pred", [round(guess, 6) for guess in said[:4]])
    ctx.require(len(said) == 2 and 0 < said[0] and said[1] < 1,
                f"y_pred on `models_signal` under `--models tree --param tree.max_depth=1` takes "
                f"{len(said)} distinct values, from {said[0]} to {said[-1]}. A tree of depth 1 "
                "splits once: it gives two values, the share of `yes` in each of its leaves, and no "
                "one split of this table leaves a leaf of one class. A tree left to grow ends in "
                "leaves of one class and gives 0 and 1. The setting is listed in the models table "
                "and the estimator was fitted with another: a table that says one thing and "
                "measures another (spec.md 2.8)")


@gate.check("folds.as_asked", catches=["F61"],
            doc="`--folds 3`: three folds, three scores for each configuration, and every "
                "training row validated once")
def folds_as_asked(ctx):
    result = outputs(ctx, "folds_three")
    said = at(result, "input.folds")
    folds = records(result, "validation.folds", ["training_rows", "validation_rows"])
    counts = {"input.folds": said, "validation.n_folds": at(result, "validation.n_folds"),
              "cv.n_folds": at(result, "cv.n_folds"), "validation.folds": len(folds)}
    ctx.record("folds_three counts", counts)
    ctx.require(all(v == 3 and not isinstance(v, bool) for v in counts.values()),
                f"on `models_signal` under `--folds 3` the numbers of folds reported are {counts}; "
                "each is the 3 the caller asked for (spec.md 2.1 and step 9). " + SAID_BOTH)
    scores = [m["fold_scores"] for m in records(result, "models", ["fold_scores"])]
    ctx.require(all(isinstance(s, list) and len(s) == 3 for s in scores),
                f"on `models_signal` under `--folds 3` the fold scores are {scores}: each "
                "configuration has one for each of the three folds")
    rows = row_counts(result)
    validated = sum(f["validation_rows"] for f in folds)
    ctx.record("folds_three rows validated", validated)
    ctx.require(validated == rows["training"],
                f"the three folds on `models_signal` validate on {validated} rows in all; there "
                f"are {rows['training']} training rows, and each is validated on once")


@gate.check("folds.move_nothing_else", catches=["F62"],
            doc="`--folds 3` against the same call with five: the same holdout, the same "
                "predictions and the same record of every column")
def folds_move_nothing_else(ctx):
    three, five = outputs(ctx, "folds_three"), outputs(ctx, "models_only_linear")
    rows_three = [p for p, _, _ in three["predictions"]]
    rows_five = [p for p, _, _ in five["predictions"]]
    shared = len(set(rows_three) & set(rows_five))
    ctx.record("folds_three holdout rows shared", shared)
    ctx.require(rows_three == rows_five,
                f"on `models_signal` the holdout under `--folds 3` and the holdout with nothing "
                f"said share {shared} of {len(rows_five)} rows. The number of folds says how the "
                "training rows are cut to compare models, and nothing else: the holdout is the "
                "same rows, so two runs with different folds are scored on the same thing "
                "(spec.md step 7). " + SAID_BOTH)
    ctx.require(three["predictions_bytes"] == five["predictions_bytes"],
                "on `models_signal` predictions.csv under `--models linear --folds 3` differs "
                "from the file of the same call with five folds. One configuration runs, linear-0, "
                "fitted on the same training rows and scored on the same holdout (spec.md step 10)")
    seen = [records(r, "columns", ["name", "role", "reason", "leak_rule"]) for r in (three, five)]
    found = _same_json(seen[0], seen[1], "columns")
    ctx.require(found is None,
                f"on `models_signal` the record of a column depends on the number of folds: {found}. "
                "The leak screen reads its own five folds whatever `folds` is, so that a column "
                "is not excluded with one number and kept with another (spec.md step 8)")


@gate.check("params.chosen_by_folds", catches=["F63"],
            doc="sixty settings of a tree on noise: the one chosen has the best mean over the "
                "folds, not on the holdout")
def params_chosen_by_folds(ctx):
    result = outputs(ctx, "params_many")
    table = records(result, "models", ["config", "status", "cv_mean", "chosen"])
    ctx.record("params_many configurations", len(table))
    ctx.require(len(table) == 60 and all(m["status"] == "fitted" for m in table),
                f"the models table on `params_noise` holds {len(table)} configurations, "
                f"{sum(m['status'] != 'fitted' for m in table)} of them failed; `--param "
                "tree.max_depth=1:6:1 --param tree.min_samples_leaf=1:46:5` is 6 x 10 = 60 "
                "settings, and each can be fitted (spec.md 2.8). " + SAID_BOTH)
    best = max(m["cv_mean"] for m in table)
    first = next(m["config"] for m in table if m["cv_mean"] == best)
    chosen = [m for m in table if m["chosen"]]
    skill = at(result, "headline.skill", "number")
    ctx.record("params_many chosen", [m["config"] for m in chosen])
    ctx.record("params_many skill", skill)
    ctx.require(len(chosen) == 1 and chosen[0]["config"] == first == at(result, "headline.model"),
                f"on `params_noise` the configuration chosen is {[m['config'] for m in chosen]}, "
                f"with a mean of {[m['cv_mean'] for m in chosen]} over the folds; the best mean is "
                f"{best} and the first configuration with it is {first} (headline skill "
                f"{skill:.4f}, where nothing can be predicted). Of many settings the folds choose, "
                "and the holdout never takes part: the best of sixty on the holdout is a headline "
                "made of luck (spec.md steps 9 and 10; D38)")
    holdout_check(ctx, result, "params_noise")
    ctx.require(close(at(result, "headline.score", "number"), recomputed_auc(result, "yes")),
                "headline.score on `params_noise` is not the ROC AUC of predictions.csv")


@gate.check("params.unused_stops", catches=["F67"],
            doc="`--models linear --param tree.max_depth=2` stops with input_error naming tree")
def params_unused_stops(ctx):
    what = ("`tree` is given a parameter and does not run: an InputError before anything is "
            "loaded, never a setting dropped in silence (spec.md 2.8). " + SAID_BOTH)
    stopped(ctx, "params_unused", "input_error", what)
    result = run(ctx, "params_unused")
    ctx.require(result["rc"] == 3,
                f"the tool exited {result['rc']} on `models_signal` under `--models linear --param "
                "tree.max_depth=2`; a named error of the function is exit code 3")
    message = result["stderr"].split("input_error", 1)[-1]
    ctx.require("tree" in message and "params" in message,
                f"the tool stopped on `models_signal` with `input_error` but the message does not "
                f"hold both `tree` and `params`: {what}. stderr was: "
                f"{_tail(result['stderr'], 400)}")


@gate.check("lasso.leaves_columns_out", catches=["F64"], slow=True,
            doc="the lasso alone on two columns that carry the target and three of noise: the "
                "headline does not move when a noise column is shuffled, and does for the others")
def lasso_leaves_columns_out(ctx):
    result = outputs(ctx, "lasso_signal")
    table = _table_of(result)
    ctx.require(table == [("lasso-0", {"alpha": 0.1})],
                f"the models table on `signal_reg` under `--models lasso --param lasso.alpha=0.1` "
                f"is {table}; it holds one configuration, lasso-0 with alpha 0.1. " + SAID_BOTH)
    falls = {c["name"]: c["skill_fall"] for c in records(result, "columns", ["name", "skill_fall"])}
    noise = {n: falls.get(n) for n in ("n1", "n2", "n3")}
    real = {n: falls.get(n) for n in ("f1", "f2")}
    ctx.record("lasso_signal falls", falls)
    # Measured over the 30 seeds: at most 1.2e-16, the rounding of a mean of five equal
    # scores; F64: the largest of the three is never below 1e-5.
    ctx.require(all(isinstance(v, (int, float)) and abs(v) < 1e-12 for v in noise.values()),
                f"on `signal_reg` under `--models lasso` the headline's skill falls by {noise} when "
                "the noise columns are shuffled. At alpha 0.1 on a target of deviation 1 a lasso "
                "gives a column that carries nothing a weight of exactly 0, so shuffling it "
                "changes no prediction and the fall is 0. A small fall on every column is a "
                "penalty on the squared weights: ridge, under the lasso's name (spec.md 4.1)")
    ctx.require(all(isinstance(v, (int, float)) and v > 0.1 for v in real.values()),
                f"on `signal_reg` under `--models lasso` the headline's skill falls by {real} when "
                "the two columns that make the target are shuffled; each carries a large part of "
                "it, so each fall is far above 0")
    holdout_check(ctx, result, "signal_reg")


@gate.check("svm.learns_the_curve", catches=["F65"], slow=True,
            doc="full profile, the svm alone, on a curve no straight line follows with a target "
                "near 1,000: skill in a measured band, and predictions on the target's scale")
def svm_learns_the_curve(ctx):
    result = outputs(ctx, "svm_curve_alone")
    table = _table_of(result)
    want = [(f"svm-{i}", {"C": c, "gamma": g}) for i, (c, g) in enumerate(SVM_SETTINGS)]
    ctx.require(at(result, "input.models") == ["svm"] and table == want,
                f"the models table on `svm_curve` under `--profile full --models svm` is {table}; "
                f"the svm's six usual settings run, in this order: {want} (spec.md 4.1). "
                + SAID_BOTH)
    holdout_check(ctx, result, "svm_curve")
    guesses = [guess for _, _, guess in result["predictions"]]
    truth = [float(t) for _, t, _ in result["predictions"]]
    mean_pred = mean(guesses)
    ctx.record("svm_curve mean y_pred", mean_pred)
    low, high = SVM_CURVE_MEAN_PRED
    ctx.require(low <= mean_pred <= high,
                f"the mean of y_pred on `svm_curve` is {mean_pred:.6g}, outside the measured band "
                f"[{low}, {high}] (the holdout's mean target is {mean(truth):.6g}). The svm is "
                "fitted on the target less its mean and over its deviation, each of the fit's own "
                "rows, and its predictions must be turned back before they are scored or written "
                "(spec.md 4.1). Near 0: they never were")
    score = at(result, "headline.score", "number")
    ctx.require(close(score, mse(truth, guesses)),
                f"headline.score on `svm_curve` is {score:.6g}; the squared error the gate "
                f"recomputes from predictions.csv is {mse(truth, guesses):.6g}")
    band(ctx, at(result, "headline.skill", "number"), "svm_curve",
         "skill on svm_curve, --models svm",
         "the target is cos(2 x1) and |x2| with a little noise, which a straight line cannot "
         "follow and a support vector machine with a Gaussian kernel can. About zero: a linear "
         "model is fitted under the svm's name. Far below: its predictions are on another scale "
         "than the target")


@gate.check("svm.rows_drawn_named", catches=["F66"], slow=True,
            doc="`svm.max_rows=300`: one svm_rows_drawn warning says how many rows a fit was "
                "handed and how many it used, and none where every row was used")
def svm_rows_drawn_named(ctx):
    drawn, whole = outputs(ctx, "svm_drawn"), outputs(ctx, "svm_curve_alone")
    table = _table_of(drawn)
    ctx.require(table == [("svm-0", {"C": 1.0, "max_rows": 300})],
                f"the models table on `svm_curve` under `--param svm.C=1 --param svm.max_rows=300` "
                f"is {table}; it holds one configuration, svm-0. " + SAID_BOTH)
    told = warnings_of(drawn, "svm_rows_drawn")
    ctx.record("svm_drawn svm_rows_drawn", [w["message"] for w in told])
    handed = row_counts(drawn)["training"]
    ctx.require(len(told) == 1 and told[0]["column"] is None,
                f"{len(told)} `svm_rows_drawn` warning(s) on `svm_curve` under `--param "
                f"svm.max_rows=300` ({[w['message'] for w in told]}). Every fit of the svm used "
                f"300 rows drawn at random from as many as {handed}, so exactly one warning, "
                "column null, says so. With none, a model that read a third of the table stands "
                "beside models that read all of it, in silence (spec.md 4.1)")
    numbers = {int(n) for n in WHOLE_NUMBERS.findall(told[0]["message"])}
    ctx.require({300, handed} <= numbers and "max_rows" in told[0]["message"],
                f"the `svm_rows_drawn` message on `svm_curve` is {told[0]['message']!r}: it must "
                f"hold the {handed} rows the largest fit was handed, the 300 it used, and the word "
                "`max_rows`")
    others = warnings_of(whole, "svm_rows_drawn")
    ctx.require(not others,
                f"on `svm_curve` under `--models svm`, where the largest fit has {handed} rows and "
                f"the svm takes up to 5,000, the `svm_rows_drawn` warnings are "
                f"{[w['message'] for w in others]}: a warning raised whatever happened says "
                "nothing")


# ---------------------------------------------------------------- fixtures --

def _fixture(tmp, broken):
    """A copy of the reference implementation, carrying one named failure or none."""
    if not (REFERENCE / "core.py").is_file():
        raise HarnessError(f"the reference implementation is missing from {REFERENCE}")
    target = Path(tmp) / "predictable_professor"
    shutil.copytree(REFERENCE, target, ignore=shutil.ignore_patterns("__pycache__"))
    (target / "_variant.py").write_text(f"BROKEN = {broken!r}\n", encoding="utf-8")
    return target


@gate.good_fixture
def good(tmp):
    return _fixture(tmp, None)


@gate.failure_mode("F1", "the chosen model is refitted on all rows before the holdout is scored")
def broken_refit_on_all_rows(tmp):
    return _fixture(tmp, "F1")


@gate.failure_mode("F2", "the leak screen is removed, so a copy of the target is a feature")
def broken_no_leak_screen(tmp):
    return _fixture(tmp, "F2")


@gate.failure_mode("F3", "the headline is the best cross-validation score, not the holdout score")
def broken_headline_is_cv(tmp):
    return _fixture(tmp, "F3")


@gate.failure_mode("F4", "the headline metric is accuracy")
def broken_accuracy(tmp):
    return _fixture(tmp, "F4")


@gate.failure_mode("F5", "the task is decided from the column's type alone")
def broken_task_from_type(tmp):
    return _fixture(tmp, "F5")


@gate.failure_mode("F6", "rows with any missing value are dropped before counting")
def broken_rows_dropped(tmp):
    return _fixture(tmp, "F6")


@gate.failure_mode("F7", "the split is shuffled even when a time column is declared")
def broken_shuffled_split(tmp):
    return _fixture(tmp, "F7")


@gate.failure_mode("F8", "the regression baseline is always the training mean")
def broken_mean_baseline(tmp):
    return _fixture(tmp, "F8")


# The other forms of F6 and F7 (D46). The F6 fixture loses rows and the F7 fixture
# shuffles the split; neither fails the four checks below, which had therefore never
# been seen to fail (second review, finding 4). Each form has a fixture of its own,
# under an id that shows its family, and each check names the form it was seen to
# catch. Registered after F1 to F8, so the order of those in the matrix stays.

@gate.failure_mode("F6b", "a column is lost from the accounting (constant columns are dropped "
                          "with no record)")
def broken_column_lost(tmp):
    return _fixture(tmp, "F6b")


@gate.failure_mode("F6c", "a model family is lost from the models table (only the chosen "
                          "configuration's family is listed)")
def broken_family_lost(tmp):
    return _fixture(tmp, "F6c")


@gate.failure_mode("F6d", "data rows longer than the header are read silently, with no error")
def broken_long_rows_read(tmp):
    return _fixture(tmp, "F6d")


@gate.failure_mode("F7b", "a day-first time column is parsed leniently, so the run goes ahead "
                          "on the wrong order")
def broken_lenient_dates(tmp):
    return _fixture(tmp, "F7b")


# The two routes to a wrong headline that the third review found (D49, D50), each
# with a dataset on which the right conclusion is known and a fixture that takes
# the wrong road. Registered last, so the order of the modes above stays.

@gate.failure_mode("F7c", "whole-number time keys are read as floats, so distinct instants "
                          "above 2**53 become one timestamp")
def broken_float_time_keys(tmp):
    return _fixture(tmp, "F7c")


@gate.failure_mode("F9", "holdout rows with copies among the training rows are scored with no "
                         "error")
def broken_copies_ignored(tmp):
    return _fixture(tmp, "F9")


# The three inflated headlines of the real-data run that the fifth pass removes
# (D57, D58), each with a dataset on which the right conclusion is known and a
# fixture that takes the wrong road. Registered last, so the order above stays.

@gate.failure_mode("F10", "an entity has rows on both sides of the split although the entity "
                          "column was declared")
def broken_entities_split(tmp):
    return _fixture(tmp, "F10")


@gate.failure_mode("F8b", "a panel is scored against the training mean although the entity "
                          "column was declared")
def broken_panel_mean_baseline(tmp):
    return _fixture(tmp, "F8b")


@gate.failure_mode("F7d", "a table with an undeclared date column is profiled under a random "
                          "split without the caller's say")
def broken_undeclared_date_runs(tmp):
    return _fixture(tmp, "F7d")


# The four of the sixth pass (D62 to D66): three headlines the fifth review found
# wrong while the build matched the contract, and the one statement no table can
# make for the caller. Registered last, so the order above stays.

@gate.failure_mode("F11", "a statement the caller did not make is assumed: nothing said about "
                          "time order, or about entities, and the run goes ahead")
def broken_statements_assumed(tmp):
    return _fixture(tmp, "F11")


@gate.failure_mode("F12", "duplicates='group' forms its sets with the target, so rows that agree "
                          "in every feature are on both sides of the split")
def broken_group_reads_target(tmp):
    return _fixture(tmp, "F12")


@gate.failure_mode("F13", "the grouped holdout takes far more than a quarter because a large "
                          "entity was drawn early")
def broken_holdout_overshoots(tmp):
    return _fixture(tmp, "F13")


@gate.failure_mode("F14", "dates written as whole numbers (YYYYMMDD) are a numeric feature")
def broken_date_numbers_as_feature(tmp):
    return _fixture(tmp, "F14")


# The other forms of F12 and F14 that the sixth review found by changing one column
# and one cell, and the fast profile's cap (D69, D70). Registered last.

@gate.failure_mode("F12b", "duplicates='group' and a column the leak screen removes: feature "
                           "combinations are on both sides and the run goes ahead")
def broken_group_after_leak(tmp):
    return _fixture(tmp, "F12b")


@gate.failure_mode("F14b", "one value that is no date, and a column of dates written YYYYMMDD "
                           "is a numeric feature")
def broken_date_sentinel(tmp):
    return _fixture(tmp, "F14b")


@gate.failure_mode("F15", "the fast profile leaves out an entity larger than its cap, or one "
                          "of a quarter or more of the rows, and reports on the rest")
def broken_large_entity_left_out(tmp):
    return _fixture(tmp, "F15")


# One broken copy for each of the seven checks that gave a reason in place of a
# failure mode and had never been seen to fail (D64, D71). Each is the fault its
# own check's message tells a builder to look for.

@gate.failure_mode("F16", "the positive class is inverted: skill that is there is reported "
                          "as far below zero")
def broken_inverted_class(tmp):
    return _fixture(tmp, "F16")


@gate.failure_mode("F17", "squared error is read as higher-is-better: the worst configuration "
                          "is chosen")
def broken_worst_chosen(tmp):
    return _fixture(tmp, "F17")


@gate.failure_mode("F18", "a date column under --no-time-order gets no warning")
def broken_no_date_warning(tmp):
    return _fixture(tmp, "F18")


@gate.failure_mode("F19", "the result object is not the file: ProfileResult.headline holds "
                          "rounded numbers")
def broken_result_differs(tmp):
    return _fixture(tmp, "F19")


@gate.failure_mode("F20", "a part of the output is missing: the limitations statement is empty")
def broken_output_incomplete(tmp):
    return _fixture(tmp, "F20")


@gate.failure_mode("F21", "a clock value outside meta.timing: two identical runs differ")
def broken_clock_value(tmp):
    return _fixture(tmp, "F21")


@gate.failure_mode("F22", "the resamples depend on the number of cores")
def broken_depends_on_cores(tmp):
    return _fixture(tmp, "F22")


# The six of the eighth pass (D73, D74, D76): what the perturbation battery and the
# generated-table test found on their first run. Each is the reference with one rule of
# that pass taken out, and each fails the check that names it.

@gate.failure_mode("F23", "under time order with no entity column the previous value is a "
                          "baseline only while every timestamp is unique: one repeated row "
                          "leaves the training mean alone")
def broken_previous_value_lost(tmp):
    return _fixture(tmp, "F23")


@gate.failure_mode("F24", "the leak screen reads a column with its tree alone: under time "
                          "order a rescaled copy of the target stays a feature")
def broken_screen_tree_alone(tmp):
    return _fixture(tmp, "F24")


@gate.failure_mode("F25", "no row is set aside from the leak screen: one extreme target cell "
                          "switches it off, and a copy of the target stays a feature")
def broken_screen_every_row(tmp):
    return _fixture(tmp, "F25")


@gate.failure_mode("F26", "the largest row's share is taken of the absolute errors, not of "
                          "the squared errors")
def broken_share_of_absolute_errors(tmp):
    return _fixture(tmp, "F26")


@gate.failure_mode("F27", "the id-like rule for whole numbers is D19's clause alone: an "
                          "identifier is a feature once the rows are shuffled")
def broken_identifier_needs_order(tmp):
    return _fixture(tmp, "F27")


@gate.failure_mode("F28", "under the grouped scheme the choice between configurations is made "
                          "however few rows the folds beside one large entity train on")
def broken_choice_on_few_rows(tmp):
    return _fixture(tmp, "F28")


# The seven of the ninth pass (D77, D78, D80, D81): the statement of what the headline
# rests on and the screen's new readings, each with a rule taken out.

@gate.failure_mode("F29", "the statement of what the headline rests on is not of a shuffle "
                          "of the holdout: every column's holdout values are left in place")
def broken_statement_unshuffled(tmp):
    return _fixture(tmp, "F29")


@gate.failure_mode("F30", "a headline skill of 0.98 or more carries no near_perfect_headline "
                          "warning")
def broken_no_near_perfect_warning(tmp):
    return _fixture(tmp, "F30")


@gate.failure_mode("F31", "columns that are copies of one another are shuffled one at a time")
def broken_copies_shuffled_apart(tmp):
    return _fixture(tmp, "F31")


@gate.failure_mode("F32", "the leak screen does not read a column by its levels: a coded copy "
                          "of the target is a feature")
def broken_no_reading_by_levels(tmp):
    return _fixture(tmp, "F32")


@gate.failure_mode("F33", "the order reading puts rows of equal column value in the target's "
                          "order: noise with repeated values is warned about")
def broken_ties_in_target_order(tmp):
    return _fixture(tmp, "F33")


@gate.failure_mode("F34", "where more training rows are marked than may be set aside, rule 2 "
                          "scores every row: a copy with five cells moved is kept")
def broken_every_row_scored_when_marked(tmp):
    return _fixture(tmp, "F34")


@gate.failure_mode("F35", "under time order a holdout of half of the rows or more is not named")
def broken_large_holdout_unnamed(tmp):
    return _fixture(tmp, "F35")



# The seven of the tenth pass (D85, D88): a target of three classes or more, each with a
# rule of multiclass classification taken out or bent.

@gate.failure_mode("F36", "the multiclass headline weights each class by its share of the "
                          "holdout rows, not equally")
def broken_weighted_by_share(tmp):
    return _fixture(tmp, "F36")


@gate.failure_mode("F37", "the probability columns of a multiclass run are out of class order "
                          "(reversed) wherever they are read: the score and the written columns")
def broken_columns_reversed(tmp):
    return _fixture(tmp, "F37")


@gate.failure_mode("F38", "a class under the floor of 10 rows is dropped with its rows, in "
                          "silence, and the run goes ahead on the rest")
def broken_rare_class_dropped(tmp):
    return _fixture(tmp, "F38")


@gate.failure_mode("F39", "the leak screen reads a multiclass column by the average over the "
                          "classes alone: a column that gives one class away is not named")
def broken_no_class_reading(tmp):
    return _fixture(tmp, "F39")


@gate.failure_mode("F40", "the missing-by-class rule compares the first two classes only")
def broken_missing_two_classes(tmp):
    return _fixture(tmp, "F40")


@gate.failure_mode("F41", "a class with no row in the holdout is left out of the average in "
                          "silence, where the run must stop")
def broken_missing_class_averaged(tmp):
    return _fixture(tmp, "F41")


@gate.failure_mode("F42", "a multiclass run writes row,y_true,y_pred with the probability of "
                          "the second class only: the headline cannot be recomputed")
def broken_one_probability_written(tmp):
    return _fixture(tmp, "F42")


# The six of the eleventh pass (CP12, D90): a caller's override of column roles, each
# with a rule of the override taken out or bent.

@gate.failure_mode("F43", "the column a caller excluded is recorded as excluded and still "
                          "reaches the models")
def broken_excluded_still_used(tmp):
    return _fixture(tmp, "F43")


@gate.failure_mode("F44", "a column kept by the override gets a null leak_rule and no warning: "
                          "the screen's verdict is lost")
def broken_kept_leak_unnamed(tmp):
    return _fixture(tmp, "F44")


@gate.failure_mode("F45", "one feature override switches the leak screen off for every column")
def broken_screen_switched_off(tmp):
    return _fixture(tmp, "F45")


@gate.failure_mode("F46", "a feature override is recorded and not applied at step 5: rules 2a "
                          "and 8b are still asked and the column stays excluded with no error")
def broken_override_not_applied(tmp):
    return _fixture(tmp, "F46")


@gate.failure_mode("F47", "a feature override is honoured whatever the other rules say: a date "
                          "column in text becomes a categorical feature")
def broken_override_always_honoured(tmp):
    return _fixture(tmp, "F47")


@gate.failure_mode("F48", "a key of roles that is no column is dropped in silence")
def broken_unknown_role_dropped(tmp):
    return _fixture(tmp, "F48")


# The one of the review of the eleventh pass (CP12 section 11, D91).

@gate.failure_mode("F49", "a forced-in identifier hides the copies and nothing says so: no "
                          "copies_rule_bypassed warning is ever raised")
def broken_copies_in_overruled_column(tmp):
    return _fixture(tmp, "F49")


# The seven of the twelfth pass (CP13, D67, D75, D92): the caller's families, the iteration
# cap and the network, each with a rule of the pass taken out or bent.

@gate.failure_mode("F50", "models is written to input.models and not applied: the profile's "
                          "default families all run")
def broken_models_not_applied(tmp):
    return _fixture(tmp, "F50")


@gate.failure_mode("F51", "a default family is left out and nothing says so: no "
                          "default_family_left_out warning")
def broken_left_out_unnamed(tmp):
    return _fixture(tmp, "F51")


@gate.failure_mode("F52", "a fit stops at the cap and nothing says so: no not_converged warning "
                          "is ever raised")
def broken_cap_unnamed(tmp):
    return _fixture(tmp, "F52")


@gate.failure_mode("F53", "under the fast profile a family it does not have is dropped in "
                          "silence and the run goes ahead without it")
def broken_fast_family_dropped(tmp):
    return _fixture(tmp, "F53")


@gate.failure_mode("F54", "the network family is listed and never really fitted: its "
                          "configurations are built as the linear model's")
def broken_network_is_linear(tmp):
    return _fixture(tmp, "F54")


@gate.failure_mode("F55", "in a regression the network's predictions are never turned back from "
                          "the standardised target")
def broken_network_scale(tmp):
    return _fixture(tmp, "F55")


@gate.failure_mode("F56", "the network ignores the seed: two identical calls differ")
def broken_network_unseeded(tmp):
    return _fixture(tmp, "F56")


# The one of the review of the twelfth pass (CP13 section 10, D93).

@gate.failure_mode("F57", "the network's stopping rule reads accuracy on the inner rows, not "
                          "the loss: on a rare class no pass beats the first")
def broken_stops_on_accuracy(tmp):
    return _fixture(tmp, "F57")


# The ten of the fifteenth pass (CP17, D108 to D112): the caller's parameters and folds, the
# lasso and the svm, each with a rule of the pass taken out or bent.

@gate.failure_mode("F58", "params is written to input.params and not applied: the family's "
                          "usual settings run")
def broken_params_not_applied(tmp):
    return _fixture(tmp, "F58")


@gate.failure_mode("F59", "the settings are listed in the models table and never reach the "
                          "estimator, which is fitted with the defaults")
def broken_params_not_fitted(tmp):
    return _fixture(tmp, "F59")


@gate.failure_mode("F60", "the end of a range is left out: 0.1 to 0.3 by 0.1 is two values, "
                          "not three")
def broken_range_end_lost(tmp):
    return _fixture(tmp, "F60")


@gate.failure_mode("F61", "folds is written to input.folds and five folds run all the same")
def broken_folds_not_applied(tmp):
    return _fixture(tmp, "F61")


@gate.failure_mode("F62", "the number of folds moves the holdout and what the leak screen reads")
def broken_folds_move_holdout(tmp):
    return _fixture(tmp, "F62")


@gate.failure_mode("F63", "of the settings asked for, the one that does best on the holdout is "
                          "taken")
def broken_chosen_on_holdout(tmp):
    return _fixture(tmp, "F63")


@gate.failure_mode("F64", "the lasso family is listed and a ridge penalty is fitted: no column "
                          "is left out")
def broken_lasso_is_ridge(tmp):
    return _fixture(tmp, "F64")


@gate.failure_mode("F65", "in a regression the svm's predictions are never turned back from the "
                          "standardised target")
def broken_svm_scale(tmp):
    return _fixture(tmp, "F65")


@gate.failure_mode("F66", "a fit of the svm used a draw of its rows and nothing says so: no "
                          "svm_rows_drawn warning")
def broken_draw_unnamed(tmp):
    return _fixture(tmp, "F66")


@gate.failure_mode("F67", "params sets a family that does not run, and it is dropped in silence")
def broken_unused_params_dropped(tmp):
    return _fixture(tmp, "F67")


if __name__ == "__main__":
    gate.main()
