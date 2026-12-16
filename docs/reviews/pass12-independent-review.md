# Independent review of pass 12 (CP13, D92): the caller's list of model families, `max_iter` and the network

Session of 2026-12-16. A reviewer that had built none of the pass read the
contract, the application, the reference, the gate and the tests, and ran
its own tables on both implementations. Read-only. This file records its
findings as reported and what became of each; the fixes are D93 and section
10 of `docs/change-prompts/CP13-models-and-network.md`.

The pass as reviewed passed everything it was judged by: the per-edit gate
(76 checks) on both sides and the three slow network checks, the pass's 280
tests, each of the 17 broken copies failing the tests named for it, 304
battery pairs and 490 generated tables. `verify/battery.py`,
`verify/generated_tables.py` and spec 8.2 were not reviewed: they were
being written at the time.

## Verdict: FIX FIRST

No code defect was found: the build conformed to the contract everywhere
probed, and the invariant held. The verdict rested on a consequence of the
contract that D92 had ruled on from a balanced class only.

## Findings

### 1. Medium to High. Methodology: on a rare class the network mostly kept the weights of its first pass

Table: 2,000 rows, four N(0, 1) columns, `z` = 1.5 × `x1` − `x2` plus
logistic noise, `y` = "yes" for the top 5% of `z` (100 rows),
`numpy.random.default_rng(seed)`. Application, full profile, seed 0,
`time_col=False`, `group_col=False`, 18 seeds:

| Call | Skill |
|---|---|
| `models=["network"]` | below 0.3 on 7 of 18: 0.07, 0.06, −0.26, 0.00, −0.05, −0.10, 0.09 (seeds 2, 4, 6, 7, 10, 15, 16); median 0.70 |
| `models=["linear"]` | 0.68 to 0.81 on all 18 |
| the same table with a balanced class (the top 50%), network | 0.62 to 0.73 |
| the same, linear | 0.63 to 0.74 |

On those 7 runs the network's skill interval lay wholly below the linear
model's skill. The only warnings were `default_family_left_out` and
`small_holdout`; `not_converged` was not raised, because each fit stopped
"normally" at pass 32. On the reference, 8 seeds, another split: network
0.38 to 0.78, linear 0.67 to 0.80; lower than linear on every seed.

Cause, measured on seeds 2 and 4: 19 and 26 of the 30 selection fits ended
at pass 32 with the weights of pass 1 kept. scikit-learn's `MLPClassifier`
scores the inner tenth by accuracy; inner accuracy stood at 0.95, the
majority's share, from the first pass and never rose. Network fold scores
ran from 0.39 to 0.94, the linear model's from 0.80 to 0.94.

It is the failure D92 point 6 ruled on, measured there on a ring with 45%
of one class. No document said which score early stopping reads, and the
project's own standard is "for a rare class, never accuracy". Stopping on
the training loss was no simple swap: 0.47 to 0.66 in 482 to 1,000 passes,
about ten times the time. With `linear` named beside the network the folds
chose linear, and no number was inflated.

**What became of it.** Put to the owner, with a measurement the lead made
the same day of a loop that stops on the log loss of a stratified inner
tenth (lowest skill 0.56 over 30 fits on this table, where the accuracy
rule fell below 0.2 on 7; lowest 0.74 over 24 fits on the ring, where the
accuracy rule fell below 0.6 on 3). **The owner chose that rule, built in
this pass (D93).** A dataset of a rare class, a gate check and a broken
copy that reads accuracy (F57) hold it, with four small faults (M109 to
M112).

### 2. Medium. Methodology: the best of several `models` lists on one seed is chosen on the holdout

41 tables of pure noise, 300 rows, six noise columns, a binary target. The
split does not depend on `models`, so every list is scored on the same
holdout.

| Run | Mean skill | p < 0.05 |
|---|---|---|
| the default set | 0.000 | 2 of 41 |
| all five families in one run | −0.006 | 1 of 41 |
| the best of six runs (the default, and each family alone) | +0.130 (−0.05 to +0.37) | at least one run on 6 of 41 |

On 5 of the 41 tables one of the six runs had a skill interval wholly above
zero. No document said so, and the README's "A high score is still a
measurement" read as licence to compare runs.

**What became of it.** A stated limit in spec 11, `CLAUDE.md` and the
README: families are compared inside one run, by naming them together,
where the folds choose; the highest headline among runs with different
lists has been chosen on the holdout. The README sentence is reworded. No
code.

### 3. Low. Documents: "It decides only when a fit stops" was untrue

scikit-learn's early stopping also returns the weights of the pass that
scored best on the inner tenth, stratifies it by class, and scores it by
accuracy or R². **What became of it:** the sentence is gone from the
contract, the spec, the README and `CLAUDE.md`; each now says what the
inner tenth does under D93.

### 4. Low. Where `selection_not_made` applies, the network cannot run

On the gate's `dominant_entity` with `group_col="customer"`,
`models=["network"]` ends in `all_models_failed` on both sides: the fold
that trains on 10 rows cannot hold out an inner tenth. With `linear` named
beside it the run finishes with six `model_failed` warnings. It conforms.
**What became of it:** stated in spec 11.

### 5. Low. Judge: gaps the reviewer filled by hand

No test or gate run put the network under the grouped scheme,
`duplicates="group"` or time order with entities (run by the reviewer: all
sound). No test separated a `not_converged` collected from the final fit
from one collected in the folds. No dataset had a rare class with the
network. **What became of it:** tests added for each; the rare class is
finding 1.

### 6. Low. Command line: `--models linear --models tree` ran `tree` alone

The last option won in silence on both sides, where `--role` accumulates.
**What became of it:** `--models` given twice is refused at parsing, exit 2
(contract 2.3, spec 2.2).

### 7. Low. Documents: stale sentences

`CLAUDE.md` said the per-edit gate leaves out "the two slow checks" (there
were five); the spec's index cited step 9 for `max_iter` and
`not_converged`, which step 9 did not hold; the plan's T91 spoke of fits in
worker processes, which neither build has. **What became of it:** each
corrected.

## Checked and found sound

- **The invariant:** eight tables of the reviewer's own against the package
  as it stood before the pass (full random, time order, grouped,
  `duplicates` keep and group, three classes, time order with entities and
  a gap, fast regression): every document and `predictions.csv` identical
  but for `input.models` and `input.max_iter`.
- **Narrowing changes only the models:** rows, validation, task, baselines,
  column roles, other warnings and holdout rows identical between default
  and narrowed runs on five tables.
- **The rows of a fit,** recorded through the seam on both sides: file
  order, the fold's training rows or the training rows only.
- **Application against reference under time order,** where the split is
  the same: network fold scores identical to the last digit on a walk and
  a panel walk; all 25 configurations of five families agree to 6e-14, with
  the same headline; `not_converged` names the same configurations at caps
  3, 6, 10, 15 and 25. Under the random scheme the split is open and the
  numbers differ; families, configurations and warning codes are the same.
- **`not_converged`:** one warning, in table order, at `n_jobs` 1 and 2,
  with two and three classes; never for ridge, tree or boosting; no
  `ConvergenceWarning` reaches Python, also under
  `simplefilter("error")`; another warning raised inside a built-in fit
  reaches the caller as often as before the pass.
- **Determinism:** network runs identical at `n_jobs` 1 and 2 for two
  classes, three classes and a regression.
- **Target standardisation:** scales of 1e100 to 1e152 give the same skill
  on both sides; 3e153 and above stop with `non_finite_score` at the
  baselines; a constant stretch and a target of 1e15 plus noise are fine.
- **Arguments and command line:** 37 argument cases and 19 command-line
  cases gave the same error code and exit code on both sides.
- **The gate:** the per-edit gate passed, 76 checks; the three bands were
  the reference's mean ± 4.5 standard deviations, with real gaps to F54 and
  F55; F50 to F56 and M99 to M108 read as their rows describe.

## Not checked

The suite, the three slow network checks, the gate's self-test, the
mutation check, the battery and the generated tables were not run by the
reviewer. Nothing was run on Windows. Not tried: the network on tables
above 2,000 rows; a logistic line search that fails below the cap; three or
more classes with one dominant class.

# Second independent review, after D93: the network's own loop

The same session, later. A second reviewer that had built none of the pass
read the rebuilt loop in both builds against contract section 4, wrote the
loop a third time from the contract and replayed every network fit of 33
runs on the rows each build handed its network, and ran its own tables.
Read-only. The tests were still being finished and were not reviewed.

## Verdict: SHIP

The loop is the contract's on both builds to the last bit, no holdout or
validation row reaches a fit, and nothing it does inflates a number. What
remained was limits to state.

## Findings

### 1. Medium. On a class of about 100 rows or fewer the network alone can still report far too little

The first review's table at several shares, application, the network alone
beside the linear model alone:

| Table | Seeds | Network | Linear | Network minus linear |
|---|---|---|---|---|
| 5% rare, 2,000 rows | 18 | 0.408 to 0.808, median 0.714 | 0.682 to 0.806 | mean −0.047; worse by over 0.10 on 2, over 0.20 on 1 |
| 2% rare | 16 | 0.379 to 0.929, median 0.681 | 0.566 to 0.919 | mean −0.117; worse by over 0.10 on 7, over 0.20 on 3 |
| 10% rare | 8 | 0.622 to 0.785 | 0.632 to 0.799 | mean −0.025, worst −0.064 |
| three classes, 88/7/5 | 6 | 0.453 to 0.622 | 0.473 to 0.641 | mean −0.019, worst −0.037 |
| 10, 12, 15 rows of the class | 9 | 0.311 to 0.987 | 0.313 to 0.993 | worse by over 0.25 on 3 |

The collapse of the first review is gone at 5%: no run below 0.3, where
there were 7 of 18. At 2% the network's whole skill interval lay below the
linear model's skill on 3 of 16. In each clear case one fit did it, the
final refit, which kept pass 3 of 33 on an inner tenth of 150 rows with 3
or 7 of the rare class, its best inner loss no lower than the loss of the
class shares alone; the fold fits of the same run kept passes 11 to 274. It
is the count of rare rows that matters, not the share: in direct fits on
20,000 rows, 60 rare rows gave 0.63 to 0.78 beside the logistic regression's
0.77 to 0.83, and 20 gave 0.29 to 0.68 beside 0.72 to 0.84. The direction is
always too low. With `linear` named beside it the folds chose linear where
tried (0.855 where the network alone gave 0.433); where a network
configuration wins the folds the headline still rests on that one refit.

**What became of it.** Stated by count in spec 11, `CLAUDE.md`, the README
and the PyPI page, with these figures. The reviewer's proposal, a warning
that names a final fit whose inner loss never fell below that of the class
shares, is recorded in `docs/BACKLOG.md` as proposed and not decided: it is
the owner's.

### 2. Low to Medium. Under `duplicates="group"` the inner split puts a row's copy on its other side

On noise written twice the network alone gave −0.073, −0.087 and +0.143, in
105 to 217 seconds, with `not_converged` on 2 of 3. On 400 rows of signal
written twice: 0.461 beside linear's 0.596, where the rows written once
gave 0.598 and 0.598; and 0.676 beside 0.744, where once gave 0.689 and
0.750. No number is inflated; the cost is time, a lower score on one table,
and a `not_converged` whose hint does not help. Under `duplicates="keep"`
the network adds nothing beyond what `holdout_copies_kept` says (the forest
scored 0.88 to 0.93 on the same tables).

**What became of it.** Added to the stated limit of the inner tenth in spec
11, `CLAUDE.md` and the README. Drawing the tenth by those sets is a change
of rule: `docs/BACKLOG.md`.

### 3. Low. Judge: the reviewer agreed with keeping `network.rare_class`

The builder's figures reproduced (the reference 0.3078 on the gate's own
table, −0.3691 with F57). The application with its rule bent to accuracy in
the reviewer's process gave −0.261 on that table and −0.47 to −0.14 on
eight more: all below the band. No band can remove the 2 seeds of 30, so
only a test that counts passes is an exact proof. Caveats: the gate's own
table is the reference's lowest of its 30 (0.308, a margin of 0.19 to the
band), so a change of dataset seed or of a library needs the measurement
again; the dataset's docstring read as if its construction had cured the
escapes. F57 and M109 to M112 are each exactly the fault its row describes.
**What became of it:** the docstring corrected; the caveat written into
spec 10.14.

### 4. Low. Documents: three sentences untrue or incomplete

"The inner tenth must be able to hold every class": a class of two to four
rows in a fit usually has no row in the tenth and the fit goes ahead; only
a class of one row raises. "About seven of 135": the final fit's tenth was
150 rows with 7 of the rare class. The README's "the pass with the lowest
loss": it is the last pass that beat the best by more than 0.0001. **What
became of it:** each corrected.

### 5. Low. One extreme target value

With one cell of 1e6 the deviation of every fit that holds the row is
33,000 and the network learns nothing of the other rows (−78 to +0.04 over
four seeds). `extreme_value` and `largest_row_dominates` name it on every
run. **What became of it:** one line in spec 11.

## Checked and found sound

- The reviewer's own loop, written from the contract, against every network
  fit of 18 application and 15 reference runs (31 fits each): the kept
  weights identical to the last bit in every fit, the regression's mean and
  deviation the same, and the count that names a fit at the cap equal.
- Both builds standardise on the fit's rows, then split, then make a fresh
  estimator with an integer seed; copy the weights they keep; test
  `best - loss > 0.0001` on a finite loss; ask patience before the cap.
- Which rows a fit holds: under the random scheme the fold fits are subsets
  of the training rows and the final fit holds no holdout row; under time
  order the fits are expanding windows and the last rows are never in one.
- Application against reference under time order, two classes, three
  classes and a regression, at eight caps: every fold score and the
  headline identical.
- `not_converged` named exactly the configurations the reviewer's own count
  gave, the same on both builds, at caps 1 to 1,000; a fit that patience
  ended on its last allowed pass was not counted.
- No warning of any kind reached Python's `warnings` in 234 runs.
- Determinism: identical files twice and at `n_jobs` 1 and 2, both builds.
- No inflation from keeping the best pass: the network alone on noise, 16
  seeds each: mean skill −0.001 (balanced class), +0.033 (a class of 8%),
  −0.090 (regression), with p under 0.05 on 1 of 16 each.
- A regression with real nonlinear signal: 0.908 to 0.953 where the linear
  model gave about zero and the ceiling is about 0.96.
- Time order and entities: the network scored lower than the linear model
  on a persistent series and on a panel, and nothing was inflated.

## Not checked

The suite, the gate, its self-test, the mutation check, the battery and the
generated tables were not run by this reviewer, and the tests were not
read. Nothing was run on Windows or on tables above 3,000 rows apart from
direct fits. A loss that is not finite in a real run and the fallback of
D38 with the network were read, not provoked. The command line was not run.
