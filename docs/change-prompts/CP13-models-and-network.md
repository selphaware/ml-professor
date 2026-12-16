# CP13 — phase 1, pass 12: the caller's list of model families, the iteration cap, and a small neural network

**What this file is.** Like CP11 and CP12, a record and a contract, not a
prompt that started a loop session. Sections 1 to 9 are the contract of the
pass: the application, the reference and the tests are each built from them,
apart from one another. The last section says how the pass was run and what
was proven.

**Decisions:** D67 (a small neural network family from scikit-learn), D75
(the caller sets the iteration cap), D92 (the owner's rulings of 2026-12-16:
the caller chooses the families, the network is one of them and is not a
default; the network's settings).

## 1. The invariant

A call that passes neither `models` nor `max_iter` produces what it produced
before the pass, in every file and every number, but for two new keys:
`input.models`, the names of the families that ran, and `input.max_iter`,
1000. `meta.schema_version` stays 1. The nine limitation sentences are
unchanged. No family is added to a default set: the neural network runs only
when the caller names it.

## 2. The two arguments

```python
mlprofessor.profile(data, target, task="auto", time_col=None, gap=0,
                    profile="full", seed=0, out_dir=None, n_jobs=-1,
                    duplicates="error", group_col=None, roles=None,
                    models=None, max_iter=1000)
```

Fourteen parameters, in this order and with these defaults.

### 2.1 `models`

The built-in families have five names, in this order, which is the order of
the models table and the tie-break order wherever two families run together:

| Name | What it is | Configurations |
|---|---|---|
| `linear` | logistic regression, or ridge regression | 6 under `full`, 1 under `fast` |
| `tree` | one decision tree | 1 |
| `forest` | a random forest | 6 |
| `boosting` | histogram gradient boosting | 6 |
| `network` | a small neural network (section 4) | 6 |

Each family that was there before the pass keeps the estimator, the fixed
settings, the grid and the configuration names it had (spec 4.1). `tree` is
the single configuration `tree-0` under either profile.

**The default sets are what they were:** `linear`, `forest`, `boosting`
under `profile="full"`; `linear`, `tree` under `profile="fast"`.
`models=None` means the profile's default set.

**`models` is `None`, or a `list`, `tuple`, `set` or `frozenset` of family
names.** The families that run are those it names, in the fixed order above
whatever order they were passed in. A name given more than once is one
statement.

- Under `profile="full"` any of the five may be named. With all five: 25
  configurations, 125 cross-validation fits.
- Under `profile="fast"` only `linear` and `tree` may be named, each with
  its one configuration. The fast profile is its two small models; nothing
  else is built for it.

**An invalid `models` is an `InputError`, before anything is loaded:**

- it is neither `None` nor a `list`, `tuple`, `set` or `frozenset` (a bare
  text such as `"linear"` is refused: it is not a list of names);
- it is empty;
- an item is not a `str`;
- an item is not exactly one of the five names (the case counts);
- under `profile="fast"`, an item is `forest`, `boosting` or `network`. The
  message holds the name and the word `full`.

**The seam (spec 2.6).** When `extensions.use(families=...)` is in force,
its families run, whatever `models` holds; `models` is still validated as
above.

### 2.2 `max_iter`

A positive whole number, default 1000: an `int` that is not a `bool`, or a
numpy integer, of at least 1. Anything else is an `InputError` before
anything is loaded.

It is the iteration cap of every built-in model that iterates until it
converges:

- `linear` in a classification: `LogisticRegression(max_iter=max_iter)`,
  where 1000 was fixed;
- `network`: its `max_iter` (section 4).

It is **not** handed to: ridge regression, which is solved directly and has
no cap in effect; trees and forests, which have no such setting; and
`boosting`, whose `max_iter` is its number of trees and stays on the pinned
grid of D25 (100 or 300; `models[].params` shows it). The leak screen and
every other fitted step are unchanged.

### 2.3 The command line

```
       [--models NAME[,NAME...]] [--max-iter N]
```

`--models` takes family names separated by commas, with no spaces:
`--models linear,forest,network`. Refused when the command line is parsed,
exit 2: an empty value, an empty item (`linear,,tree`), a name that is not
one of the five. A name given twice is one statement. `forest`, `boosting`
or `network` under `--profile fast` is the function's `InputError`, exit 3. A space after a comma makes a name that is not one of the five (`"linear, tree"`), and is refused the same way, exit 2.
**`--models` is given once** (after the review): a command line that holds it twice is refused at parsing, exit 2, where the last would otherwise win in silence. `--max-iter` given twice keeps the last, as every option that takes one value does.

`--max-iter N`: a value that is not a whole number is refused at parsing,
exit 2; a whole number below 1 is the function's `InputError`, exit 3.

## 3. Two warnings

### 3.1 `default_family_left_out`

Exactly one warning, `column` null, when the caller passed `models` and at
least one family of the profile's default set is not among the families it
names. Its message holds the name of every default family left out, in the
fixed order, and the word `models`. The headline of such a run measures
fewer kinds of model than the tool's default, and a low score from it says
less.

Never when `models` is `None`; never when every default family of the
profile is named, with or without others; never under the seam.

### 3.2 `not_converged`

Exactly one warning, `column` null, when at least one fit of at least one
configuration ended because it reached `max_iter` without converging: any
of its cross-validation fits, or the final fit of the chosen configuration,
or a fit of the fallback of D38. Its message holds the name of every such
configuration (`linear-3`, `network-0`), in the order of the models table,
the cap as a whole number in digits, and the word `max_iter`.

It changes nothing else: the fit's result is used as it is. scikit-learn
says that a fit stopped at its cap with a `ConvergenceWarning`; the tool
takes it from there, and **no `ConvergenceWarning` reaches the caller's
Python `warnings`** from any built-in fit (spec 2.5: a warning is always in
the output, never only in the `warnings` module). Before the pass it did
reach them, and the output said nothing
(`docs/measurements/CP12/next-pass/`).

Never for `tree`, `forest`, `boosting` or ridge regression, which have no
cap; never for a family supplied through the seam.

**For the logistic regression the test is scikit-learn's own (the lead's
reading, 2026-12-16, after the two builds read it differently).** A `linear`
configuration is named exactly when scikit-learn raised a
`ConvergenceWarning` in one of its fits, whatever the cause. **For the
network the test is the tool's own count of passes** (section 4, D93). For
the logistic regression the cause is the cap in all but a rare case: its solver can also give up
below the cap when its line search fails. That fit is named too, because the
tool takes the warning out of Python's `warnings` and nothing else would
then say that the fit did not converge; the message says "or earlier" for
that reason. One build first named a fit only when its count of iterations
had reached the cap, and so took that warning and said nothing.

**At the default cap this warning is new information on an old run.** A
table on which a logistic fit does not converge within 1,000 iterations
finished in silence before the pass and now carries `not_converged`: that
is D75, and the one way in which a call that passes neither argument can
differ beyond the two keys of section 1. None of the gate's runs is such a
table.

## 4. The `network` family (D67, D92, D93)

**This section was rewritten after the independent review (D93, the owner's
ruling of 2026-12-16; section 10 says what it replaced and why).**

scikit-learn's `MLPClassifier` in a classification and `MLPRegressor` in a
regression, trained **one pass at a time by the tool's own loop**, which
stops on the loss of rows held out inside the fit. It is handed the same
preprocessed matrix as every family (imputed, standardised, one-hot levels:
spec step 9).

| | |
|---|---|
| The estimator | `MLPClassifier(...)` / `MLPRegressor(...)` with `hidden_layer_sizes` and `alpha` from the grid, `solver="adam"`, `activation="relu"`, `learning_rate_init=0.01`, `random_state=seed`; every other argument scikit-learn's default. `early_stopping` stays `False`: scikit-learn's own early stopping is not used |
| Grid, index 0 first | (`hidden_layer_sizes`, `alpha`): ((100,), 0.0001), ((100,), 0.01), ((32,), 0.0001), ((32,), 0.01), ((64, 32), 0.0001), ((64, 32), 0.01) |
| The loop | an inner tenth held out; patience 30 passes; an improvement is a loss lower by more than 0.0001; at most `max_iter` passes; the weights of the best pass are kept |

`models[].params` holds exactly the two grid arguments, with
`hidden_layer_sizes` written as a list of whole numbers (`[100]`,
`[64, 32]`).

**One fit, step by step.** Both builds must do exactly this, in this order,
so that on the same rows they give the same numbers to the last digit.

1. *In a regression,* take the mean and the standard deviation of the
   target over the rows the fit is handed (`numpy.std` with no correction; a
   deviation of 0 is read as 1) and standardise the target with them. Every
   later step of the fit sees the standardised target.
2. *Hold out the inner tenth:*
   `sklearn.model_selection.train_test_split(X, y, test_size=0.1,
   random_state=seed, stratify=y)` in a classification, and the same call
   with no `stratify` in a regression. The first part is the inner training
   rows, the second the inner rows. Both are used in the order that call
   returns them.
3. *Make the estimator* of the table above.
4. *Pass by pass,* up to `max_iter` passes: call `partial_fit` on the inner
   training rows (in a classification with `classes=numpy.unique(y)`, `y`
   being the target of all the rows of the fit). Then compute the **inner
   loss** on the inner rows: in a classification
   `sklearn.metrics.log_loss(y_inner, predict_proba(X_inner),
   labels=classes)`; in a regression the mean of the squared differences
   between `predict(X_inner)` and the standardised target. If the loss is
   finite and lower than the best so far by more than 0.0001, written
   `best - loss > 0.0001` so that both builds round alike (the first finite
   loss always is), it becomes the best, a copy of `coefs_` and
   `intercepts_` is kept, and the count of passes without improvement goes
   back to 0. Otherwise that count goes up by one, and **when it reaches 30
   the loop ends.** Patience is asked first: a loop that patience ends on
   its `max_iter`-th pass was ended by patience.
5. *After the loop,* put the kept `coefs_` and `intercepts_` back. If no
   pass had a finite loss, the fit raises. (Probabilities that are not
   finite make `log_loss` itself raise: that fit fails at once.)

   scikit-learn rebuilds its random stream from the integer seed at every
   `partial_fit`, so every pass visits the inner training rows in the same
   shuffled order. Measured against a stream that goes on from pass to pass
   (`docs/measurements/CP13/reshuffle.py`, 90 fits on the rare-class table
   and 36 on the ring): mean skill 0.700 against 0.706, and 0.779 against
   0.783. It is left as scikit-learn does it.
6. *Predictions:* `predict_proba`, its columns in class order (D88), in a
   classification; in a regression `predict` × the deviation + the mean of
   step 1, before anything reads them.

**The stopping rule reads the loss, never accuracy** (D93). scikit-learn's
own early stopping scores the inner rows by accuracy in a classification.
With a rare class accuracy stands at the majority's share from the first
pass, so it never improves, and the fit keeps the weights of its first pass:
measured, on tables with 5% of one class and a real linear signal the
family alone reported a skill below 0.3 on 7 of 18, where the linear model
gave 0.68 to 0.81 (section 10). The log loss moves whenever the
probabilities do.

**The patience of thirty passes and the learning rate of 0.01** are the
owner's ruling of D92 on a measurement (scikit-learn's own ten passes and
0.001 learned nothing on a class shaped as a ring), and stand.

**The inner tenth** is rows of the fit: never a row of the fold's validation
part and never a holdout row, because no fit is handed one. It is never
trained on. It decides when the fit stops and which pass's weights are
kept, and nothing else: no score that is reported is computed on it. In a
classification it is drawn within each class; otherwise at random among the
fit's rows, **whatever the scheme**: under time order it is not the latest
rows, and with entities it cuts through them. It is a stated limit.

**`not_converged` for the network** (3.2) is the tool's own count: a
configuration is named when one of its fits made `max_iter` passes and
patience had not ended it. scikit-learn raises no `ConvergenceWarning` from
`partial_fit`; if a version of it does, the warning is taken like any other
`ConvergenceWarning` of a built-in fit, reaches nobody, and names nothing.

**No other family, no baseline and no score** is touched by the
standardised target.

**Three classes or more:** the network takes the classes as they are, and
its probabilities are read in class order like every family's (D88).

**A fit that raises** fails its configuration, as for every family (spec
step 9); a prediction that is not finite fails it too (D44). A fit in which
a class has one row raises inside `train_test_split`, which needs two of a
class to draw within it, and so does a fit too small for a tenth. (As first
written this said the tenth "must be able to hold every class"; the second
review measured that a class of two to four rows in a fit usually has no
row in the tenth, and the fit goes ahead with its loss read on the other
classes.) So where a
fold trains on a handful of rows (the folds of `selection_not_made`, step
9), every network configuration fails, and with the network alone the run
stops with `all_models_failed`: a stated limit.

**The same seed gives the same files,** at any `n_jobs`: BLAS is held to one
thread, as it always is.

## 5. Output

- `input.models`: a list, always present. The names of the families whose
  configurations are in the models table, in table order: the default set
  when nothing was passed, the caller's families in the fixed order when
  `models` was passed, the seam's families under the seam.
- `input.max_iter`: a whole number, always present.
- `models[].family` gains the values `tree` under `full` and `network`.
- Reconciliation (spec 5.3): `input.models` equals the distinct values of
  `models[].family` in table order; a `default_family_left_out` warning is
  present exactly when `models` was passed, no seam is in force and a
  default family of the profile is not in `input.models`; every
  configuration a `not_converged` warning names is a `linear` configuration
  of a classification or a `network` configuration.
- The console summary is unchanged: the two new warning codes show in it as
  every warning code does.

## 6. Names fixed by this pass

| Kind | Name |
|---|---|
| arguments | `models`, `--models`; `max_iter`, `--max-iter` |
| family names | `linear`, `tree`, `forest`, `boosting`, `network` |
| warnings | `default_family_left_out`, `not_converged` |
| output keys | `input.models`, `input.max_iter` |

## 7. Failure modes, gate checks and datasets

Datasets are added last so that no seed and no file of an older dataset
moves. The two network checks that assert a band are measured first, over
30 seeds, on the good reference, on the application once it is built, and
on the broken copies that bear on them: the band and the gap between good
and broken are reported with the change and written into spec 10. No band
is written here.

| Dataset | What it holds |
|---|---|
| `models_signal` | 1,200 rows, a classification of two classes with plain linear signal in `f1` and `f2` and two noise columns. |
| `network_rings` | 1,500 rows, a classification of two classes that a straight line cannot separate: the class is whether a point of (`x1`, `x2`) lies inside a ring, with a little label noise; two more noise columns. |
| `network_noise` | 1,500 rows, a regression: six noise columns and a target drawn apart from them, with a mean near 1,000 and a spread near 250. |
| `network_rare` (D93) | A classification of two classes of which one is rare, about one row in twenty, with a real signal in two columns and two noise columns; built so that a stopping rule that reads accuracy keeps the weights of its first pass (no row, or almost none, is more likely than not to be of the rare class). Its size and its exact construction are the judge's, set by measurement. |

| Run | Dataset | Arguments beside `--no-time-order --no-entities --seed 0 --n-jobs 1` |
|---|---|---|
| `models_only_linear` | `models_signal` | `--profile fast --models linear` |
| `models_cap_one` | `models_signal` | `--profile fast --max-iter 1` |
| `models_fast_network` | `models_signal` | `--profile fast --models linear,network` |
| `network_rings_linear` | `network_rings` | `--profile full --models linear` |
| `network_rings_both` | `network_rings` | `--profile full --models linear,network` |
| `network_noise_alone` | `network_noise` | `--profile full --models network` |
| `network_noise_again` | `network_noise` | the same call a second time |
| `network_rare_alone` (D93) | `network_rare` | `--profile full --models network` |

| Check | Catches | Asserts |
|---|---|---|
| `models.only_named_run` | F50 | In `models_only_linear`, the models table holds `linear-0` and nothing else; `input.models` is `["linear"]`; `cv.n_configurations` is 1. |
| `models.left_out_named` | F51 | In the same run, exactly one `default_family_left_out` warning, its message holding `tree` and `models`. |
| `maxiter.cap_named` | F52 | In `models_cap_one`, `input.max_iter` is 1 and exactly one `not_converged` warning names `linear-0` and holds `1` and `max_iter`; no such warning in `models_only_linear`. |
| `models.fast_network_stops` | F53 | `models_fast_network` exits 3 with `input_error`, the message holding `network` and `full`; no `profile.json`. |
| `network.learns_the_rings` | F54 | `network_rings_linear` has skill in a measured band about zero; `network_rings_both` has skill in a measured band well above it, and its chosen configuration is a `network` one. |
| `network.noise` | F55 | `network_noise_alone` has skill in a measured band about zero, and its predictions lie on the target's scale: the mean of `y_pred` is within the band measured for it, near 1,000. |
| `network.deterministic` | F56 | `network_noise_again` writes the files of `network_noise_alone`, but for `meta.timing`. |
| `network.rare_class` (D93) | F57 | `network_rare_alone` lists the six network configurations alone and has skill in a measured band, well above the range measured for a stopping rule that reads accuracy. |

Whether a full-profile run belongs to the per-edit gate or to its slow
checks is decided by its measured time: a check whose runs take more than a
few seconds here is slow.

| Failure mode | The broken copy |
|---|---|
| F50 | `models` is written to `input.models` and not applied: the profile's default families all run. |
| F51 | A default family is left out and nothing says so: no `default_family_left_out` warning. |
| F52 | A fit stops at the cap and nothing says so: no `not_converged` warning is ever raised. |
| F53 | Under the fast profile a family it does not have is dropped in silence and the run goes ahead without it. |
| F54 | The `network` family is listed and never really fitted: its configurations are built as the linear model's. |
| F55 | In a regression the network's predictions are never turned back from the standardised target: they are written and scored on the wrong scale. |
| F56 | The network ignores the seed: two identical calls differ. |
| F57 (D93) | The network's stopping rule reads accuracy on the inner rows, not the loss (in a regression R², which is the loss in another form, so the copy differs in a classification only): a pass is the best so far when its accuracy is higher by more than 0.0001. On a rare class no pass beats the first, and the fit keeps the weights of its first pass. |

## 8. Small faults the gate cannot see

Each has a broken copy of the reference (`BROKEN == "M.."`) and a guard test
named for it, in `tests/test_guard_models.py` unless another file is given.

| Fault | Description |
|---|---|
| M99 | The families run in the order they were passed, not in the fixed order: the models table, `input.models` and the tie-break follow the caller's order. |
| M100 | A name of `models` that is no family is dropped in silence, where it is an `InputError`. |
| M101 | `max_iter` is written to `input.max_iter` and not handed to the logistic regression, which keeps 1000. |
| M102 | The network's regression target is standardised with the mean and deviation of every usable row, not of the rows of each fit. |
| M103 | `not_converged` names every configuration of a family that has a cap, whether or not its fits reached it. |
| M104 | scikit-learn's `ConvergenceWarning` still reaches the caller's Python `warnings`. |
| M105 | `default_family_left_out` is raised whenever `models` is passed, also when every default family is named. |
| M106 | A bare text is read as a list: `models="linear"` is accepted. |
| M107 | `max_iter=True` is accepted as 1. |
| M108 | Under the seam the caller's `models` still decides: the seam's families are filtered by it or replaced. |
| M109 (D93) | The network keeps the weights of its last pass, not of the pass with the lowest inner loss. |
| M110 (D93) | The inner tenth is not held out: every row of the fit is handed to each pass, and the tenth is scored after it was trained on. |
| M111 (D93) | In a classification the inner tenth is drawn without regard to class (no `stratify`). |
| M112 (D93) | `not_converged` is never raised for the network: only scikit-learn's own warning is read, and the loop raises none. |

## 9. What stays as it is

- Every default: the families of each profile, their grids, the cap of
  1000.
- The rules of selection, the fallback of D38, the scores and the baselines.
- The leak screen, which fits its own small models and takes no `max_iter`.
- The fast profile's row cap and its two configurations.
- The nine limitation sentences; `meta.schema_version`.
- Deep learning with Keras or PyTorch: a later phase (D67).

## 10. After the independent review: the network stops on the loss (D93)

The pass as first built passed everything it was judged by. An independent
reviewer that had built none of it then ran its own tables
(`docs/reviews/pass12-independent-review.md`). Verdict: fix first.

**What it found.** The network was scikit-learn's with `early_stopping=True`,
which scores the inner tenth by accuracy in a classification. On 2,000 rows
with four N(0, 1) columns, `z` = 1.5 × `x1` − `x2` plus logistic noise and
the class "yes" for the top 5% of `z`, over 18 seeds, full profile:
`models=["network"]` gave a skill below 0.3 on 7 (0.07, 0.06, −0.26, 0.00,
−0.05, −0.10, 0.09) with a median of 0.70; `models=["linear"]` gave 0.68 to
0.81 on all 18. On those 7 the inner accuracy stood at 0.95, the majority's
share, from the first pass; 19 and 26 of the 30 selection fits of two of
them ended at pass 32 with the weights of pass 1. Nothing in the output said
so: the fit had stopped "normally". With `linear` named beside the network
the folds chose it, and no number was inflated.

**What the lead measured then** (`docs/measurements/CP13/logloss_stop.py`,
direct fits, three shapes, the same patience and learning rate): a loop of
`partial_fit` that stops on the log loss of a stratified inner tenth. On the
rare-class table, 10 seeds: the accuracy rule fell below 0.2 on 7 of 30
fits; the loss rule's lowest was 0.56, beside the logistic regression's
0.67 to 0.80. On the ring, 8 seeds: the accuracy rule fell below 0.6 on 3 of
24 fits (0.57, 0.24, 0.11, all of the shape (32,)); the loss rule's lowest
was 0.74. The cost is time: the slowest fits went from about 0.7 seconds to
between 2 and 4.

**The owner's ruling (2026-12-16): the loss rule, in this pass** (option A;
option B was to ship as built with the limit stated). Section 4 is rewritten
for it. One failure mode, one dataset, one run and one check are added
(F57, `network_rare`, `network_rare_alone`, `network.rare_class`), and four
small faults (M109 to M112). The three bands of the first build are
measured again. Totals: 82 checks, 66 failure modes, 82 pairs; 112 small
faults; 178 variants.

**Also from the review, with no ruling needed.** (a) A stated limit: the
highest headline among several runs with different `models` lists has been
chosen on the holdout. On 41 tables of noise the default set's mean skill
was 0.000 and the best of six runs' +0.130; families are compared inside
one run, by naming them together, where the folds choose. (b) "It decides
only when a fit stops" was untrue of scikit-learn's early stopping, which
also keeps the best pass's weights; section 4 now says what the inner tenth
does. (c) Where a fold trains on a handful of rows every network
configuration fails: stated. (d) `--models` given twice is refused (2.3).
(e) Tests added: the network under the grouped scheme, under
`duplicates="group"` and under time order with entities; a `not_converged`
that only the final fit can raise; a rare class. (f) Three stale sentences
in `CLAUDE.md`, the spec's index and the plan.

## 11. How the pass was run, and what was proven

**Session:** one cloud session on 2026-12-16, on a two-core Linux machine
with the pinned libraries (Python 3.12). A lead (Fable) wrote the contract
above and put the rulings of D92 and D93 to the owner; agents (Opus) built
each part from it. Like the tenth and eleventh passes it was **not** built
through `loop/run_loop.py`. The tasks T90 to T94 in `plan/tasks.json` record
how the loop would build it, so that the loop's ratchet holds the new gate
checks and tests from now on. It also records, in the documents of the
eleventh pass, the long proofs that pass passed on GitHub's runners
(`docs/measurements/CP12/reports/long_proofs_github.txt`).

1. The owner ruled on the points of D92 (the caller chooses the families;
   the network is one of them and no default; the cap of D75; the stopping
   rule, after a measurement on a ring). The lead wrote sections 1 to 9 and
   fixed every name in advance.
2. **Three parties built from the contract, apart from one another:** the
   application; the reference with its broken copies and the gate; the
   tests. None read another's files. Two readings the contract had left
   open were settled by the lead when the builds differed (3.2: what counts
   as not converged; 4: the deviation of the target).
3. The battery, the generated tables, `spec.md`, `CLAUDE.md`, the README,
   `PYPI.md`, the test plan and the tasks were brought into line.
4. **An independent review** of all of it, read-only, returned **fix first**
   (`docs/reviews/pass12-independent-review.md`): scikit-learn's early
   stopping reads accuracy, and on a rare class the network alone reported
   no skill where the linear model found it. Both builds had conformed to
   the contract; the contract's stopping rule was wrong for a rare class.
5. **The owner ruled (D93): the network stops on the loss of its inner rows,
   in this pass.** Section 4 was rewritten and built again by the same three
   parties in the same way, with one more failure mode (F57), its dataset
   and check, and four more small faults (M109 to M112).
6. **A second independent review,** of the rebuilt loop, returned **ship**:
   it wrote the loop a third time from section 4 and replayed every network
   fit of 33 runs on the rows each build handed its network, with the kept
   weights identical to the last bit. It asked for limits to be stated (a
   class of about 100 rows or fewer; rows written twice under
   `duplicates="group"`; one extreme target value), which they now are, and
   proposed a warning for a network fit that never learned, which is
   recorded in `docs/BACKLOG.md` as proposed and not decided. The tests of
   the rebuilt loop were finished after that review and were not reviewed.

**Proven on the two-core machine, on the pass as it now stands:**

- `verify/smoke_test.py --list`: 82 checks; 66 failure modes; 82 pairs of a
  check and its mode; 6 slow checks.
- The gate with `--fast` passes on the application (76 checks) and on the
  good reference, and the four slow network checks pass on each
  (`docs/measurements/CP13/reports/gate_fast_application.txt`,
  `gate_network_checks_application.txt`).
- **The invariant:** each of the 56 run folders of the fast gate that
  existed before the pass, compared with a copy kept from the unchanged
  build: `predictions.csv` byte for byte and `profile.json` but for
  `meta.timing`, `input.models` (the profile's default set) and
  `input.max_iter` (1000). No difference on the application, before and
  after D93; on the reference 46 finished runs and 14 stops, the older
  full-profile runs at one thread among them. The builder's three
  full-profile tables and the first reviewer's eight tables of every scheme
  were the same before and after.
- **Each of the eight new pairs by hand:** on each broken copy F50 to F57
  the check that names it fails (the self-test cannot run on two cores).
  F57's message begins: "skill on network_rare, --models network is
  -0.369143, expected between 0.12 and 0.93".
- **The bands,** over 30 data seeds on the reference, the application and
  the broken copies: spec 10.1 and 10.14. **`network.rare_class` has no
  clear gap on every seed:** F57 is far below the band on 28 seeds of 30 and
  inside it on 2. It is kept, with that stated, and the exact proof of the
  rule is the tests that count a fit's passes.
- **The two builds agree on the loop.** Under time order, where the rows of
  every fit are the same on both sides, every network fold score and the
  headline are identical to the last digit in both tasks (the judge's
  builder, and the second reviewer at eight caps).
- **The mutation check in its short form:** the good reference and the 22
  new variants (F50 to F57, M99 to M112) against the pass's five test files
  and the six loosened tests, 302 tests. The good reference fails none;
  each variant fails between 3 and 60, the guards named for it among them
  (`docs/measurements/CP13/reports/mini_mutation.txt`).
- **The suite on the application,** the six judge-tools files left out:
  2,954 passed, none failed.
- **The battery,** for the three new runs with every change and the three
  new changes on every run: 304 tool runs on each side, all holding
  (first build; the battery runs no network). `--list`: 2,354 tool runs in
  all, 9 stated limits, 0 open.
- **The generated tables:** 300 of the twelfth pass's series agree, with the
  rebuilt loop (23 network runs among them, 9 under time order); 190 older
  tables agreed on the first build.

**To be run on GitHub's runners (D89) before the change is merged,** by the
workflow `Long proofs`, which starts by itself on the pull request because
the pull request changes the workflow: the suite; the full gate; the gate's
self-test with all 66 broken copies; the whole mutation check, 178 variants
in fifteen shards; the whole battery; the whole generated-table test, 1,500
tables.

**Not done:** nothing was run on Windows or on the owner's machine;
`loop/run_loop.py doctor` was not run; no run time was measured on the
owner's machine. A `not_converged` that only the final fit raises, and the
fallback of D38 with the network, are read in the code and not held by a
test: no table gives the first on both builds, whose splits differ.

**The package version** in `pyproject.toml` stays 0.1.0a3: the versions on
the package index are 0.1.0a1 and 0.1.0a2, so one release, 0.1.0a3, covers
the eleventh and the twelfth pass. Nothing is published by this pass.

