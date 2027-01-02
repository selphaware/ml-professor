# Predictable Professor, phase 1: the contract

This file is what the application is built from and what the tests are written
against. It restates the owner's decisions (`docs/DECISIONS.md`, cited as D1 to
D112) without changing them, pins every value they leave to this stage, and
defines the interface precisely enough to test without seeing the code.

Words used throughout: **pinned** means part of the contract; **open** means
the builder may choose and no test may depend on it (section 11).

Contents: 1 scope, 2 interface, 3 methodology in order, 4 pinned values,
5 output, 6 loading and types, 7 edges, 8 failure modes, 9 facts from Phase 0,
10 measured values, 11 what is open, 12 decision index, 13 predicting ahead
(`forecast()`; sections 1 to 11 are about `profile()`).

---

## 1. Scope (D1, D3)

`predictable_professor` is a Python package. A data scientist passes one table and names
a target column, and gets back a measurement of how predictable that target is.

In phase 1: one table, supervised learning, classification with two classes
or more (D85, D88) and regression, a random or a time-ordered validation
scheme, a declared entity
column that keeps the rows of one entity together (D57), one headline number
with its uncertainty, and a complete account of every row and column.

**Every call says two things, and the tool assumes neither (D63).** Whether the
rows are ordered in time: `time_col` is a column's name, or `False`. Whether
rows belong together: `group_col` is a column's name, or `False`. A call that
leaves either unsaid ends in a named error that says what to pass, whatever
the table holds: with or without a date column, with unique or repeated
timestamps, for classification and regression alike. Until D63 the tool asked
only where it saw a reason (a column in a date form, a persistent panel: D58),
and the fifth review found three everyday tables on which it saw none and
reported an inflated headline. What the table shows is still said, as the
tool's doubt about a statement and never as a reason to go ahead or to stop:
a column of dates under `time_col=False`, a persistent panel under
`group_col=False`, each a warning.

Holdout rows that are copies of training rows end in a named error too (D49),
and the caller chooses. A headline of that kind is printed only when the
caller has said, in the call, that the reason does not apply.

Not in phase 1, and not to be built: joins or several tables,
unsupervised methods, features made from dates or text,
an HTML report, any user interface, Parquet or Excel input, packaging for
`pip install`. pandas, numpy, scikit-learn and threadpoolctl are the only
third-party imports. No network access at run time. Until D85 multiclass
classification was in that list; it is built with the tenth pass (CP11; D85,
D88).

The package is the folder `predictable_professor` at the root of the repository and is
run from the repo root. It is never installed into the interpreter. No
command, test or check depends on the folder the repository is in or on one
machine's interpreter (D89): each is run with the interpreter of an
environment that holds the pinned libraries, wherever that is.

The repo also carries one small synthetic table, `examples/customers.csv`, for
the commands the README shows (D41). The README names no file under
`verify/` or `tests/`: those folders belong to the judge, and part of
`verify/` exists only after the gate has run. Where the README describes the
fast profile's cap of 2,000 rows it says which rows are kept under each
scheme, as step 6 has it: drawn at random from the seed when there is no time
column, the most recent whole timestamps when there is one (D46). Its wording
is the builder's.

---

## 2. Interface (D2, D17)

### 2.1 The function

```python
predictable_professor.profile(data, target, task="auto", time_col=None, gap=0,
                    profile="full", seed=0, out_dir=None, n_jobs=-1,
                    duplicates="error", group_col=None,
                    roles=None, models=None, max_iter=1000,
                    folds=5, params=None) -> ProfileResult
```

These sixteen parameters, in this order and with these defaults, are the
whole signature (D49, D54, D57, D90, D92, D108). The first ten are as they were
before `group_col`, the first eleven as they were before `roles`, the
first twelve as they were before `models` and `max_iter`, and the first
fourteen as they were before `folds` and `params`.
`None`, the default of `time_col` and of `group_col`, means "not said": D63
changed what a call that leaves it there does, and not the signature.

| Argument | Meaning |
|---|---|
| `data` | A pandas DataFrame, or a path (`str` or `os.PathLike`) to a CSV file. A DataFrame is never modified. |
| `target` | Name of the target column. |
| `task` | `"auto"`, `"classification"` or `"regression"` (D4). |
| `time_col` | Name of the time column, or `False`; `None` is "not said". Never inferred (D7). A name: the time-ordered scheme is used. `False`: the caller's statement that the order of the rows in time does not matter; the rows are split at random whatever the columns hold. `None`, passed or left as the default: nothing is said about time order, and the run stops with `time_order_undeclared`, whatever the table holds (step 5; D63). What was passed is recorded in `input.time_col`. `True` is an `InputError`: it names no column and states nothing. |
| `gap` | A whole number of distinct timestamps, at least 0 (D7). A gap above 0 without a time column (`time_col` is `None` or `False`) is an `input_error`. |
| `profile` | `"full"` or `"fast"` (D12). |
| `seed` | A whole number from 0 to 4,294,967,295 (2³² − 1), the range scikit-learn takes as a seed (D45). It drives the row cap, the split, the folds, every model and every resample. A larger seed is never folded down, since two seeds would then give one run: it is an `InputError`, like a negative one. The largest allowed seed runs. |
| `out_dir` | A folder, or `None`. When given it is created if missing and `profile.json` and `predictions.csv` are written into it. It cannot be used when the path, or the nearest folder above it that exists, is something other than a folder (it names an existing file, for one): an `InputError` like any other invalid argument, found without creating anything (D39). |
| `n_jobs` | `-1` for every core (`os.cpu_count()`), or a positive whole number (D17). |
| `duplicates` | `"error"`, `"keep"` or `"group"` (D49, D57, D60). What happens, when there is no time column, to rows that are copies of one another (step 8a). `"error"`: the run stops once too many holdout rows have a copy among the training rows. `"keep"`: it goes ahead and the output says so. `"group"`: before the split, the rows that agree in every feature column are kept together, on one side of the holdout split and of every fold, whatever their target (step 7; D62). No combination of feature values is then on both sides of the split or in two folds, and the output says how many rows agreed with another. Under the time-ordered scheme it changes nothing. Any other value, a value that is not text among them (`True`, `None`), is an `InputError`. |
| `group_col` | Name of the entity column, or `False`; `None` is "not said" (D57, D63). An entity is whatever several rows can belong to: a customer, a patient, a device, one series of a panel. A name: with no time column, the rows of one entity stay on one side of the holdout split and of every fold (step 7); with a time column the split is by time as ever, and each entity has its own previous value (step 11). The column is not a feature. `False`: the caller's statement that no rows belong together. `None`, passed or left as the default: nothing is said about entities, and the run stops, whatever the table holds: with `entities_undeclared` when time order was stated, and with `time_order_undeclared`, whose message then asks for both, when it was not (step 5; D63). What was passed is recorded in `input.group_col`. Any other value that is not text (`True`, a number) is an `InputError`, as is a `group_col` that equals `target` or `time_col`. |
| `roles` | `None`, or a mapping (a `dict`, or any `collections.abc.Mapping`) from a column's name to `"feature"` or `"excluded"` (D76 point 5, D90). The caller's override of what step 5 and the leak screen of step 8 decide for that column. `"excluded"`: a column the rules make a feature is excluded, with the reason `excluded_by_caller`. `"feature"`: three rules of step 5 are not asked for the column (dates written as whole numbers, and the two identifier rules), and the leak screen does not exclude it; where the other rules of step 5 still exclude it the run stops with `role_override_refused` (step 5, "The caller's override"; step 8). `None` and an empty mapping say nothing and are the same call. What was passed is recorded in `input.roles`. An `InputError`: a `roles` that is neither `None` nor a mapping (a list of pairs, a text, a number, `True`); a key that is not a `str`; a value that is not exactly `"feature"` or `"excluded"` (any other text, `"Feature"` among them, or a value that is not text); a key that equals `target`, or that equals `time_col` or `group_col` when that argument names a column: those three roles are said by their own arguments. A key that is no column of the table is `column_not_found`. |
| `models` | `None`, or a `list`, `tuple`, `set` or `frozenset` of family names: `linear`, `lasso`, `tree`, `forest`, `boosting`, `svm`, `network` (D92, D109; 4.1). The families that run are those it names, **in that fixed order whatever order they were passed in**; a name given more than once is one statement. `None` means the profile's default set, which is what it always was: `linear`, `forest`, `boosting` under `full`, and `linear`, `tree` under `fast`. Under `full` any of the seven may be named; under `fast` only `linear` and `tree`. What ran is recorded in `input.models`, and a default family left out is named by one `default_family_left_out` warning (2.5). An `InputError`: a `models` that is neither `None` nor one of those four containers (a bare text such as `"linear"` is refused: it is not a list of names); an empty one; an item that is not a `str`; an item that is not exactly one of the seven names, the case counting; and under `profile="fast"` an item that is `lasso`, `forest`, `boosting`, `svm` or `network`, with a message that holds the name and the word `full`. Under the seam (2.6) the seam's families run whatever `models` holds, and `models` is still validated. |
| `max_iter` | A positive whole number, default 1000: an `int` that is not a `bool`, or a numpy integer, of at least 1; anything else is an `InputError` (D75, D92). The iteration cap of every built-in model that iterates until it converges: the logistic regression of the `linear` family in a classification, where 1000 was fixed (D25), the `lasso` family in both tasks (D109), and the `network` family. It is not handed to ridge regression solved directly, which has no cap in effect; it is handed to a ridge regression that the caller's `params` gives a solver that goes step by step (`lsqr`, `sparse_cg`, `sag`, `saga`, `lbfgs`) or `positive` (2.8). Nor to trees and forests, which have no such setting, nor to `boosting`, whose own `max_iter` is its number of trees, nor to the `svm`, whose own `max_iter` is a parameter of its own, ten million steps unless the caller sets another (4.1.3). The leak screen is unchanged by it. The value is recorded in `input.max_iter`, and a fit that stops at the cap is named by one `not_converged` warning (2.5). |
| `folds` | A whole number from 2 to 20, default 5: an `int` that is not a `bool`, or a numpy integer; anything else is an `InputError` (D108, D111). How many cross-validation folds of the training rows compare the configurations (steps 7 and 9). It moves nothing else: not the holdout, not what the leak screen reads, which has five folds of its own whatever `folds` is, and not a fit on the training rows. Recorded in `input.folds` (2.8). |
| `params` | `None`, or a mapping from a model family to a mapping from one of its parameters to a value, several values or a range (D108, D110). A family the caller sets parameters of runs every combination of the values given and nothing of its usual settings; every other family runs its usual ones. 2.8 has the forms, the limits and every `InputError`. `None`, an empty mapping, and an empty mapping for a family say nothing. What ran is recorded in `input.params`. |

**The four combinations (D63).** `time_col=False` and `group_col=False`: the
random scheme. `time_col=False` and an entity column: the grouped scheme. A
time column and `group_col=False`: time order, with one baseline for the
table. A time column and an entity column: time order, with each entity's own
previous value (step 11). There is no fifth: a call with either unsaid does
not finish.

Any other value of an argument raises `InputError`, before anything is loaded:
a table that would itself raise an error on loading (duplicate column names,
for one) still gives the `InputError` of the argument. Nothing is written when
an error is raised.

**Process-wide settings are left as the caller had them** (D39), whether
`profile()` returns or raises; the same holds for every function of `stages`.
That covers `csv.field_size_limit()`, the thread limits `threadpoolctl`
reports, the `warnings` filters, numpy's error state, the working directory
and the environment. A test checks the first two: the others can be moved by a
library's first import, which is not the tool's doing.

### 2.2 The command line

```
python -m predictable_professor profile --data FILE.csv --target COLUMN --out FOLDER
       (--time-col COLUMN | --no-time-order)
       (--group-col COLUMN | --no-entities)
       [--task auto|classification|regression] [--gap N]
       [--profile full|fast] [--seed N] [--n-jobs N]
       [--duplicates error|keep|group]
       [--role COLUMN=ROLE ...]
       [--models NAME[,NAME...]] [--max-iter N]
       [--folds N] [--param FAMILY.PARAMETER=VALUES ...]

python -m predictable_professor params [--forecast] [--family NAME]
```

It is a thin wrapper: it calls `profile(...)` with `out_dir=FOLDER` and prints a
short plain-text summary to standard output. Defaults are those of the function.
`python -m predictable_professor --help` exits 0. `--duplicates` takes the three values of
the function's `duplicates` and no other: anything else is refused when the
command line is parsed, exit 2, as for `--task` and `--profile` (D49).

`--no-time-order` is `time_col=False` and `--no-entities` is `group_col=False`
(D58): each takes no value. `--time-col` and `--no-time-order` cannot be given
together, and nor can `--group-col` and `--no-entities`: either pair is
refused when the command line is parsed, exit 2, and nothing is written.

**`--role COLUMN=ROLE`, any number of times, is the function's `roles`
(D90).** The value is cut at its **last** equals sign: what stands before it
is the column's name, as it is, and what stands after it the role, so `--role
a=b=feature` names the column `a=b`. Refused when the command line is parsed,
exit 2, as for `--task`: a value with no equals sign; an empty column name; a
role that is not `feature` or `excluded`; the same column given twice with
two different roles. The same column given twice with the same role is one
statement. Everything else is the function's: `--role x=feature` where `x` is
the target is the function's `InputError`, and a column that is not in the
file is `column_not_found`, exit 3. A column whose name starts with a dash is
written with an equals sign after the option, `--role=-x=excluded`: `--role
-x=excluded` is two options to the command line, and exits 2 (D91).

**`--models NAME[,NAME...]` is the function's `models`, and `--max-iter N`
its `max_iter` (D92).** The family names are separated by commas, with no
spaces: `--models linear,forest,network`. Refused when the command line is
parsed, exit 2: an empty value, an empty item (`linear,,tree`), a name that
is not one of the seven (a space after a comma makes one), and `--models`
given twice on one command line, where the last would otherwise win in
silence. A name given twice in one list is one statement. `lasso`, `forest`,
`boosting`, `svm` or `network` under `--profile fast` is the function's
`InputError`, exit 3. For `--max-iter`, a value that is not a whole number
is refused at parsing, exit 2; a whole number below 1 is the function's
`InputError`, exit 3.

**`--folds N` is the function's `folds`, and `--param
FAMILY.PARAMETER=VALUES`, any number of times, its `params` (D110).** The
value is cut at its first equals sign, and what stands before it at its first
dot: the family, then the parameter. VALUES is

- one value: `svm.C=10`;
- several, separated by commas with no spaces: `svm.C=0.1,1,10`;
- a range: `MIN:MAX:STEP` goes up by STEP (`forest.n_estimators=100:500:100`),
  and `MIN:MAX:xTIMES` is multiplied by TIMES (`svm.gamma=0.001:1:x10`).

`none`, `true` and `false` in any case are Python's `None`, `True` and
`False`; what reads as a whole number is one, what reads as another number is
a float, and anything else is the text itself. The layers of a network are
written `64x32`. Refused when the command line is parsed, exit 2: a value
with no equals sign, no dot, no family, no parameter or nothing after the
equals sign; an empty item; a range of other than three parts, or with a part
that is no number; and one parameter given twice, whose values belong
together in one list. Everything else is the function's `InputError`, exit 3:
an unknown family or parameter, a value the parameter does not take, and a
`--folds` outside 2 to 20. A `--folds` that is not a whole number is refused
at parsing, exit 2.

**`params` lists what `--param` may set,** one line for each parameter of
each family: its name, its default, what it does and what it takes, from the
one catalogue of 4.1.1. `--forecast` lists those of `forecast` (13), and
`--family` one family; a family that only `forecast` has, without
`--forecast`, exits 2. The wording is open.

**One of each pair is needed (D63, D66).** With neither of a pair, the
function's `None` is passed, and the run stops as the function does, with its
own named error and its own message: exit code 3, never the exit code 2 of a
command line that could not be parsed. The message is the function's because
it names what the table shows (step 5), which nothing can do before the table
is read.

| Missing | Exit code | Standard error, one line |
|---|---|---|
| `--time-col` and `--no-time-order`, whether or not the other pair is given | 3 | `error: time_order_undeclared: <message>`. The message holds `--time-col` and `--no-time-order`; when the other pair is missing too, also `--group-col` and `--no-entities` |
| `--group-col` and `--no-entities` only | 3 | `error: entities_undeclared: <message>`. The message holds `--group-col` and `--no-entities` |

Nothing is written in either case. Like the function, the command line makes
this stop at step 5: a file that cannot be read, a target that is no column,
or any other error of steps 1 to 4 is reported first. `--help` shows the two
pairs; how it words that each is needed is open.

| Exit code | When |
|---|---|
| 0 | The run finished and both files were written. |
| 2 | The command line could not be parsed (argparse's own behaviour). |
| 3 | A named error (2.4). Standard error carries one line `error: <code>: <message>`, and nothing else: no traceback, and no warning of a library beside it. No file is written. |

Any other failure is a defect and exits with the interpreter's own non-zero code.

An argument the function refuses is refused the same way here. `--seed
4294967296` is parsed (it is a whole number), then refused by `profile()`:
exit 3, the one line `error: input_error: ...`, no traceback (D45).

The summary's wording and layout are open. What it shows is pinned (D39, D46):

- the headline's `score` and `baseline_score`, each as a number, and its
  `skill` as a number unless it is null;
- the interval on the score, `interval_low` and `interval_high`, and the
  interval on skill, `skill_low` and `skill_high`, each as a number; when
  there is no interval (`interval_method` is null), the text of
  `headline.interval_reason` in their place;
- `p_value` as a number, or, when it is null, the text of
  `headline.p_value_reason`;
- one line per warning, holding that warning's `code` and, when it has one,
  its `column`. Two warnings never share a line;
- **one line for what the headline rests on (step 12a; D78 point 1, D80,
  D81),** on every finished run. It begins with the words `rests on`; it
  holds `headline.rests_on_floor` as a number when that is not null; and it
  names each column of `headline.rests_on`, in the list's order, in quotes
  as Python's `repr` writes a text, each with its `skill_fall` as a number.
  When the list is empty it holds the word `none` in their place.
- **with three or more classes, one more line directly after the `headline:`
  line (D85 point 2, D88 point 2):** `per class: lowest <class> <value>,
  highest <class> <value>`, each class written as the summary writes a name
  (the class value as `task.classes` holds it, quoted when it is text:
  `'north'`, `3`, `True`), so that a space or a line break inside a class
  cannot blur or break the line, and each value being that class's ROC AUC
  against the rest (`headline.class_scores[].score`) written as the summary
  writes a score, the first in class order among equals. Nothing is added
  with two classes or in a regression.
- **when the chosen configuration is of a family the caller's `params` set
  (D110), one line that begins with `setting:`** and holds the name and the
  value of each of its parameters (`models[].params`), written as `--param`
  takes them, the family's name, and, when more than one setting of that
  family ran, how many. No such line otherwise.

**A value counts as shown when some number printed in the summary agrees with
it to four significant digits (D46):** the printed number, read as a decimal
number with its exponent if it has one (`9.371e-09`), is within 0.0005 × |value|
of the value in `profile.json`. The tolerance is relative, so it holds at any
scale: a squared error of 9.37e-09 printed as `0.0000` is not shown, and nor
is a p-value of 0.004975 printed as `0.0050`. A value of exactly zero is shown
by a printed number that is zero (`0`, `0.0000`). How the numbers are
formatted is open; four significant digits is the least, and more is allowed.

Until D46 the tolerance was 0.0005 × max(1, |value|), under which every value
below 0.0005 could print as zero. The rule above is the stricter of the two at
every value, so a summary that meets it meets the old one as well.

A null `skill`, `skill_low` or `skill_high` needs no number; the line of the
`skill_undefined` or the `no_skill_interval` warning covers it.

### 2.3 `ProfileResult`

| Member | Type | Equals |
|---|---|---|
| `headline` | a mapping (`dict`) | `profile.json["headline"]` |
| `rows` | DataFrame, columns `item`, `count` | `profile.json["rows"]` |
| `columns` | DataFrame, one row per input column | `profile.json["columns"]` |
| `models` | DataFrame, one row per configuration | `profile.json["models"]` |
| `warnings` | DataFrame, columns `code`, `column`, `message` | `profile.json["warnings"]` |
| `predictions` | DataFrame, columns `row`, `y_true`, `y_pred`; with three or more classes `row`, `y_true`, `p_0` to `p_{k-1}` (5.1; D88 point 2) | `predictions.csv` |
| `to_dict()` | a new `dict` each call | the whole of `profile.json` |
| `to_json(path)` | writes a file | the same content as `profile.json` |

"Equals" for a DataFrame means: `frame.to_dict(orient="records")`, with NaN,
`None`, `pd.NA` and `NaT` read as `null` and numpy scalars read as plain Python
values, is the JSON list. The cells of `models.params` are dicts and the cells
of `models.fold_scores` are lists.

Since D74 a record of `models` also holds `largest_row_share` and
`largest_row` (5.2), so `ProfileResult.models` has those two columns in every
run. Both are null throughout for a classification.

**The constructor is pinned (D57): `ProfileResult(document, predictions)`.**
`document` is a `dict` with the parts of `profile.json` (section 5.2), and
`predictions` a DataFrame with the columns of `predictions.csv`. It is how
`profile()` makes its result, and a test may call it. A result made from the
`to_dict()` and the `predictions` of another equals that other in every
member. **No result is ever made from a document that holds a float that is
infinite or not-a-number, in any part of it:** the constructor raises
`NonFiniteScoreError` ("Numbers that are not finite", rule 6). So such a number
cannot leave as a `null` from `task`, `columns`, `input`, `rows`, `meta` or
`warnings` any more than from the parts that hold the scores (the fourth
review, finding 4).

For a user there are two entry points: the function and the command line (D2).
For tests the contract also covers `predictable_professor.ProfileResult`,
`predictable_professor.errors`, and the two halves of the seam: `predictable_professor.extensions`
(2.6) and `predictable_professor.stages` (2.7); both are pinned and built with the
package (D26). Everything else is internal and may be reorganised.

### 2.4 Errors

Every named error is a subclass of `predictable_professor.errors.ProfileError`, which
subclasses `Exception`. Each class has a class attribute `code`, the text the
command line prints. The message says what was found and what the caller can do.

| Class | `code` | Raised when |
|---|---|---|
| `InputError` | `input_error` | An argument has an invalid value, a `seed` outside 0 to 4,294,967,295 among them (D45); `out_dir` cannot be used (2.1); `data` is neither a DataFrame nor a path; the file is missing, empty, not valid UTF-8 or not parseable as CSV; data rows have more fields than the header; `gap` above 0 without a time column; `time_col` equals `target`; `time_col` is `True`; `group_col` is neither a name, `None` nor `False`; `group_col` equals `target` or `time_col`; an invalid `roles` (2.1; D90); an invalid `models` or `max_iter` (2.1; D92); an invalid `folds` or `params` (2.1, 2.8; D108, D110), a parameter that the family does not have in the task the table turns out to be among them, which is raised after step 4. |
| `ColumnNotFoundError` | `column_not_found` | `target`, `time_col` or `group_col` is not a column, or a key of `roles` is not: the message holds every key of `roles` that is no column (D90). When several of them are no column, which the message names is open. |
| `DuplicateColumnsError` | `duplicate_columns` | Two columns have the same name (D22). A name that holds only white space is a name like any other: two header cells of one space each are two columns of the same name (D42). |
| `TargetConstantError` | `target_constant` | The target has fewer than two distinct values among the usable rows. |
| `TaskAmbiguousError` | `task_ambiguous` | `task="auto"` and the rule cannot decide (D4): since D88 a numeric target of 3 to 20 distinct values (step 4; D88 point 1). |
| `TaskUnsupportedError` | `task_unsupported` | A declared task the target does not support: regression on a non-numeric target. Until D88 classification with other than two distinct values was one too; it is honoured for any number of classes from two (step 4; D88 point 1). A complex-number target is not numeric (step 4; D48). Also, whatever task was asked for: a target that holds whole numbers too large for 64 bits (D50), and a target whose values cannot be compared for equality, such as lists, dictionaries or sets, so that its distinct values cannot be counted (D53). |
| `TimeColumnError` | `time_column_invalid` | The time column is not in an accepted form (D18). That includes a column of whole numbers too large for 64 bits (D50), a complex-number column, a datetime or ISO 8601 column holding a date that a nanosecond timestamp cannot hold, and a column of dates written `YYYYMMDD`, as numbers or as text, that also holds a value that is no date: the message names that value and the rows that hold it (step 3; D69, D72). |
| `TooFewRowsError` | `too_few_rows` | Fewer than 100 usable rows; fewer than 10 usable rows of a class, of any of the classes when there are three or more, nothing being dropped or merged for the caller (step 6; D88 point 3); under time order, too few distinct timestamps to form the holdout and six blocks (one block more than `folds`, when that is more than five: step 7, D111). |
| `FastProfileRowsError` | `fast_profile_too_few_rows` | Under `profile="fast"`, the row cap left rows out and the rows it kept are fewer than 100, or hold fewer than 10 of a class, **and the same call with `profile="full"` would get past that point and form its split** (step 6; D52, D53). The message names the cap and tells the caller to use `profile="full"`. When the full profile would stop too, this error is not raised: the error the full profile would raise is. It has a code of its own because no timestamp need be involved: it arises under the random scheme as well. |
| `FastProfileError` | `fast_profile_too_few_timestamps` | Under `profile="fast"` with a time column, the rows kept by the row cap cannot form the split (the most recent timestamp alone is over the cap, or the rows kept hold too few distinct timestamps for the holdout and six blocks), **and the same call with `profile="full"` would get past the split** (D20, D46). The message tells the caller to use `profile="full"`. When the full profile would stop there too, this error is not raised: the error the full profile would raise is, `too_few_rows` or `gap_too_large` (step 7). |
| `FastProfileGroupError` | `fast_profile_group_too_large` | Under `profile="fast"` with an entity column and no time column, when the row cap applies: one entity holds more rows than the cap, or the entities that each hold a quarter or more of the usable rows hold more than the cap together, **and the same call with `profile="full"` would get past its split** (step 6; D70, D72). The cap keeps whole entities and never leaves out one of a quarter or more of the rows, so it cannot be applied. The message names the cap and tells the caller to use `profile="full"`. When the full profile would stop too, this error is not raised: the error the full profile would raise is (`too_few_rows`, `too_few_groups`). It is the third code of the fast profile's family: the other two name something too few, and here the cap would have kept enough rows of another table. |
| `GapError` | `gap_too_large` | The gap leaves fewer than six training timestamps (one more than `folds`, when that is more than five: step 7, D111), or no training rows before a validation block. More folds make shorter blocks, so with more than five the message of this error, and that of `too_few_rows` under time order, says that fewer folds make longer ones. |
| `FeatureNameCollisionError` | `feature_name_collision` | Two feature columns would give the preprocessed matrix a column of the same name (step 5; D37). The message names every column involved. |
| `NoFeaturesError` | `no_features` | No column has the role feature after the leak screen, or already after step 5: then it is raised there, before the row cap and the split (D112). An error returns no column accounting, so the message carries it: the name of every excluded column and, for each, its reason as `columns[].reason` spells it (D39). |
| `RoleOverrideError` | `role_override_refused` | `roles` names a column `"feature"` and the rules of step 5 that are still asked for it exclude it: every value missing, a date type, text in a date form, numbers with separators, a constant, free text or an unsupported type (step 5, "The caller's override"; D90). The message names every such column, in file order, each as Python's `repr` writes a text, with its reason as `columns[].reason` spells it. Nothing is written. |
| `HoldoutCopiesError` | `holdout_copies_in_training` | With no time column and `duplicates` other than `"keep"`: more than 1% of the holdout rows, and at least 10 of them, have a copy among the training rows (step 8a; D49, D53). The message gives the count and the share, and says when each answer fits, in the fixed words of 5.4: `duplicates="keep"` first, then `duplicates="group"`, then removing the repeated rows (D62, D66). When a column was excluded as `datetime` (the caller having passed `time_col=False`), the message also names that column and `time_col`. With `duplicates="group"` it is raised only when the leak screen excluded a column after the rows that agree were put together, and then whenever a holdout row agrees with a training row in every feature that is left, whatever their targets and however few such rows there are (step 8a; D69, D72): the message names the excluded column or columns and tells the caller to remove them and run again. |
| `TimeOrderUndeclaredError` | `time_order_undeclared` | `time_col` is `None`: nothing was said about time order, whatever the table holds and whatever was said about entities (step 5; D63). The message names the two ways on: `time_col` (`--time-col`) with a column's name, or `time_col=False` (`--no-time-order`). It names every column that would be excluded with the reason `datetime`, when there is one. And when `group_col` is `None` too, the same message asks for that statement as well, in the words of the next row: one message tells the caller everything that is missing. |
| `EntitiesUndeclaredError` | `entities_undeclared` | Time order was stated (`time_col` is a name or `False`) and `group_col` is `None`: nothing was said about entities, whatever the table holds (step 5; D63). The message names the two ways on: `group_col` (`--group-col`) with a column's name, or `group_col=False` (`--no-entities`). Under a time column whose timestamps repeat, it says so. |
| `GroupColumnError` | `group_column_invalid` | The entity column cannot be used as it is (D57): it is empty in a row that has a target (and, under time order, a time value); it holds values that cannot be compared for equality (lists, dictionaries, sets); or, in a regression under time order, two rows of one entity have the same timestamp. |
| `TooFewGroupsError` | `too_few_groups` | With an entity column and no time column, or with `duplicates="group"` when rows agree in every feature: the rows split hold fewer than six units, or the holdout of step 7 leaves fewer than five for the folds (step 7; D57); with more than five `folds`, fewer than one more than that number, or fewer than that number for the folds (D111). |
| `OneClassError` | `one_class` | Classification with two classes, and the holdout or the training rows hold one class, or no fold can be scored. |
| `ClassMissingError` | `class_missing` | Classification with three or more classes, and the holdout or the training rows hold no row of some class, or no fold holds every class in its training and its validation rows (step 7; D88 point 3). The message says which side, names the first such class in class order and, where more than one is missing there, how many, and says what would run: the table without the rows of that class, or with them merged into another class (section 11). `stages.class_roc_auc` raises it too (2.7). |
| `AllModelsFailedError` | `all_models_failed` | Every configuration failed, during selection or after it was chosen (steps 9 and 10). The message carries each error text. |
| `NonFiniteScoreError` | `non_finite_score` | A number the result rests on is infinite or not-a-number (D44; section 3, "Numbers that are not finite"): a baseline's score on the holdout; a baseline's error, or a column's own, in the leak screen; the chosen configuration's score on the holdout; the headline skill; or, when the result is made, any number in any part of the output (2.3; D57). The message names the number and the likely cause. It is not raised for a configuration's prediction or fold score: that configuration is failed (step 9). |

An invalid argument is reported before anything is loaded. Beyond that, when a
table breaks several rules at once, which of the named errors is raised is open,
with four exceptions. A regression target too large for squared error stops with
`non_finite_score` and never with `all_models_failed` ("Numbers that are not
finite", rule 1). The rule on copies is judged before any model is fitted
(step 8a), so a table that breaks it stops with `holdout_copies_in_training`
and never with `all_models_failed`. **A statement that was not made is found
at step 5 (D63, D66):** after the invalid arguments, which are refused before
anything is loaded, and after every error of steps 1 to 4 (a file that cannot
be read, duplicate column names, a target, time or entity column that is no
column, fewer than 100 usable rows, an empty entity cell, a time column in no
accepted form, the three errors of the task), which are raised with a
statement unsaid as with both made; and before every error of a later step:
`role_override_refused` (D90), `feature_name_collision`, the errors of the
row cap and of the split,
`one_class`, `class_missing`, `no_features`, `non_finite_score`,
`holdout_copies_in_training`,
`all_models_failed`. So a table that would stop for copies stops first with
`time_order_undeclared`; once the caller has passed `time_col=False` and a
statement about entities, the copies error can follow, and its message names
any date column (D58). And with both statements unsaid the error is
`time_order_undeclared`, never `entities_undeclared`. **A table that step 5
leaves without a feature stops at step 5** (D112), after the refusal of an
override and before every error of the cap and of the split: with no feature
there is nothing to say which rows agree, and an error about the split would
hide the reason.

**No input ends in an error that is not named (D52).** Whatever type a column
has and whatever values it holds, in any role, `profile()` returns a result or
raises a subclass of `ProfileError`. A `TypeError`, an `OverflowError` or any
other exception of Python or of a library that reaches the caller is a defect.
Section 7, "The type matrix", lists the kinds of column and the values a test
tries.

### 2.5 Warning codes

A warning is a record `{code, column, message}` in `profile.json["warnings"]`
and a row of `ProfileResult.warnings`. `column` is a column name or `null`.
The wording of `message` is open. Warnings never go to the Python `warnings`
module only; they are always in the output.

| `code` | `column` | Raised when |
|---|---|---|
| `suspected_leak` | the column | One per column excluded by the leak rule (D11). For a column read by its levels (step 8: every categorical column, and a numeric column of few distinct values) and excluded by rule 2, the message also holds the fixed sentence of 5.4 that says to declare the column as `group_col` if it names the entity each row belongs to (D78 point 6). |
| `strong_single_column` | the column | At most one per column, for a column that the leak screen keeps as a feature and names (step 8; D30, D33). By rule 3: rule 2 did not exclude the column, and its single-column skill with every row scored is at least 0.90 (D74). Or, where that skill has a value and is below 0.90, by the second reading of the same tier, for a numeric column of a regression (D76): the target moves against the column's order in at most 10% of the comparisons between training rows of neighbouring distinct values, rows of equal value never being put in the target's order (D77 point 4), and it does not follow its own previous value as closely. A warning only under any reading: the column stays a feature. With three or more classes there is a third form, the class reading (D88 point 4): the column is not excluded and is not warned about by rule 3, and the better reader tells some class from the rest with a skill of 0.98 or more; the message names the column, that class (the highest such skill, the first in class order among equals), its skill and the skill over all classes (5.4). Never for a column whose single-column skill cannot be computed (D36). |
| `small_holdout` | `null` | Classification: fewer than 50 holdout rows of the rarer class; with three or more classes, of the rarest class, which the message names, the first in class order among equals (D85 point 3, D88). Regression: fewer than 50 holdout rows (D23). |
| `date_column_undeclared` | the column | One per column excluded as `datetime` when the caller passed `time_col=False` (D7, D58, D63): a column of a date type, text in a date form, or dates written as whole numbers, with or without a sentinel among them (step 5, rules 2, 2a and 4; D66, D69). It is the tool's doubt about the statement, and changes nothing else. A column of dates written as whole numbers that the caller's `roles` made a feature is still such a column to this warning: it gets exactly one, beside its `role_overridden` warning, and the message, which holds the same things, does not hold the word `excluded` (step 5, "The caller's override"; D91). Never under a time column, where every other date column is excluded without a word; and a run with nothing said does not finish. What its message holds is pinned (5.4; D69): the column's name, `time_col=False`, and the caveat of the scheme the run used, so that it never says "random" of a split of whole entities. |
| `autocorrelated_panel_target` | the target | Regression under time order with repeated timestamps, the caller passed `group_col=False`, and the lag-1 autocorrelation of the per-timestamp mean of the target over the training rows is above 0.5 (D10, D23, D63; section 10). It is the tool's doubt about the statement, and changes nothing else: since D63 this condition never stops a run. Its message names the baseline the run used, in the fixed passage of 5.4 (step 11; D74). With an entity column it does not arise. On a short panel it often does not fire (11, "Known limits"). |
| `no_previous_value` | `null` | Regression under time order with an entity column: exactly one when at least one holdout row belongs to an entity that has no row at least `gap + 1` timestamps earlier (step 11; D57). For those rows the previous-value baseline predicts the training mean; the count is `validation.n_holdout_without_previous`. |
| `same_features_grouped` | `null` | Exactly one, with `duplicates="group"` and no time column, when at least one row agrees with another in every feature column among the rows split (step 7; D57, D62). It says that the rows which agree were kept together, and what the headline then measures, in the fixed passage of 5.4 (D69); the count is `validation.n_rows_same_features`. Never when no two rows agree. Until D66 the code was `copies_grouped` and the count `n_rows_with_copies`; neither name is written any more, since a copy, at step 8a, agrees in the target too. |
| `large_group_kept_in_training` | `null` | Under the grouped scheme: one for each unit that holds a quarter or more of the rows it is drawn among and is among the training rows (step 7; D66). The rows it is drawn among are all the rows split for regression, and for classification the rows of the units of its class. Such a unit is never held out while smaller ones can fill a quarter, so the headline does not test it. The message gives the unit's rows and its share, and holds the fixed text of 5.4. |
| `large_group_is_holdout` | `null` | Under the grouped scheme: one for each unit that holds a quarter or more of the rows it is drawn among and is the holdout: the units smaller than a quarter do not together hold a quarter, so that unit alone is held out (step 7; D66). At most one for regression and one for each class. The message gives the unit's rows and its share, and holds the fixed text of 5.4. |
| `model_failed` | `null` | One per configuration with status `failed`, whether it failed during selection or after it was chosen (D38), and whether it raised, predicted a value that is not finite or scored a fold with a number that is not finite (D44). |
| `values_coerced` | the column | One per numeric column in which text cells were turned into missing (D22). |
| `numeric_with_separators` | the column | One per column excluded with the reason `numeric_with_separators` (step 5, rule 4a; D28, D34). It has this one form: a column that is kept never carries it. |
| `whole_number_regression_target` | the target | `task="auto"` picked regression and every target value is a whole number (D21). Its message ends "declare task='classification' if its values are classes."; until D88 it ended "declare task='classification' only if it has two values" (D88 point 1). |
| `blank_header` | pandas' name for it | One per CSV column whose header cell is blank, which means empty (D22). A cell that holds white space is a name, and gets no warning (D42). |
| `infinite_values` | the column | One per numeric feature, and per numeric column the caller excluded that would have been a feature (reason `excluded_by_caller`: D90), holding infinite values, or finite values too large for the tree models: a magnitude above 3.4028234663852886e+38 (step 5; D48). Both are read as missing and counted in `n_infinite`. |
| `duplicate_rows` | `null` | The loaded table holds exact duplicate rows. They are kept. This warning is about the table as loaded, every column of it; whether the run may go ahead is decided by step 8a, on the split, and has the code below. |
| `holdout_copies_kept` | `null` | Exactly one, with no time column and `duplicates="keep"`, when the rule of step 8a is met: more than 1% of the holdout rows, and at least 10 of them, have a copy among the training rows (D49, D53). It tells the caller that the headline may be inflated; the count and the share are in `validation`. Never otherwise: not below the rule, where the count is reported in `validation` and nothing more is said, not with `duplicates="error"` or `"group"`, and not under time order. |
| `unsupported_type` | the column | One per column excluded with the reason `unsupported_type` (step 5, rule 7; D51), a column of whole numbers too large for 64 bits among them (D50). So that no column a caller meant as a feature is left out without a word: the code shows in the console summary like any other. |
| `fold_not_scored` | `null` | Classification, and a fold's training or validation rows hold one class; with three or more classes, a fold whose training or validation rows lack a class, and the message says "its training or validation rows lack a class" (step 7; D88 point 3). **One record for each fold that is not scored (D72):** their number equals the number of `validation.folds[]` whose `scored` is false. **With another number of folds than five (D111),** the same is said of the leak screen's own five folds: one more record for each of those that is not read, whose message holds the words `leak screen`, and which the count above leaves out. |
| `no_interval` | `null` | No interval could be computed on the score; `headline.interval_reason` says why. |
| `skill_undefined` | `null` | Regression. Exactly one when `headline.skill` is null, because the headline baseline's squared error on the holdout is exactly zero (D36). Never otherwise: it is the code for a headline skill that has no value, and for nothing else (D42). The message states the reason. |
| `no_skill_interval` | `null` | Regression. Exactly one when `headline.skill` is a number and `skill_low` and `skill_high` are null although the score has its interval (`interval_method` is not null): skill could be computed in fewer than half of the resamples (step 12; D42). Never otherwise: not when `headline.skill` is null, which `skill_undefined` covers, and not when there is no interval at all, which `no_interval` covers. The message states the reason. |
| `interval_approximate` | `null` | Exactly one whenever `headline.interval_method` is `bootstrap_blocks` (D27): that interval tends to be too narrow (10.3). Never under the random scheme, and never when there is no interval. It does not depend on how long the holdout is or how correlated the errors are, which the tool cannot know (D33). |
| `selection_not_made` | `null` | Exactly one, under the grouped scheme, when some fold has fewer than 50 training rows and fewer training rows than validation rows (step 9; D74). No choice between configurations is made on such folds: every fold is scored and reported, and the configurations are ranked in configuration order. Never under the random or the time-ordered scheme, and never when no fold is so. What its message holds is in section 11. |
| `largest_row_dominates` | `null` | Regression only. One for each of these four statements that is above 0.5 (step 11; D74): the share of the chosen configuration's squared error on the holdout that its largest row carries (`headline.largest_row_share`); the same for the headline baseline (`headline.baseline_largest_row_share`); the share that the largest row carries of a configuration's squared error over the selection folds, for at least one configuration (`models[].largest_row_share`), one record however many configurations; and the same for the headline baseline over the selection folds (`cv.baseline_largest_row_share`). So none to four records, and their number follows from those keys (5.3). It is a statement about the result: no number is changed and no row is left out for it. Each message names its row or rows by number (11). |
| `near_perfect_headline` | `null` | Exactly one when `headline.skill` is 0.98 or more (step 12a; D77 point 2): the level at which one column alone is excluded as a suspected leak. In both tasks, with any number of classes (D88), and under every scheme. Its message names each column of `headline.rests_on` and asks whether each is known before the outcome; when the list is empty it says that no column's fall reaches the floor. Never otherwise, and never when `skill` is null. It changes nothing: no column is excluded for it. A legitimately easy table carries it too (D77, "Consequence"). |
| `shuffled_score_not_computed` | the column | One for each feature whose statement could not be made: the chosen configuration raised, or predicted a value that is not finite, when it scored the holdout with that feature's holdout values shuffled (step 12a; D78 point 7). The three keys of its record are null (5.2) and the run goes on. Never otherwise. |
| `holdout_far_above_quarter` | `null` | Exactly one, under time order, when the holdout holds half of the rows split or more: the training, gap and holdout rows (step 7; D77 point 6, D78 point 7). Whole timestamps made it far more than a quarter. The message holds the holdout rows and the rows split, and the fixed passage of 5.4. Never under the random or the grouped scheme, where `large_group_is_holdout` says the like of one unit. |
| `extreme_value` | the column | One for each distinct value that lies far outside all the other values of its column: in a numeric feature that reaches the models, and in the target of a regression (step 11; D74, D76). The value is used as it is: no number is changed, no column is excluded and no row is dropped for it. The message holds the value and the number of rows that hold it, in the form section 11 pins. Never for a categorical column, an excluded column, the time column, the entity column or the target of a classification. |
| `role_overridden` | the column | Exactly one for each column that `roles` names `"feature"` and that rule 2a, 6a or 8b of step 5 would have excluded had it been asked: the override changed the outcome (step 5, "The caller's override"; D90). The message holds the reason the rule would have given, `datetime` or `id_like`, and the word `roles`. Never for a column the rules make a feature anyway, and never for one named `"excluded"`. |
| `leak_screen_overridden` | the column | Exactly one for each column that `roles` names `"feature"` and that rule 1 or rule 2 of the leak screen would have excluded (step 8; D90). The column stays a feature and `columns[].leak_rule` holds the rule. The message holds the rule's name, `missing_by_class` or `predicts_target`, and the word `roles`. Such a column gets no `suspected_leak` and no `strong_single_column` warning. |
| `copies_rule_bypassed` | `null` | Exactly one, when a column the caller forced in against rule 2a, 6a or 8b has hidden copies from the rule of step 8a (step 5, "A column forced in can hide copies"; D91): there is no time column; at least one feature is named by a `role_overridden` warning and at least one is not; the holdout rows that have a copy among the training rows, counted in the target and in every feature that no `role_overridden` warning names, number more than 1% of the holdout rows and at least 10; and the count of step 8a itself does not meet that rule. Under every value of `duplicates`. The message holds that count as a whole number in digits, the name of every such column as `repr` writes it, in file order, and the word `duplicates`. It changes no number and stops nothing: the headline of such a run is in part or in whole recall of rows the model has seen (11). Never otherwise. |
| `default_family_left_out` | `null` | Exactly one, when the caller passed `models` and at least one family of the profile's default set is not among the families it names (D92). The message holds the name of every default family left out, in the fixed order of 4.1, and the word `models`. The headline of such a run measures fewer kinds of model than the tool's default, and a low score from it says less. Never when `models` is `None`; never when every default family of the profile is named, with or without others; never under the seam. |
| `not_converged` | `null` | Exactly one, when at least one fit of at least one configuration ended because it reached `max_iter` without converging: any of its cross-validation fits, the final fit of the chosen configuration, or a fit of the fallback of D38 (step 9; D75, D92). The message holds the name of every such configuration, in the order of the models table, the cap as a whole number in digits, and the word `max_iter`. It changes nothing else: the fit's result is used as it is. **For the logistic regression the test is scikit-learn's own:** a `linear` configuration is named exactly when scikit-learn raised a `ConvergenceWarning` in one of its fits; its solver can also give up below the cap, when its line search fails, and that fit is named too, since nothing else would say it. **For the network the test is the tool's own count** (4.1; D93): a fit that made `max_iter` passes and that patience had not ended. **For the lasso, and for a ridge regression whose solver goes step by step, it is scikit-learn's own again; for the svm** it is whether libsvm ended at that family's own `max_iter`, ten million steps unless the caller's `params` say otherwise, and the message then says that the cap is the svm's own (4.1.2, 4.1.3; D109). The tool takes the warning from there, and **no `ConvergenceWarning` reaches the caller's Python `warnings` from any built-in fit.** At the default cap this is new on an old run: a table on which a logistic fit does not converge in 1,000 iterations finished in silence before D92 and carries this warning now. Never for `tree`, `forest`, `boosting` or a ridge regression solved directly, which have no cap; never for a family supplied through the seam. |

| `svm_rows_drawn` | `null` | Exactly one, when at least one fit of the `svm` family used fewer rows than it was handed: a draw of at most its `max_rows` (4.1.3; D109). The message holds the rows of the largest fit that drew some, the most rows such a fit used, both as whole numbers in digits, and the word `max_rows`. It changes nothing: the machine is scored on the same rows as every other model. Never when every fit used every row, and never for another family. |

### 2.6 Seam for tests (D26)

A test must be able to prove which rows every fitted step received. The seam is
a context manager:

```python
from predictable_professor import extensions

with extensions.use(families=[...], steps=[...]):
    result = predictable_professor.profile(...)
```

- `families`, when not `None`, **replaces** the profile's model families for
  the duration of the block, under either profile, and whatever the caller's
  `models` holds (D92): `models` is still validated, `input.models` holds the
  seam's family names in their order, and neither `default_family_left_out`
  nor `not_converged` is raised for them. The caller's `folds` applies to them
  as to any family; `params` is still validated and applies to none of them
  (D108). It is a list of mappings
  `{"name": str, "grid": [params, ...], "make": callable}`. List order is the
  tie-break order; `grid[0]` is the family's default. Configurations are named
  `<name>-<index>`. `make(task, params, seed, n_jobs)` returns a new unfitted
  estimator with `fit(X, y)` and, for classification, `predict_proba(X)`
  returning one column for each class in class order (with two classes,
  column 1 is the positive class), or for regression `predict(X)`. What a
  model hands back is read as one finite number for each row and class:
  `predict_proba` must return an array of shape (rows, 2) with two classes,
  and (rows, *k*) with *k* classes, column *i* being the probability of class
  code *i* (D88 point 2); its rows need not sum to one. `predict` returns the
  rows' values in any shape that holds exactly that many (a column of n values
  is n values). Anything else, a value that is not finite among them or a
  `predict_proba` of fewer or more columns than classes, fails the
  configuration exactly as an exception from `fit` or from the prediction
  would (step 9). For the built-in scikit-learn models column *i* is the one
  whose entry of `classes_` is *i*; since every fit is on rows that hold
  every class (step 7), `classes_` is 0 to *k*−1.
- `steps`, when not `None`, is a list of zero-argument callables. Each returns
  a new object with `fit(X, y)` and `transform(X)`. The steps run first in the
  preprocessing chain, in list order, before the built-in imputation, encoding
  and scaling. `transform` must return a DataFrame with the same index and
  columns.
- A fresh step object and a fresh estimator are made for **every fit**: once
  per scored fold per configuration for estimators, and once more for each
  configuration tried after selection (step 10: one, unless a chosen
  configuration fails); once per scored fold and once for the final fit for
  steps.
- Every `X` handed to a step or to a seam-supplied estimator is a pandas
  DataFrame whose **index is the rows' zero-based positions in the loaded
  source** (the same numbers as `predictions.row`). `y` is a Series with the
  same index: 0 and 1 for classification with two classes (1 is the positive
  class), the class codes 0 to *k*−1 in the sorted order of `task.classes`
  with *k* classes (step 4; D88 point 2), floats for regression. A step
  receives the feature columns as loaded and typed: numeric
  columns as floats with NaN for missing (an infinite cell and one too large
  for the tree models are missing: step 5; D48); categorical columns as text, each
  cell its level, which is the text without the white space round it (step 5;
  D42), with `"(missing)"` for missing. So a step never sees `red ` or ` red`,
  only `red`. A column of generic objects that holds only numbers is a numeric
  column like any other here: floats (step 1a; D51). An estimator receives the
  fully preprocessed matrix, in which a level's column is named by that same
  stripped text (`colour=red`).
- **The rows of a fit come in a pinned order (D74 point 4).** Under time order
  they are in time order, the rows of one timestamp in file order; otherwise
  they are in file order, so that the index increases. That is the order of
  the rows of `X` and `y` in every `fit`, of a step and of an estimator, and
  of the frame a step transforms into the matrix of that fit: in the folds of
  step 9 and in the final fit of step 10 alike. Until D74 the order was open,
  and a forest, which draws its rows by position, gave other fold scores
  under time order in two builds that were both correct (step 9). The order
  of the rows handed over only to be predicted (a fold's validation rows, the
  holdout rows) is not pinned: no number depends on it (section 11).
- The estimator's `fit` is called inside the tool's thread limits, so
  `threadpoolctl.threadpool_info()` called there reports them.
- When the block ends the previous state is restored, including after an
  exception. Blocks may be nested.

With this a recording fake proves: no `fit` of any kind ever receives a holdout
row; inside each fold no `fit` receives a row of that fold's validation block;
holdout rows are handed to one configuration at a time, in the order of step
9, and to none once one has predicted them, so that when nothing fails after
selection the chosen configuration alone ever receives one (step 11); linear
algebra is on one thread.

The fake sees the steps and the models it supplies. It does not see inside the
tool's own preprocessing or its leak screen, so those are proved by effect.
The built-in imputation, scaling and encoding: the matrix handed to a
seam-supplied estimator's `fit` is compared, value for value and column for
column, between two runs on tables that differ only in rows the fit must not
have seen. The leak screen: crafted columns that only a screen fed holdout
rows would flag. Section 8 lists the faults these catch.

### 2.7 Step functions (D26)

The data-handling steps are built and verified before any model exists, so each
is also callable on its own through one module, `predictable_professor.stages`. It is a
thin facade: where the code lives is open, the names and behaviour below are
pinned, and `profile()` must use the same code (a test may compare the two).
Section 3 defines what each step does; this table defines only the call.

| Call | Returns | Raises |
|---|---|---|
| `load_table(data)` | `(frame, info)`. `frame` is the loaded table (step 1, section 6) with a default index 0..n−1, the rows' source positions, and string column names. `info` is `{"kind", "source", "warnings"}` as in `input.kind`, `input.source` and a list of warning records (only `blank_header` arises here). | `InputError`, `DuplicateColumnsError` |
| `usable_rows(frame, target, time_col=None)` | Step 2 as a count: `{"usable", "dropped_missing_target", "dropped_missing_time"}`. `usable` is an array of the positions of the usable rows in increasing order; the two counts and its length add up to the rows of `frame`. A missing target is a missing cell, an infinite number, or a text cell that holds only white space (step 2; D48). A missing time value is a missing cell (or an infinite number); the time column's form is not checked here. | `ColumnNotFoundError` |
| `column_roles(frame, target, time_col=None, group_col=None, roles=None)` | A DataFrame with the fourteen columns of `profile.json["columns"]` (5.2), one row per column of `frame` in order, as decided by step 5 alone: `leak_rule`, `shuffled_score`, `shuffled_skill` and `skill_fall` are null and `n_imputed` is 0 throughout, since the leak screen, imputation and the statement of step 12a come later. Usable rows are those with a target and, when `time_col` is given, a time value. `group_col`, when it names a column, gives that column the role `group` (D57). It returns no warnings and never stops for a statement that was not made: the warnings of step 5 (`values_coerced`, `infinite_values`, `numeric_with_separators`, `unsupported_type`) and the errors `time_order_undeclared` and `entities_undeclared` are raised by `profile()` and by the command line, and by no step function (D63). `time_col=None` here means only that no column has the role `time`. `roles` is the argument of 2.1 and is applied as step 5 applies it (D90): the records are those after the override, with no `role_overridden` warning returned. | `ColumnNotFoundError`; `InputError` for an invalid `roles`; `RoleOverrideError` for a refused override |
| `decide_task(values, task="auto")` | `{"type", "decided_by", "n_distinct", "classes", "positive_class", "warnings"}` for the target values given. They are read as step 4 reads them: a text value without the white space round it (D46); missing ones are ignored, a text value of only white space among them (D48). `warnings` is a list of warning codes: `["whole_number_regression_target"]` or `[]`. With three or more classes `type` is `"classification"` and `positive_class` is `None` (D88 point 1). | `TargetConstantError`, `TaskAmbiguousError`, `TaskUnsupportedError`, `InputError` |
| `read_time(values)` | `(keys, form)`. `keys` is a numpy array, one per value, that sorts in time order: `datetime64[ns]` with `NaT` for a missing value under the `datetime` and `iso8601` forms (in UTC if the values carried a zone), `float64` with NaN for a missing or infinite value under the `numeric` form. One exception under the `numeric` form (D50, D53): for whole numbers held exactly (step 3) of which at least one has a magnitude above 2⁵³, `keys` are exact 64-bit integers, of type `int64`, or `uint64` when the values came in an unsigned type, each equal to its value; as floats two of them could become one key. What `keys` holds for such a column that also has a missing value is open: a caller passes `split_time` the keys of usable rows only. Text of eight digits in which every value reads as a calendar date, `YYYYMMDD` (step 3; D66), gives the form `numeric` and `float64` keys equal to those numbers. A column of such dates, numbers or text, that also holds a value that is no date is not ordered: it raises (step 3; D69). `form` is as in `validation.time_form`. | `TimeColumnError` |
| `split_random(n_rows, classes=None, seed=0, groups=None, n_folds=5)` | `{"training", "holdout", "folds"}`: arrays of positions in 0..`n_rows`−1, each in increasing order; `folds` is a list of `n_folds` `{"training", "validation"}`, and `training` and `holdout` do not depend on `n_folds` (D111). `classes`, when given, is an array of `n_rows` labels with two or more distinct values and makes the split stratified on any number of classes (step 7; D88; until D88 two distinct values); text labels are compared without the white space round them, so `yes` and `yes ` are one label and the split is the one their stripped forms give (D46). `seed` is in the range of 2.1. `groups`, when given, holds one value for each row, none of them empty, read as an entity column is (step 5): the rows of one value stay together, on one side of the holdout and in the validation part of one fold, by the rule of step 7 for whole entities (D57, D64). The split depends on which rows share a value and on nothing else about the values: renaming them changes nothing. With `groups=None` the result is what it was before `groups` existed. | `InputError` for a seed outside 0 to 4,294,967,295 (D45); with `groups`: `GroupColumnError` for an empty value or a number of values other than `n_rows`, `TooFewGroupsError` (step 7) |
| `split_time(keys, gap=0, n_folds=5)` | `{"training", "gap", "holdout", "folds"}`: arrays of positions into `keys`, each in increasing order; `folds` is a list of `n_folds` `{"training", "gap", "validation"}`, fold *k* validating on block *k*+1 of `n_folds` + 1. `training`, `gap` and `holdout` do not depend on `n_folds` (D111). `keys` is as returned by `read_time`, in any order, with no missing value. | `TooFewRowsError`, `GapError` |
| `roc_auc(y, score)` | ROC AUC of `score` for labels `y` of 0 and 1 (1 is positive); ties share their average rank. | `OneClassError` |
| `class_roc_auc(y, proba)` | For class codes `y` of 0 to *k*−1 and `proba` of shape (n, *k*), *k* ≥ 2: the list of *k* class values, in class order, the value of class *c* being the ROC AUC of column *c* of `proba` against "the row is of class *c*", ties sharing their average rank, exactly as `roc_auc` (D88 point 2). | `ClassMissingError` when some class 0 to *k*−1 has no row in `y`, or one class holds every row |
| `roc_auc_ovr(y, proba)` | `float(numpy.mean(class_roc_auc(y, proba)))`: the mean of the class values, each class counting equally (D85 point 1, D88 point 2). | as `class_roc_auc` |
| `mse(y, pred)` | Mean squared error. | |
| `skill(metric, score, baseline_score)` | For `"roc_auc"` and `"roc_auc_ovr"` (D88): (score − baseline) ÷ (1 − baseline), which is 2 × AUC − 1 at the baseline 0.5. For `"mse"`: 1 − score ÷ baseline; and `None`, not an error, when `baseline_score` is 0, where skill has no value (D36). | `ValueError` for any other metric |
| `previous_value(y, keys, gap=0, groups=None)` | An array aligned with `y`. Without `groups`: for each row the mean of `y` over the rows at the timestamp `gap + 1` distinct timestamps earlier, the timestamps being the distinct values of `keys` in order; NaN for a row at one of the first `gap + 1` timestamps (step 11; D74). Where every timestamp holds one row that is the target of the row `gap + 1` timestamps earlier, exactly, as it was before D74; where timestamps repeat, every row of one timestamp gets the same value. With `groups`, one value for each row: the target of the latest row **of the same group** that lies at least `gap + 1` distinct timestamps earlier, the timestamps being those of all the rows given, whatever their group; NaN where the group has no such row (step 11; D57). | Without `groups`: nothing for repeated `keys`, which were a `ValueError` until D74. With `groups`: `ValueError` if a value of `groups` is empty or two rows of one group share a timestamp |
| `Preprocessor(kinds)` | The built-in preprocessing of step 8 for one fit. `kinds` maps a column name to `"numeric"` or `"categorical"`. `fit(frame)` learns from the rows given and returns the object. `transform(frame)` returns a DataFrame with the same index: one column per numeric column, under its own name, then for each categorical column one column per kept level named `<column>=<level>`, levels in sorted order, holding 0.0 and 1.0. A missing categorical cell is the level `(missing)`. A numeric cell that is infinite, or too large for the tree models (step 5), is a missing cell to it, in `fit` and in `transform` alike, so every statistic it learns and every value it returns is finite (D48). No two columns of the result ever share a name (D37). | `FeatureNameCollisionError` from `fit`, when two of the names it would give are the same, judged on the levels it keeps from the rows given |

The step functions take what they are given (D63): none of them asks for a
statement. The rule that both are made is for `profile()` and the command line.

`split_time` raises `TooFewRowsError` when there are too few timestamps;
`profile()` turns that into `FastProfileError` when the fast profile's row cap
was what left too few and the full profile would get past the split (D20,
D46; step 7).

Every function of this table that is handed a column reads it as `profile()`
does. In particular a column of generic objects that holds only numbers is read
as numbers (step 1a; D51): by `usable_rows`, `column_roles`, `decide_task` and
`read_time` alike. `column_roles` reports the type the column came with, as
`columns[].dtype` does. `split_time` and `previous_value` take the integer keys
of `read_time` as they take its float keys, and never turn them into floats.

How `profile()` uses the two split functions is pinned, so that a test can
predict a run's rows. Take the usable rows that remain after the row cap, in
file order, and call them 0 to *n*−1. Under the random scheme the run's holdout
rows and folds are `split_random(n, classes, seed)` applied to them, `classes`
being their target values, as step 4 reads them, for classification with any
number of classes and `None` for regression. Under
the time-ordered scheme they are `split_time(keys, gap)`, `keys` being those
rows' keys from `read_time`, with or without an entity column. Under the
grouped scheme (step 7) they are `split_random(n, classes, seed, groups)`,
`groups` holding for each of those rows the value of its entity column; under
`duplicates="group"` it holds instead a label for the set the row belongs to,
two rows having one label when they agree in every feature column (D62) or are
of one entity, directly or through other rows. What the labels are does not matter. For the
grouped scheme the properties of step 7 are pinned and the row numbers are
not: a test may compare `profile()` with `split_random`, and may not expect
particular rows. With the caller's `folds` other than five the holdout rows are
those calls', and the selection folds are those of the same calls with
`n_folds=folds` (D111).

### 2.8 The caller's parameters and folds (D108, D110, D111)

```python
predictable_professor.profile(table, "churned", time_col=False, group_col=False,
                    models=["forest", "svm"], folds=10,
                    params={"forest": {"n_estimators": [200, 500], "max_depth": None},
                            "svm": {"C": {"min": 0.1, "max": 100, "times": 10}}})
```

**What `params` may hold.** Each key is a family that runs, and each value a
mapping from the name of one of its parameters (4.1.1) to

- **one value;**
- **several,** as a list (a tuple, a `range` or an array of one dimension
  too, except for a parameter whose value is itself a list, below);
- **a range:** `{"min": a, "max": b, "step": s}`, the numbers a, a + s,
  a + 2s, … that are not above b, or `{"min": a, "max": b, "times": t}`, the
  numbers a, a·t, a·t², … that are not above b.

The range's values are exact decimals: 0.1 to 0.5 by 0.1 is 0.1, 0.2, 0.3,
0.4, 0.5, and not 0.30000000000000004, since each number is read as the
decimal it is written as, whatever precision the caller's own program has set
for Python's `decimal`. **b is one of them when a whole number of steps
fits;** by `times` a product is rounded to twelve significant digits, a half
going to the even digit, and one within a billionth of b counts as b. When a,
b and the step (or the factor) are all whole numbers (of type `int`), so are
the values, and each is exact.

**Every combination runs (D108).** A family the caller sets at least one
parameter of runs each combination of the values given, and none of its usual
settings; a parameter that is not set has the tool's default (4.1.1). The
combinations are laid out with the parameters in the fixed order of 4.1.1,
whatever order the caller's mapping has them in, the first parameter changing
slowest, each parameter's values in the order given: that is the order of the
models table, and the tie-break order. A value given twice, equal and of one
type once read, runs once. Every other family that runs has its usual
settings (4.1). `models[].params` holds exactly the parameters the caller
set, and for a usual setting what it always held.

**How a value is read.** A parameter says what it takes: whole numbers within
bounds, numbers within bounds, words, true or false, none, or a list (4.1.1).
A bool is never a number. A number must be finite, and one beyond the reach of
a 64-bit float (10 ** 400) is read as one that is not. Where a parameter takes
whole numbers alone a float that is whole is read as one (100.0 is 100).
**Where it takes both a count and a share of the rows or columns, the type
tells them apart:** a whole number (1) is a count and stays one, and a float
(1.0) is a share. Where it takes numbers alone a whole number is read as a
float (`C` 1 is 1.0). A word counts by its case. A parameter whose value is
itself a list (`hidden_layer_sizes`) takes one number, a text such as
`"64x32"`, a tuple, or a list or an array inside the list of values; a bare
list is several values, as for every parameter.

**What is refused.** An `InputError` before anything is loaded:

- a `params` that is neither `None` nor a mapping; a family's value that is
  not a mapping;
- a key that is no family (the case counting), and **a family that does not
  run**, also one with an empty mapping: it is not among the caller's
  `models`, or not in the profile's default set when none were named. The
  message names the family and `models` (D110);
- a name that the family has in neither task; the message lists the names it
  has. The tool's own (`random_state`, `n_jobs`, a family's iteration cap
  where the run's `max_iter` is it) are such names;
- a value the parameter takes in neither task; an empty list; more than 200
  values for one parameter;
- a range with other keys than those above, or a part that is not a finite
  number; `min` above `max`; a `step` not above 0; `times` not above 1, or
  with a `min` not above 0; and a range for a parameter that takes no numbers
  or a list;
- **more than 1,000 settings** over all the families the caller set.

Whatever a caller puts at any level of `params`, the call goes on or ends in
this error, and never in one without a name. Of a `range` object no more
numbers are looked at than it takes to refuse it.

When `task` is `"auto"` and only one of the two tasks can take what was
given (`C` is a name of the logistic regression, `alpha` of the ridge), the
run goes on; when step 4 then decides the other task, the same `InputError`
is raised right after it: after every error of steps 1 to 4 and before every
later one. When `task` is declared, it is raised before anything is loaded.

**A combination that scikit-learn itself refuses** (the solver `lbfgs` with
an `l1_ratio` above 0) is a configuration that fails (step 9): it is in the
models table with its error, named by `model_failed`, and the rest run.

**`folds` (D111).** The training rows are cut into so many selection folds,
in the way of step 7 for the scheme, and steps 9 and 12a read those. **The
number moves nothing else.** The holdout is the same rows, so two runs of one
table with different `folds` are scored on the same rows. The leak screen
reads the five folds of step 7 whatever `folds` is, so that a column is not
excluded with one number and kept with another. More folds mean more rows to
train on in each (under time order fewer in the first ones: they train on one
block of *n* + 1, two, and so on), more fits and, with a small class, folds that
cannot be scored (`fold_not_scored`).

**The headline stays what it was (D108).** However many settings the caller
asks for, the folds choose among them, on the training rows, and the chosen
one alone is scored on the holdout, once (steps 9 to 11). Trying many settings
in one call is what the folds are for; trying them in many calls and keeping
the best headline is choosing on the holdout (11).

**`predictable_professor.model_params(ahead=False)`** returns the catalogue of 4.1.1 as
a DataFrame with the columns `family`, `task` (`classification`,
`regression`, or `any` where one row is right for both), `param`, `default`,
`takes` and `what`, all text, in the fixed order; with `ahead=True` that of
`forecast()` (13.11). Its wording is open.

---

## 3. Methodology, in the order it happens

Every numbered step below is in the order of the brief. **From step 8 on, every
fitted step sees training rows only.** A reader should be able to decide from
this section alone whether an implementation leaks.

**1. Load the table (D3, D22); count the rows.** Section 6 gives the loading
rules. `loaded` is the number of rows of the table: for a CSV, the data lines,
not counting blank lines. A blank line is one that is empty or holds only
spaces and tabs (section 6).

**1a. Read number columns of generic objects as numbers (D51).** A database
driver returns a column of numbers as Python objects: `decimal.Decimal`,
`True`/`False` with `None`, whole numbers with `None`. pandas gives such a
column the type `object`. Until D51 it was excluded as `unsupported_type` with
nothing said; on the third review's table that cost the run its signal (skill
−0.011, against 0.779 with the same values in typed columns). Now, before any
other step, each `object` column is looked at once, over all its loaded rows,
and read by what its non-missing cells are:

| Every non-missing cell is | The column is read as |
|---|---|
| a boolean (`bool`, `numpy.bool_`) | a boolean column |
| a whole number held exactly: a Python or numpy integer, or a `Decimal` with no fractional part (`Decimal("7")`, `Decimal("1E+3")`), and all of them fit in 64 bits (all within −2⁶³ to 2⁶³−1, or all within 0 to 2⁶⁴−1) | a whole-number column, every value exact |
| a whole number held exactly, as above, and they do **not** all fit in 64 bits | **whole numbers too large for 64 bits** (D50): not a number column; see below |
| a number: a whole number as above, a float (`float`, `numpy.floating`) or any `Decimal`, with at least one that is not a whole number held exactly | a column of 64-bit floats, each value converted with `float()`; a value beyond the largest double becomes infinite, with its sign |
| anything else, **including a boolean beside a number** (`True` and `3`), text beside a number, a complex number | left as it is: steps 3, 4 and 5 treat it as they treat any object column |

- **Each column is read once, here, and every later step goes by that reading
  (D57; the fourth review, finding 1).** The table above is applied to all of
  the column's loaded rows, whichever rows step 2 will drop. A cell that
  decides what the column is counts wherever its row ends up: a text cell
  among whole numbers, or a whole number too large for 64 bits, in a row that
  has no target or no time value changes the column exactly as it would in a
  usable row. So the run ends in the same named error either way, and never in
  a result that silently left the cell out. Five tables, each a test:

  | The column | The odd cell | Its row | The run ends in |
  |---|---|---|---|
  | an object target of whole numbers | a text cell | has no time value | what the same cell gives in a usable row: the column is text beside numbers, so not numeric, and under `task="auto"` with three or more values it is a classification by the rule (D88 point 1); the class floor of step 6 is then judged on the usable rows, so the text cell's own class counts only where its row is usable. Until D88 both ended in `task_ambiguous` |
  | an object target of whole numbers | a whole number too large for 64 bits | has no time value | `task_unsupported` (step 4) |
  | an object time column of whole numbers | a text cell | has no target | `time_column_invalid` (step 3), as in a usable row |
  | a time column of Python integers | one too large for 64 bits | has no target | `time_column_invalid` |
  | an `int64` time column | its one value above 2⁵³ | has no target | a result, with exact integer keys: `train_end`, `holdout_start` and `holdout_end` are written as whole numbers (step 3 judges this over the loaded values) |

- **An empty cell stays empty.** `None`, NaN, `pd.NA`, `NaT`, and a `Decimal`
  not-a-number of either kind (`Decimal("NaN")`, `Decimal("sNaN")`) are
  missing cells, and are not looked at to decide the column. pandas itself
  raises on a signalling not-a-number, so the tool must not hand one to it.
- The column is then **the same as a typed column holding those values**, in
  every role and in every step: as a feature (step 5, rule 3), as the target
  (step 4), as the time column (step 3), in `stages` (2.7), and in what a
  seam-supplied step receives (2.6). A table read straight from a database
  gives the result its typed twin gives, number for number.
- **The output reports the type the column came with:** `columns[].dtype` and
  `task.target_dtype` say `object`. The values of the target are written as
  they are read: `y_true` and `task.classes` hold numbers or booleans.
- A `Decimal` infinity becomes an infinite float, and is then what an infinite
  float is in that role: a missing cell that `n_infinite` counts, a missing
  target, a missing time value.
- **Whole numbers too large for 64 bits** arise from a DataFrame and from a CSV
  file alike: pandas loads a CSV column holding a whole number beyond 64 bits
  as an `object` column of Python integers (section 9). Until D50 such a column
  ended in a raw `TypeError` in every role. Now: as a spare column it is
  excluded with the reason `unsupported_type` and its warning (step 5, rule 7);
  as the target it is `task_unsupported` (step 4); as the time column it is
  `time_column_invalid` (step 3).
- A float column is not looked at for whole numbers: 64-bit floats above 2⁵³
  were merged before the tool saw them. Two cases reach the tool that way and
  cannot be put right by it (section 9): a CSV whole-number column with an
  empty cell, which pandas loads as floats, and whole numbers written as text
  (rule 5 of step 5 reads text through `pandas.to_numeric`, as floats).

**2. Drop rows with no target, then rows with no time value; count each.**
A target is missing when the cell is missing (NaN, `None`, `pd.NA`, `NaT`); or,
for a numeric target, infinite; or, for a text value, **when it holds only
white space (D48)**. A cell of spaces or tabs looks blank and is treated as a
blank: its row is dropped and counted in `dropped_missing_target`, exactly as
the row of an empty cell is. It is never a class of its own (the empty text of
a DataFrame cell, `""`, is the same case). Under time order a row with a
target and a missing (or infinite) time value is dropped next. A row missing both counts
under the target. The rows left are the **usable rows**. Fewer than 100 usable
rows: `too_few_rows`.

**An infinite number is no target in an object column either (D57).** In an
object target that step 1a leaves as it is (text beside numbers, booleans
beside a number), a cell that holds an infinite float, a Python `float` or a
numpy one, positive or negative, is a missing target: its row is dropped and
counted in `dropped_missing_target`, and the cell is counted in the target's
`n_infinite` (step 5), as in a numeric target. It is never a class. So a
target of the text `a` and `b` with a few infinite floats is a classification
on `a` and `b`, and a target of `a` and infinite floats alone is
`target_constant`. A `Decimal` infinity among values that are not all numbers
is not read as a number: it is a value like any other there. (Where every
value is a number, step 1a has made the column floats, and the rule for a
numeric target applies.)

**With an entity column (D57),** every usable row must name its entity. An
entity cell is empty when it is missing, or when it is text that holds only
white space. An empty cell in a usable row stops the run with
`group_column_invalid`: the message gives the number of such rows, and says
that the caller can fill the cells in or remove the rows. An empty entity cell
in a row that is dropped for its target or its time value is of no account.

**3. Under time order, read the time column in its accepted form (D18) and put
the usable rows in time order.** Accepted forms:

| Form | `validation.time_form` | Ordered |
|---|---|---|
| a datetime-typed DataFrame column, as it is (a time zone is allowed) | `datetime` | as instants |
| a numeric column (integer or float; not boolean, not complex) | `numeric` | as numbers |
| text, every non-missing value matching ISO 8601 with the year first: `YYYY-MM-DD`, optionally followed by `T` or a space and `HH:MM`, `HH:MM:SS` or `HH:MM:SS` with a point and **one to nine digits** of a fraction of a second (D52), optionally followed by `Z` or `+HH:MM` / `-HH:MM` | `iso8601` | as instants |
| text of eight digits, every non-missing value a calendar date written `YYYYMMDD` (step 5, rule 2a; D66) | `numeric` | as the numbers they read as |

Anything else raises `time_column_invalid`: a boolean column, a complex-number
column (ordering it as floats would drop its imaginary part in silence: D48),
text in any other form (`25/01/2024`, `01/12/2023`, `5-Jan-2024`, `2024-01`), a
text column that mixes values with and without an offset, an impossible date
(`2024-02-30`), an object column of mixed types. The tool never guesses between
day-first and month-first. Rows with equal timestamps keep their file order.

**Dates written as whole numbers (D66).** A column of integer or float type is
a numeric time column, so dates written `20240131` are ordered as numbers,
which is their order in time. The same dates held as text of eight digits are
accepted too, and read as those numbers: the form is `numeric`, the keys are
64-bit floats, and `train_end`, `holdout_start` and `holdout_end` are written
as whole numbers. It is judged on every non-missing value of the column,
without the white space round it. The numbers are far below 2**53, so D50
changes nothing here: no two dates can become one key.

**A value that is no date among such dates stops the run (D69, D72).** An
open-ended date is often written `99991231`, or `0`. Ordered as a number, that
row is the latest of the table, or the earliest, and the holdout is no longer
the latest rows. So: when the declared time column, **judged over every
non-missing value of the column, whichever rows step 2 will drop,** is a
column of dates by rule 2a of step 5 (at least two distinct values read as
dates, and enough of them beside those that do not: the same counts, on these
values) and holds at least one value that is no date, the run stops with
`time_column_invalid`. It holds for an integer column, a float column and
text alike. The value is never ordered as a number, and its rows are never
dropped without the caller's say: the caller empties those cells, and the
rows are then dropped and counted as `dropped_missing_time`, or writes the
date they stand for. **The message holds the value that most rows hold among
those that are no dates, as it is written in the column** (a whole number in
digits; text as it is), **and the number of rows that hold it, as a whole
number in digits.** `stages.read_time` raises the same error on such a column
(2.7). A numeric column that is no column of dates by that rule (too few of
its values read as dates) is a numeric time column whatever it holds, as
before; text that is neither ISO 8601 nor a column of dates by that rule is
text in no accepted form, as before.

**Fractions of a second (D52).** One to nine digits are accepted, each count
on its own and in any mixture within a column: `09:15:00.5`, `09:15:00.123456`
(what pandas writes for a microsecond timestamp), `09:15:00.123456789`. Each is
read as the instant it names, to the nanosecond. Until D52 exactly three
digits were accepted, so a CSV that pandas itself wrote from microsecond
timestamps stopped with `time_column_invalid`. A fraction of ten digits or
more is still refused, since a nanosecond timestamp cannot hold it and pandas
would cut it short in silence.

**A refused value's message says what is wrong with it (D52).** It quotes one
refused value. When that value is ISO 8601 in every respect except that its
fraction has more than nine digits, the message says so (it holds the word
`fraction`) and does not say the value "is not ISO 8601 with the year first",
which would be false. For text in another form the message is as before.

**Whole-number timestamps are compared exactly (D50, D53).** Two distinct
whole numbers are never one timestamp. *Whole numbers held exactly* are the
values of an integer-typed column (any width, signed or unsigned, nullable or
not, sparse or not) and of an object column that step 1a reads as whole
numbers. A 64-bit float holds every whole number up to 2⁵³ in magnitude and
only some above it: at 1.7 × 10¹⁸, where nanoseconds since 1970 now stand,
only every 256th. So:

- when such a column holds at least one value of magnitude **above 2⁵³**
  (9,007,199,254,740,992), judged over its non-missing loaded values, its keys
  are the 64-bit integers themselves, compared as integers, everywhere a key is
  used: the order of the rows, the fast profile's cap, the count of distinct
  timestamps, which rows share a timestamp, the split, the gap, the previous
  value, the blocks of the bootstrap. `validation.train_end`,
  `holdout_start` and `holdout_end` are then written as those integers,
  exactly;
- otherwise its keys are 64-bit floats, as for a float column and as before
  D50: below 2⁵³ nothing is lost by it, and `stages.read_time` is pinned to
  return floats there (2.7);
- a float column is ordered as the floats it holds. If two of its values were
  one number before the tool saw them, they are one timestamp;
- whole numbers too large for 64 bits (step 1a) are `time_column_invalid`: the
  message says that they are too large.

Until D50, 600 distinct nanosecond instants 100 nanoseconds apart were read as
235 timestamps: `timestamps_unique` was false, the previous-value baseline was
gone, and a random walk with its own lag as a feature was reported at skill
0.9994 against the training mean (third review, finding 3). That is F8's
outcome with the baseline code intact, so the gate has a dataset for it
(`time.integer_keys_distinct`, section 8).

A datetime-typed or ISO 8601 column is ordered as nanosecond instants. A date
outside what a nanosecond timestamp can hold (before 1677-09-21 or after
2262-04-11: pandas 3 keeps such dates in a coarser unit) is
`time_column_invalid`, never a raw `OverflowError`.

**4. Decide the task (D4, D20, D21, D85, D88),** on the usable rows, before
any row cap.

**A text target value is read without the white space round it (D46).** `yes`,
` yes` and `yes ` are one value, `yes`, everywhere the target is used: in the
count of distinct values and so in the task; in `task.classes` and
`task.positive_class`; in the class codes handed to the models (0 and 1 with
two classes); in the stratification of the split (2.7); and in `y_true`
(5.1), which shows `yes` for all three. A value that is not text is as it
is. White space is what it is
for a categorical level (step 5). A text value that holds nothing but white
space is not a value: it is a missing target (step 2; D48). Until D46 a yes/no
target with a few trailing spaces stopped with `task_ambiguous` and "4
distinct values". Since D88 that target would not stop at the task: it would
be a classification of four classes by the rule, two of them of a few rows,
and stop at the class floor of step 6 (`too_few_rows`).

Let *k* be the number of distinct target values, read so. "Binary" below is a
classification with *k* = 2, "multiclass" one with *k* ≥ 3 (D85, D88).

- `task="auto"` (D4, D88 point 1): *k* = 2 is classification, whatever the
  type. A numeric target (integer or float type, not boolean) with *k* > 20
  is regression. **A target that is not numeric with *k* ≥ 3 is
  classification, `decided_by` `"rule"`:** text can only be classes. Every
  other type that is not numeric follows the same rule (booleans have
  *k* ≤ 2; complex numbers, dates, durations, bytes, categories, intervals
  and mixed objects are classes, and most then stop at the class floor of
  step 6). **A numeric target with 3 ≤ *k* ≤ 20 raises `task_ambiguous`,**
  as before D88: it could be *k* classes or a quantity, and the rule does not
  guess. Until D88 every target with *k* ≥ 3 that was not a regression by
  the rule raised `task_ambiguous`.
- **What the message of `task_ambiguous` tells the caller to do is pinned
  (D57, replaced by D88 point 1).** It gives *k* and says to declare
  `task='classification'` if the values are classes, or `task='regression'`
  if they are a quantity, and it holds those two texts, `task='classification'`
  and `task='regression'`, literally. It does not say that three or more
  classes are not supported. Until D88 the message, then raised for a target
  that was not numeric as well, said that three or more classes were not
  supported, suggested no declared task for such a target, and said what would
  run: the rows of two classes, or the classes merged into two; for a numeric
  target of 3 to 20 values it added that a quantity can be run with
  `task='regression'`.
- **A complex-number target is not numeric (D48).** Turning it into the floats
  a regression needs would drop its imaginary part with nothing said, which
  both implementations did until D48. So `task="regression"` on it is
  `task_unsupported`, and under `task="auto"` the ordinary rule applies: two
  distinct values are classification, and since D88 so are three or more
  (until D88, `task_ambiguous`).
- `task="classification"` is honoured for any *k* ≥ 2 and any type whose
  values can be compared for equality (D88 point 1). There is no upper limit
  on *k*: the class floor of step 6 bounds it at a tenth of the rows. Until
  D88 it was honoured when *k* = 2, else `task_unsupported`.
- `task="regression"` is honoured when the target is numeric, else
  `task_unsupported`.
- *k* < 2 raises `target_constant` in every case.
- When the rule picks regression and every target value is a whole number, the
  warning `whole_number_regression_target` is added. Its message ends
  "declare task='classification' if its values are classes." (D88 point 1).
- **A target of whole numbers too large for 64 bits** (step 1a) is
  `task_unsupported`, whatever `task` says (D50). They are not read as numbers,
  and the caller who means them as labels can pass them as text.
- **A target whose values cannot be compared for equality** (lists,
  dictionaries, sets: Python cannot hash them) is `task_unsupported`, whatever
  `task` says: its distinct values cannot be counted (D53). Both
  implementations raised a raw `TypeError` here until D53. A tuple can be
  compared, and is a value like any other.
- An object column that step 1a reads as numbers is, for all of the above, the
  typed column it stands for: `Decimal` values are a numeric target, `True` and
  `False` with `None` are two classes.

**A class value is written as a boolean, a number or text (D53).** That is
what `task.classes` and `task.positive_class` can hold in JSON. A class value
that is none of the three (bytes, a date, a duration, a period, an interval, a
complex number, a tuple) is written as its text form, `str(value)`; the exact
text is open. Until D53 a two-valued target of such a type made the
application fail while writing `profile.json`, after the whole run.

For classification the classes are put in sorted order (by value; by their
text if they cannot be compared), and the models are handed **class codes 0
to *k*−1 in that order** (D88 point 2). With two classes the second is the
**positive class**: `1` of `0`/`1`, `"yes"` of `"no"`/`"yes"`, `True` of
`False`/`True`, and its code is 1. `y_pred` is the predicted probability of
the positive class. A target written `no` and `yes ` has the classes `no` and
`yes`, and `yes` is positive. **With three or more classes there is no
positive class:** `task.positive_class` is null, `task.type` is still
`"classification"` (there is no third value, and `task="multiclass"` is an
`input_error`), and `predictions.csv` carries one probability for each class
in that order in place of `y_pred` (5.1; D88 points 1 and 2). A target
written `west`, `north` and `east` has the classes `east`, `north` and
`west`, with the codes 0, 1 and 2: neither the order in which they first
appear nor the order of their sizes.

For regression the target is of integer or float type by the rule above, so
every usable value is a finite number as it stands. Nothing is coerced and
nothing can fail to parse: an implementation has no fallback to write here.

**5. Assign the column roles that need no target (D3, D19, D20),** on the
usable rows, in file order, before any row cap. The target has role `target`,
the declared time column role `time`, and the declared entity column role
`group` (D57). The entity column is never a feature and no rule below is
applied to it: whatever it holds, it is used only to say which rows belong
together. Its record has `kind` and `reason` null. For every other column, the
first rule that applies decides:

| # | Rule | Role, reason |
|---|---|---|
| 1 | every value is missing | excluded, `all_missing` |
| 2 | datetime type | excluded, `datetime` |
| 2a | integer or float type (not boolean), or text: at least two distinct values are whole numbers that read as a calendar date written `YYYYMMDD`, and the distinct values that are no such dates are few beside them: at most one for every nine, or at most two beside five or more (D66, D69, D72; below) | excluded, `datetime` |
| 3 | boolean, integer or float type (nullable or not) | numeric: go to rule 8 |
| 4 | text, and at least 95% of the non-missing values match a date form of section 4.5 | excluded, `datetime` |
| 4a | text with more than one distinct value, in which at least 90% of the non-missing values either parse as numbers or are numbers with thousands separators, and at least one is a number with thousands separators (D28, D34) | excluded, `numeric_with_separators` |
| 5 | text, and at least 90% of the non-missing values parse as numbers | numeric with coercion: go to rule 8 |
| 6 | text, one distinct value | excluded, `constant` |
| 6a | text, distinct values number more than 95% of the usable rows | excluded, `id_like` |
| 6b | text, distinct values number more than 50% of the non-missing values | excluded, `free_text` |
| 6c | any other text | feature, kind `categorical` |
| 7 | any other type (mixed objects, complex numbers, durations, containers, whole numbers too large for 64 bits) | excluded, `unsupported_type`, with an `unsupported_type` warning naming the column (D51) |
| 8 | numeric, infinite and too-large values read as missing (below): no value left | excluded, `all_missing` |
| 8a | numeric, one distinct value | excluded, `constant` |
| 8b | numeric, every value a whole number, and either every value distinct and the values consecutive or strictly ordered in file order (D19), or more than 95% of the values distinct and the distinct values filling at least half of the range from the smallest to the largest, whatever the order of the rows (D74; below) | excluded, `id_like` |
| 8c | any other numeric | feature, kind `numeric` |

An object column that step 1a reads as numbers or booleans comes under rule 3,
as the typed column it stands for.

**Both statements are asked for here (D63, D66).** Once the roles are
assigned, and before the name collisions below, the row cap, the split, the
leak screen and any fit:

- `time_col` is `None`: the run stops with `time_order_undeclared`, whatever
  the table holds. Nothing is written;
- otherwise, `group_col` is `None`: the run stops with `entities_undeclared`,
  whatever the table holds. Nothing is written.

So with both unsaid the error is `time_order_undeclared`. **One message tells
the caller everything that is missing,** so that one more call is enough:

- the message of `time_order_undeclared` holds the two ways on, `time_col`
  (`--time-col`) with a column's name and `time_col=False`
  (`--no-time-order`). When at least one column is excluded with the reason
  `datetime` (rules 2, 2a and 4), it names every such column, in file order,
  each in quotes as Python's `repr` writes a text: that is what the tool can
  see that bears on the answer. And when `group_col` is `None` as well, it
  also holds `group_col`, `--group-col`, `group_col=False` and
  `--no-entities`;
- the message of `entities_undeclared` holds `group_col` (`--group-col`) with
  a column's name and `group_col=False` (`--no-entities`). Under a time column
  whose timestamps repeat among the usable rows, it says so, and holds the
  number of usable rows and the number of distinct timestamps among them, each
  as a whole number in digits: several rows at one timestamp is what several
  series in one table look like.

The stop is made here and not before the table is loaded, so that the message
can say those two things. An invalid argument is refused before anything is
loaded, and every error of steps 1 to 4 is raised first (2.4).

**Why the tool asks every time.** Until D63 it asked only where it saw a
reason (D58): a column in a date form, or a panel whose per-timestamp mean was
autocorrelated above 0.5. The fifth review found three everyday tables on
which it saw none and printed an inflated headline with nothing said: a panel
of 8 to 12 timestamps, where the autocorrelation is above 0.5 in about half
the tables (10.8); a panel whose timestamps never coincide, scored at 0.80 to
0.92; and a day held as a whole number, scored at 0.947. A detector for each
would leave the next form open, so no detector decides any more. **A run never
goes ahead or stops because of a date form or an autocorrelation.** Those two
conditions are warnings beside the caller's own statement, exactly as they
were:

- with `time_col=False` the run goes ahead under the random scheme: each
  column excluded as `datetime` gets one `date_column_undeclared` warning,
  `validation.caveat` is the random caveat, and `input.time_col` is `false`;
- with a time column declared, any other date column is excluded as `datetime`
  with no warning;
- on a table with no date column, `time_col=False` adds no warning;
- `group_col=False` under a time column: step 11 has the panel warning.

**Dates written as whole numbers are dates (rule 2a; D66; the fifth review,
finding 4).** A day held as `20240131` is a date like `2024-01-31`. Read as a
number it is a feature that carries the row's place in time: on a table whose
label was random per block of five days, three rows a day, the review measured
skill 0.947 under a random split, with no warning. The same table with the
day as text stopped. So the form is recognised, by this rule and no other:

- **the column** is of integer or float type (nullable or not, any width; not
  boolean), or text. An object column that step 1a reads as whole numbers
  (Python integers, `Decimal` values with no fractional part) is the integer
  column it stands for. An object column that mixes numbers and text is
  neither, and stays with rule 7;
- **a value reads as a calendar date written `YYYYMMDD`** when it is a whole
  number whose year, the number without its last four digits, is from 1900 to
  2100, both included; the month, the
  next two digits, from 01 to 12; and the day, the last two, a day that month
  has, with 29 February in a leap year only (2000 and 2024 are leap years;
  1900, 2023 and 2100 are not). So 19000101 and 21001231 are the first and the
  last such numbers;
- in a float column a value is a whole number when it has no fractional part.
  A missing cell is not looked at. A value with a fractional part, and an
  infinite cell, are values, and no dates;
- in a text column a value is its text without the white space round it, and
  it reads as a date when it is exactly eight of the digits `0` to `9` that
  form such a number. `020240131`, `2024013`, `+20240131`, `0`, `unknown` and
  `2024-01-31` are values that do not (a column of the last is a date column
  by rule 4);
- **the column is judged by its distinct values (D69, D72).** Among the
  non-missing values of the usable rows, let *d* be the number of distinct
  values that read as dates and *x* the number of distinct values that do
  not. The rule applies when **at least two distinct values read as dates,**
  *d* ≥ 2, **and the values that do not are few beside them:**
  - *d* ≥ 9 × *x*: at least nine distinct dates for each distinct value that
    is no date; or
  - *x* ≤ 2 and *d* ≥ 5: at least five distinct dates beside at most two
    values that are not.

  With no value that is no date, *x* = 0, that is the rule of D66: two dates
  that differ. A column that holds one date throughout is left to the rules
  that follow, and is `constant`.

**A sentinel does not switch the rule off (D69; the sixth review, finding
1).** Until D69 every value had to read as a date. A column of end dates
holds `99991231` for whatever has not ended, and a column of dates of an
event `0` where there was none: one such cell, and the column was a numeric
feature again, with no warning. On the gate's `day_numbers` (the label is
random per block of five days) one cell of `99991231`, of `0` or of
`20240230` took the application from skill −0.18 to +0.09 to skill 0.82 to
1.00 (10.9). **A value that is no date counts once, however many cells hold
it:** a share of the cells cannot be the rule, since an open-ended date can
sit in a third of the rows or in two thirds of them, and a rule that asked
for 95% of the cells was wrong on every such column measured (D72). And the
dates must be many beside the values that are not, so that a column of a few
codes of which some happen to read as dates is no date column: of five
distinct eight-digit codes at most four can be dates beside one that is not.

| The column's distinct values | *d*, *x* | Rule 2a |
|---|---|---|
| 600 days and `99991231`, in one cell or in six cells of ten | 600, 1 | applies |
| 600 days, `0` and `99991231` | 600, 2 | applies |
| 600 days and three sentinels, one cell each | 600, 3 | applies: 600 ≥ 27 |
| eight quarter ends and `99991231` | 8, 1 | applies: one value beside five dates or more |
| five month ends, `0` and `99991231` | 5, 2 | applies |
| four quarter ends and `99991231` | 4, 1 | does not: neither nine dates nor five |
| 26 days and three values that are no dates | 26, 3 | does not: 27 are needed for three |
| 600 days and 67 distinct values that are no dates | 600, 67 | does not: 603 are needed |
| five codes of which four read as dates | 4, 1 | does not |
| three codes of which two read as dates | 2, 1 | does not |
| identifiers counting up from 20230101, 600 of them | 181, 419 | does not |

Like every rule of this step it looks at the usable rows, so a value in a row
with no target is not counted, on either side. The measurements are in 10.8
and 10.9: over 30 data seeds the rule names no column of any other dataset of
the gate and none of the README's table; on tables made for the purpose it
names every column of dates so written, with and without sentinels, and no
column of codes, counts, identifiers, years, `YYYYMM`, day counts or
day-first numbers. What defeats it is stated in section 11: more than one
distinct value in ten that is no date, or fewer than five distinct dates
beside a sentinel.

**How rule 2a ranks (D66).**

- *Before the id-like rules.* One row a day in date order is, by rule 8b, a
  whole-number column whose values are all distinct and strictly ordered: an
  identifier. Rule 2a is asked first, so the column is `datetime`, not
  `id_like`. Either way it reaches no model; as a date it is also named, by
  `date_column_undeclared` under `time_col=False` and in the message of
  `time_order_undeclared`. The same holds for text against rule 6a.
- *Before rules 3, 4a and 5,* so that eight-digit text is not read as a
  number with coercion.
- *After rule 1,* so that an empty column is `all_missing`.
- *Against D50.* The values of an integer-typed column are read as the exact
  integers they are, as step 3 and rule 8 read them; a whole number above
  2100-12-31 is no date at any size. Date numbers are below 2**53, so as time
  keys they are 64-bit floats like any numeric time column of that size (step
  3), and `stages.read_time` returns floats for them.

A column excluded by rule 2a is excluded like any `datetime` column: `kind` is
informative, `n_coerced` and `n_infinite` are 0, and under a declared time
column it is excluded with no warning. Declared as the time column itself it
has the role `time` and is ordered as numbers, unless it holds a value that is
no date, which stops the run (step 3; D69).

**What rule 2a does not see** is stated in section 11: day counts (19,723 for
1 January 2024), `YYYYMM`, day-first numbers, seconds since 1970, a date with
its hour written `YYYYMMDDHH`, and period labels such as `2024-W05` or
`2024Q1`. A whole number of those kinds cannot be told from a measure, and no
rule is added for them in the hardening passes (D71).

**How an entity column is read (D57).** Two rows are of one entity when their
cells are equal. Text is compared without the white space round it; a
category-typed column through the string form of its values; whole numbers
exactly, at any size (a column of whole numbers too large for 64 bits is a
fine entity column); 0.0 and −0.0 are one value; a boolean, a date, a
duration and a `Decimal` are compared as the values they are. A column whose
values cannot be compared for equality (lists, dictionaries, sets) is
`group_column_invalid`. Every kind of column the type matrix lists (section
7) ends, as the entity column, in a result or in a named error.

**The infinite cells of the target and of the time column are counted (D57;
the fourth review, finding 3).** `columns[].n_infinite` of a numeric target or
time column is the number of its loaded cells that are infinite, each of which
is a missing target or a missing time value (step 2); for an object target it
is the number of its infinite floats (step 2). `n_missing` does not count
them. No `infinite_values` warning is raised for the target or the time
column: the rows are in `rows`.

"Text" is a pandas string column or an object column in which every non-missing
value is a `str`; a category-typed column is treated as text through the string
form of its values. Text is compared after stripping surrounding white space.

**The distinct values of a whole-number column are counted exactly (D50).** For
whole numbers held exactly (step 3: an integer-typed column, or an object
column that step 1a reads as whole numbers), rules 8, 8a and 8b are judged on
the integers themselves, at any magnitude: how many distinct values there are,
whether every value is distinct, whether they are strictly ordered, and the
range from the smallest to the largest (the largest minus the smallest plus
one), which is worked out in whole numbers of any size, so that the two ends
of the 64-bit range cannot overflow it. Until D50 they were judged on 64-bit
floats, where whole numbers above 2⁵³ merge: an unsigned column holding 50
distinct values
near 2⁶³ was reported `constant`. The values handed to a step and to the
models are 64-bit floats all the same (2.6), so two such values can reach a
model as one number; the roles do not depend on that.

**A categorical level is the cell's text without the white space round it
(D42).** `red`, ` red` and `red ` are one level, `red`, everywhere a level is
used: in the counts of this step (distinct values, and so `constant`,
`id_like`, `free_text` and whether the column is a feature at all); in the
collision rule below; in the leak screen of step 8, whose codes are those of
the stripped levels; in what a seam-supplied step receives (2.6); and in the
preprocessed matrix, where the three cells share the one column
`colour=red`. A level that differs from another only by a trailing space is a
data-entry artefact, not a category. A cell that holds only white space is not
a missing cell: its level is the empty text.
"Parse as numbers" means `pandas.to_numeric(..., errors="coerce")` gives a
number.

**Rule 8b, the whole-number identifier (D19, D74).** It is judged on the
non-missing values of the column among the usable rows, in file order, once
rule 8 has read infinite and too-large values as missing. Write *n* for their
number, *d* for the number of distinct values among them, and *r* for their
range: the largest minus the smallest plus one. The rule applies when *n* is
at least 2, every value is a whole number, and one of two clauses holds:

- **the clause of D19:** every value is distinct (*d* = *n*), and the values
  are consecutive (*r* = *n*) or strictly ordered: strictly increasing, or
  strictly decreasing, down the file;
- **the clause of D74:** more than 95% of the values are distinct
  (*d* > 0.95 × *n*), and the distinct values fill at least half of their
  range (*d* ≥ 0.5 × *r*). The order of the rows plays no part in it.

So an identifier stays one when the rows are shuffled, when rows of it are
gone (rows with no target, records deleted: while half of the range is left),
and when a few rows are repeated (fewer than 5% of the values). Until D74
the first clause was the whole rule, and each of those made the identifier a
numeric feature: `record_id` of the gate's `messy`, with the rows shuffled or
one row written twice, on 30 of 30 seeds (10.10). The first clause is kept
for what the second cannot see: an identifier that steps by 3 or more fills
less than half of its range, and is still caught while it is distinct and in
order (D74 point 5). A column with 19 of 20 values distinct has exactly 95%
and does not meet the second clause; one with 96 of 100 does.

What neither clause sees, and what the first still catches wrongly, is stated
in section 11: an identifier drawn at random, one with a tenth of its rows
repeated, one with more than half of its range gone and its rows shuffled,
and a whole-number measure with every value distinct in a table sorted by it
(D31).

**A number with thousands separators (D28)** is a text value which, after
stripping, is the whole of: an optional sign (`+` or `-`); one to three digits;
one or more groups of a comma and exactly three digits; and optionally a point
followed by one or more digits. Digits are `0` to `9`. As a pattern:
`[+-]?[0-9]{1,3}(,[0-9]{3})+(\.[0-9]+)?`.

| Matches | Does not match |
|---|---|
| `1,200`, `-3,450.75`, `+12,345,678`, `0,123` | `1200` and `532.10` (plain numbers: they parse), `12,34`, `1,2345`, `1234,567`, `1.200,50`, `1,200.`, `1,200.5.1`, `$1,200`, `(1,200)`, `1 200`, `1,200 units` |

Only this comma form is recognised (D33): `$1,200`, `1.200,50` and `1 200` are
ordinary text to every rule.

**Such a value is never parsed as a number**, because the same text means 1.2
in some locales: the tool does not strip the commas, in any column, under any
rule. **Nor is a column used with such cells left out** (D34): the cells lost
would be the values of 1,000 and more, so the column would be missing its
largest values. Rule 4a therefore comes before the coercion rule, and one such
cell is enough:

- a column written with separators throughout is excluded, however few of its
  values parse and however many distinct values it has, so it is never
  `id_like`, `free_text` or a categorical feature;
- a column of plain numbers in which a single cell is written `1,200` is
  excluded, not read as numeric with that cell coerced;
- a column of plain numbers whose other cells are text of another kind (`abc`,
  `12 units`, `$1,200`) holds no such value, so rule 4a does not apply: rule 5
  reads it as numeric and counts those cells as coerced, as before;
- a column in which fewer than 90% of the values parse or match (85% written
  with separators and 15% words) is left to the rules that follow;
- a column holding one distinct value, `1,200` in every row, is left to rule 6
  and is `constant`.

Like every rule of this step, rule 4a looks at the usable rows. A separator
cell that sits only in a row with no target does not count: the column is read
by rule 5, and that cell is one of its coerced cells.

Rule 4a adds a `numeric_with_separators` warning naming the column it excludes
(D34). That is the only form of the warning.

Counts are kept per column over **every loaded row** (section 5.3): `n_missing`,
`n_coerced` (rule 5: non-missing text cells that did not parse, which become
missing, with a `values_coerced` warning), `n_infinite` (infinite cells and
too-large ones, which become missing, with an `infinite_values` warning).
`n_coerced` is 0 for a column that rule 5 did not read as numeric, including
one excluded by rule 4a.

**A finite value too large for the tree models is read as an infinite one is
(D48).** scikit-learn's trees and forests read their input as 32-bit floats and
raise on a value beyond that range; the leak screen's tree reads the column as
it is, so such a cell in a row a tree was fitted on stopped the run with a raw
`ValueError` until D48, in both implementations (section 9). The rule:

- a numeric feature cell whose magnitude is **greater than
  3.4028234663852886e+38**, the largest 32-bit float
  (`numpy.finfo(numpy.float32).max`), is treated exactly as an infinite cell:
  read as missing, counted in `n_infinite`, named by the column's one
  `infinite_values` warning, imputed like any missing cell (step 8);
- a value of exactly that magnitude, or smaller, is kept as it is;
- it is judged by value, for every numeric feature, whatever its type, and
  whether the cell was a number on load or text read by rule 5 (`1e39`);
- it is everywhere a feature value is read: in the counts and rules of this
  step (a column with no other value is `all_missing`, one with a single other
  value `constant`), in the leak screen, in what a step receives (NaN: 2.6),
  in `n_imputed`, and in `stages.Preprocessor` (2.7);
- it applies to features only. A target value of that size is not missing; a
  target too large for squared error is D44's case ("Numbers that are not
  finite"). A time value is ordered as the number it is.

A sentinel such as 1.7976931348623157e308 in a feature is therefore a missing
cell that the output counts, not a crash and not a value.

**The caller's override (D76 point 5, D90).** `roles` (2.1) names columns
`"feature"` or `"excluded"`. It is applied here, column by column, while the
roles are assigned. For a column it does not name, nothing in this step
changes. The target, the time column and the entity column cannot be named:
that is an `InputError` (2.1).

*`"excluded"`.*

- The rules above give the column the role `feature` (rule 6c or 8c): it
  gets the role `excluded` and the reason `excluded_by_caller`. Every other
  part of its record is what it would have been as a feature: `kind`
  (`numeric` or `categorical`, pinned), `dtype`, `n_missing`, `n_coerced`
  and `n_infinite`; `n_imputed` is 0 and `leak_rule` and the three keys of
  step 12a are null, as for any excluded column. The warnings of this step
  that name it are those it would have had (`values_coerced`,
  `infinite_values`). It reaches no model, the leak screen does not read it,
  it is not among the columns in which the copies of step 8a and the sets of
  `duplicates="group"` are compared (step 7), and its names are not among
  those the collision rule below compares: in each of those it is an
  excluded column like any other.
- The rules exclude the column anyway: its record is unchanged, with the
  tool's own reason, and so are its warnings. A date column the caller also
  excludes is still `datetime`, and is still named by
  `date_column_undeclared` and in the message of `time_order_undeclared`.
  **An override never silences what the tool says about the caller's own
  statement,** in either direction (below; D91).

*`"feature"`.* Three rules are not asked for that column: 2a (dates written
as whole numbers), 6a (text whose distinct values number more than 95% of
the usable rows) and 8b (the whole-number identifier). They are the rules by
which the tool reads a column's *meaning* from its values, and can be wrong
about a column of codes (10.9: a random whole number in range reads
as a date with probability 0.037) or a measure with every value distinct in
a sorted table (D31). The first of the other rules that applies decides, in
the same order:

- the outcome is `feature`: the column is a feature, of the kind the rule
  gives. A column of dates written `YYYYMMDD` as numbers is numeric by rules
  3 and 8c; as eight-digit text it is numeric with coercion by rules 5 and
  8c; a whole-number identifier is numeric by rule 8c;
- when rule 2a, 6a or 8b would have decided had it been asked, so that the
  override changed the outcome, exactly one `role_overridden` warning names
  the column; its message holds the reason the rule would have given,
  `datetime` or `id_like`, and the word `roles`. When the rules make the
  column a feature anyway, the override changes nothing at this step and no
  warning is raised;
- the outcome is still `excluded` (rules 1, 2, 4, 4a, 6, 6b, 7, 8 and 8a:
  every value missing, a date type, text in a date form, numbers with
  separators, a constant, free text, an unsupported type): **the run stops
  with `role_override_refused`.** The message names every such column, in
  file order, each in quotes as Python's `repr` writes a text, with its
  reason as `columns[].reason` spells it. Nothing is written. Such a column
  holds nothing a model of phase 1 can use, or needs a reading the phase
  does not have (the parts of a date, the words of a text), and a run that
  carried on would have left the caller's statement unhonoured in silence.

**The refusal is raised after the two statements are asked for** and before
the name collisions: with `time_col=None` the error is
`time_order_undeclared` whatever `roles` holds, and the caller who then
makes the statements meets the refusal next.

**A text identifier cannot be forced in.** With rule 6a not asked, rule 6b
decides, and a column in which more than 95% of the usable rows are distinct
has more than half of its non-missing values distinct: it is refused, with
the reason `free_text`. Phase 1 has no text features (11).

**A date column forced in is still named as a date (D91).** The tool's doubt
about the caller's statement follows the tool's own reading, not the roles
as overridden. Under `time_col=False` a column forced in against rule 2a
gets its `date_column_undeclared` warning, exactly one, beside its
`role_overridden` warning; the message holds what 5.4 pins (the column's
name, `time_col=False`, the caveat of the scheme the run used) and does not
hold the word `excluded`, since the column is a feature. And the message of
`time_order_undeclared` names such a column among the date columns, in file
order with the others. Under a declared time column no
`date_column_undeclared` warning is raised for any column, as before. As
first built (D90) the override silenced both: on a random walk of 900 daily
rows with the day written `YYYYMMDD`, `time_col=False` and the day named
`"feature"` gave a skill of 0.986 with three warnings that each ask whether
the column is known before the outcome, which a date is, and none that
named the cause, a random split of rows ordered in time (10.13, F).

**A column forced in can hide copies: the run goes ahead, and says so (D91,
the owner's ruling).** Call a feature that a `role_overridden` warning names
an *overruled column*: the caller made it a feature where rule 2a, 6a or 8b
would have excluded it. Such a column usually differs from row to row, so a
row written twice with two identifiers is, to every comparison of rows, two
different rows. **Nothing is left out of any comparison:** the copies of
step 8a, the sets of `duplicates="group"` (step 7), the stop under `"group"`
after the leak screen has excluded a column (D69) and rule 10 of 5.3 compare
every column with the role `feature`, overruled columns among them. So a
table that stops for copies can finish once its identifier is forced in, and
under `"group"` its rows can be split one by one.

**The run says when that has happened.** Exactly one warning,
`copies_rule_bypassed`, with `column` null, is raised when all of these
hold:

- there is no time column;
- at least one feature is an overruled column, and at least one is not;
- **the second count meets the rule of step 8a.** Counted over the holdout
  rows and the training rows of the run as it was split, a holdout row has
  a copy when a training row equals it in the target and in every feature
  that is not an overruled column, each value compared as step 8a compares
  it; and those holdout rows number more than 1% of the holdout rows and at
  least 10;
- the count of step 8a itself, over every feature, does not meet that rule.

Its message holds the second count as a whole number in digits, the name of
every overruled column, each in quotes as Python's `repr` writes a text, in
file order, and the word `duplicates`. It is raised under every value of
`duplicates`: under `"error"` the run would otherwise have stopped, under
`"keep"` it would have carried `holdout_copies_kept`, and under `"group"`
the rows that agree would have been kept together. **It changes nothing
else:** no number, no row and no stop, and no key is added to the output
for the second count. It is not raised when no feature is an overruled
column, when every feature is one (there is nothing else to compare), under
a time column, or when the count of step 8a meets the rule itself: then the
stop, or `holdout_copies_kept`, already says it.

Why it is a warning and not a stop (D91). On 600 rows of noise each written
twice, with a whole-number identifier, the run stops without `roles` (230 of
300 holdout rows have a copy) and, with the identifier named `"feature"`,
finishes with a skill of 0.637 and a count of 0 (10.13, F). The identifier
rules were what kept such a column out of the comparison, and the override
undoes that. The pass first left such a column out of the comparison, so
that the run still stopped; the owner chose instead to honour the caller's
statement about the column and to say what follows from it. **The headline
of a run that carries this warning is, in part or in whole, the model's
recall of rows it has seen** (11).

The leak screen's part of the override is in step 8.

**Feature names must be distinct (D37).** The preprocessed matrix names a
numeric feature by its own name and each level of a categorical feature
`<column>=<level>` (2.7). If two of those names would be the same, the run
stops here with `feature_name_collision`, before the row cap, the split, the
leak screen and any fit, and nothing is written. Two shapes give a collision:
a numeric feature whose name is a categorical feature's name, an equals sign
and one of its levels (`colour=red` beside `colour` with the level `red`); and
two categorical features whose names and levels combine to the same text
(`site` with the level `a=b`, beside `site=a` with the level `b`). The message
names every column involved.

Which names are compared is pinned, so that the outcome depends on the table
and never on the seed, the profile or the rows a fit happens to see:

- the columns are those with the role `feature` after the rules above and
  the caller's override (D90), before the leak screen: a column the screen
  would go on to exclude counts, a column the caller excluded does not, and
  one the caller forced in does;
- a categorical column's levels are **every level among the usable rows**, not
  only the 30 most frequent of some fit, and `(missing)` is one of them when a
  usable row has a missing cell. A level is the stripped text, as above: a
  cell ` red ` gives the name `colour=red`;
- like every rule of this step it is decided before any row cap, so `fast` and
  `full` agree (D20): a level that sits only in rows the cap leaves out
  counts, and one that sits only in rows with no target does not.

The price is accepted (D43): a collision stops the run even when the level
sits only in rows the fast profile leaves out, or in a column the leak screen
would have excluded.

Silently renaming one column, or letting one overwrite the other, is the fault
this rule exists to prevent: the first build listed a column as a feature that
had reached no model.

**6. Apply the fast profile's row cap (D12, D20, D88); count the rows left
out.** Only under `profile="fast"` and only when there are more than 2,000
usable rows.

- No time column: a simple random sample of 2,000 usable rows, without
  replacement, drawn from the seed. With any number of classes: the sample is
  not stratified (D88 point 3).
- No time column, and an entity column (D57, D70, D72): **whole entities, and
  never without a large one.** An entity that holds **a quarter or more of the
  usable rows** (4 × its rows ≥ the usable rows) is always kept. The other
  entities are then taken in an order drawn from the seed, and each is kept
  when all of its rows still fit under the cap. So:
  1. at most 2,000 rows are kept;
  2. every entity is kept whole or left out whole;
  3. every entity of a quarter or more of the usable rows is kept, on every
     seed;
  4. no entity left out would have fitted beside those kept.

  Which of the smaller entities are kept changes with the seed, and is
  otherwise open.

  **When the cap cannot do that, the fast profile stops (D70, D72).** An
  entity of more than 2,000 rows can never be kept; and the entities of a
  quarter or more cannot all be kept when together they hold more than 2,000
  rows. In either case the run stops here with
  `fast_profile_group_too_large`, before any row is left out: the message
  names the cap of 2,000 and tells the caller to use `profile="full"`. As for
  the other two errors of the fast profile, the advice must be true: when the
  same call with `profile="full"` would stop too (fewer than 10 usable rows
  of a class: `too_few_rows`; the split of whole entities of step 7 cannot be
  formed from every usable row: `too_few_groups`), that error is raised.
  Until D70 such an entity was left out and only `dropped_row_cap` said so:
  on a table of taxi trips with one borough as an entity of 82% of the rows,
  the fast profile reported skill 0.878 on the other 1,128 rows. And until
  D72 an entity under the cap was left to the draw: one of 1,000 to 2,000
  rows among 300 of five rows, 40% to 57% of the table, was left out on 12,
  21, 28 and 30 of 30 seeds (10.9). Left out, the result describes another
  table, so a warning was not enough (D70).

  The rule is for an entity column only (D72). With `duplicates="group"` and
  no entity column the cap is the random sample of rows above: the rows that
  agree are put together afterwards, among the rows kept, so no set of them
  is ever left out, however large it was in the table. With both, the cap is
  of whole entities, as here.
- Time column: the most recent whole timestamps whose rows together number at
  most 2,000. If the most recent timestamp alone holds more than 2,000 rows
  the cap can keep nothing, and the run stops as step 7 says for a cap that
  left too few timestamps: with `fast_profile_too_few_timestamps` when the
  full profile would get past the split, and with the full profile's own
  error when it would not (D46).

The rows left out are counted as `dropped_row_cap`. After the cap: fewer than
100 rows is too few; for classification, fewer than 10 rows of either class is
too few, and with three or more classes fewer than 10 rows of any class (D88
point 3). **Nothing is dropped or merged on the caller's behalf:** a class
under the floor stops the run, beside classes of any size. With two classes
the message is as before. With three or more it names how many of the *k*
classes are under the floor, the smallest of them (the first in class order
among equals) with its row count, the floor, and what would run: the table
without the rows of those classes, or with them merged into another class
(section 11). The floor bounds the number of classes at a tenth of the rows.
Which error says so depends on whether the cap is the cause (D52,
D53):

- the cap left no row out (the full profile, or a table of at most 2,000
  usable rows): `too_few_rows`, as ever;
- the cap left rows out, and the same call with `profile="full"` would get
  past this point and form its split: **`fast_profile_too_few_rows`**. The
  message names the cap of 2,000 and tells the caller to use
  `profile="full"`, and that advice is true;
- the cap left rows out, and the full profile would stop too: the error the
  full profile would raise (`too_few_rows`, or `gap_too_large`), so that
  nobody is sent to a profile that stops as well.

"Would get past this point and form its split" is judged on every usable row:
for classification, at least 10 usable rows of each class; under time
order, the split of step 7 can be formed from every usable row with the
caller's gap; and, with an entity column and no time column, the split of
whole entities of step 7 can be formed from every usable row (when it cannot,
the error is `too_few_groups`, the full profile's own). Nothing further is
looked at. Two shapes arise in practice, and with many classes the second
more often.
Under time order, a latest timestamp of 60 rows behind one of 2,500: the cap
keeps 60 rows, and the full profile would split the table (third review,
finding 9; until D52 this was `too_few_rows: 60 rows are left`, naming neither
the cap nor the full profile). Under the random scheme, a class with 20 rows in
40,000: a sample of 2,000 holds about one of them, and the full profile has
all 20. The code is separate from `fast_profile_too_few_timestamps` because it
names what is too few: rows, where the other names timestamps.

**7. Split off the holdout (D6, D7, D66, D88), applying the gap.**

*No time column (random scheme).* With *n* rows, the holdout is ⌈*n*/4⌉ rows
drawn at random from the seed; for classification it is stratified, so that
each class's holdout count is within one of a quarter of the class. The other
rows are the training rows. Five folds partition the training rows, shuffled
from the seed, stratified for classification; fold sizes differ by at most one.
**The same rule holds for any number of classes (D88 point 3):** the holdout
is ⌈*n*/4⌉ rows, each class's holdout count within one of a quarter of the
class, and fold sizes differ by at most one. Which class holds a row more
where the quarters of the classes do not add up to the holdout is open, as
it was with two (section 11: which rows land where). With two classes this
is the split as it was, row for row.

**The number of folds is the caller's (D111).** Wherever this step says five
folds, it says so for the default. With `folds` = *n* the training rows are
cut into *n* folds by the same rule under each scheme: *n* parts of the
training rows here; the units dealt to *n* folds under the grouped scheme
(property 4); *n* + 1 contiguous blocks under time order, fold *k*, from 1 to
*n*, validating on block *k* + 1. **The holdout, the gap and the training
rows are the same whatever *n* is,** and the leak screen of step 8 reads the
five folds of the default whatever *n* is. So the run needs what both need:
under the grouped scheme at least max(6, *n* + 1) units, and max(5, *n*)
left once the holdout is taken; under time order at least max(6, *n* + 1)
timestamps before the holdout, before the gap is taken and after. The errors
are those of the default (`too_few_groups`, `too_few_rows`, `gap_too_large`),
and the fast profile's (`fast_profile_...`) are raised under the same rule: only
where the full profile would form both cuts. A fold of the screen's own five
that cannot be read is named too, when *n* is not five (2.5,
`fold_not_scored`); when none of them can be, or none of the *n*, the run stops
as below.

*No time column, and rows that belong together (grouped scheme; D57, D62,
D64, D66).* The rows are split as whole **units**. A unit is:

- with an entity column: the rows of one entity;
- with `duplicates="group"`: a set of rows that **agree in every feature
  column of step 5**: the same value in every such column, compared as step 8a
  compares them, over all the rows that are split. **The target plays no
  part (D62).** A row that agrees with no other is a unit of its own;
- with both: two rows are in one unit when they are of one entity or agree in
  every feature column, directly or through other rows. So a set of rows that
  agree and that spans two entities joins them into one unit.

**What `"group"` means (D62):** no combination of feature values is on both
sides of the split, or in the training and the validation part of one fold.
The split never looks at the target to say which rows belong together. Until
D62 a set was the rows equal in every feature *and the target*, the copies of
step 8a. On a table of few-valued columns that put the two classes of one
combination into different sets: a held-out set then had only the other class
of its combination among the training rows, and the model learned the opposite
of every row it was asked about. The fifth review measured skill of -0.85 on
noise, and -0.05 where `"keep"` gave 0.57. With the sets formed on the
features alone the same tables score about zero on noise (10.8). The price is
that `"group"` is cautious where different cases share feature values: every
holdout row then has a combination the model has not seen, which is a harder
question than `"keep"` asks (Titanic: 0.645 against 0.745; D62).

**What the headline measures under `"group"` is said in the output (D69; the
sixth review, finding 3):** whether a combination of feature values that the
model has not seen can be predicted. On noise that question has the same
answer as any other: over 30 seeds and 8 to 120 combinations the mean skill
is within 0.013 of zero and no run of 240 is below −0.2 (10.9). Where the
label does depend on the combination, the answer can be far below what
`"keep"` finds, and below zero: on a label that is the parity of two
few-valued columns, `"keep"` gives +0.79 and `"group"` −0.66 on average with
8 combinations and −0.07 with 120. That is no fault of the split: a model
that has learned each combination's label knows nothing of a combination it
has not met. The `same_features_grouped` warning says so, in the fixed
passage of 5.4.

`validation.n_rows_same_features` is the number of rows, among those split,
that agree with another of them in every feature column, and when it is above
zero one `same_features_grouped` warning says so (2.5; the names are D66's).
With `duplicates="group"`, no entity column and no two rows that agree, there
is nothing to keep together: the split is the random scheme's, row for row,
and `validation.scheme` is `random`. In every other case of this paragraph the
scheme is `grouped`, however few the rows that agree (D61): the interval then
comes from whole units and there is no p-value (step 12). What is pinned is
the following, and not which rows land where:

1. **No unit has rows on both sides of the holdout split.**
2. **Within the training rows, every unit is in the validation part of exactly
   one fold,** whole; the five validation parts are disjoint and together are
   the training rows; a fold's training rows are the other four parts. So no
   fit of a fold sees a row of a unit it then predicts.
3. **The holdout holds at least a quarter of the rows, in whole units, and no
   more than it must (D64, D66).** For regression, with the units in an order
   drawn from the seed:
   - a unit joins the holdout when, with it, the holdout still holds less than
     a quarter of the rows; any other unit is passed over;
   - the holdout is then completed by the smallest unit passed over (the first
     in the order among equals), which takes it to a quarter or past it;
   - every unit the holdout can spare goes back to the training rows: one
     without which it still holds a quarter.

   What follows from that is the contract, and a test can check each part from
   the result alone: the holdout is whole units; it holds at least a quarter
   of the rows; **without any one of its units it would hold less than a
   quarter**; and it holds **less than a quarter plus one unit *u***, where
   *u* is the smallest unit such that the units no larger than it hold,
   together, a quarter of the rows (sort the units by size and add them up
   from the smallest: *u* is the one at which the sum reaches a quarter). With
   units of one size that is a quarter plus one unit, as before D64. With one
   entity of 60% of the rows among entities of five rows, *u* is five rows:
   the large entity is never held out, where the rule before D64 held it out
   whenever it was drawn early, and the holdout was then 70% to 80% of the
   table (the fifth review, finding 6; 0.61 to 0.79 on 14 seeds of 30 in
   10.8).

   For classification the same is done **once for each class**, in class
   order, each on the units of that class, drawing from the one generator in
   that order (D88 point 5): twice with two classes, as before, with identical
   draws. A unit counts with the class that most of its rows hold; **among
   classes with equally many of its rows, the last in class order** (with two
   classes, the positive class on a tie, as before D88). Every statement above
   holds for the units of each class and their rows. That keeps the classes
   as close to balanced across the two sides as whole units allow;
   `validation.stratified` is true.
4. **The folds are as even as whole units allow:** the training units are
   dealt, in an order drawn from the seed, each to the fold that so far holds
   the fewest rows (for classification, of that unit's class, with any number
   of classes: D88 point 5; among equals, the fewest rows, then the first such
   fold). Fold sizes are not pinned beyond that.
5. The split is drawn from the seed, depends on which rows share a unit and
   on nothing else about how units are named, and equals
   `stages.split_random(n, classes, seed, groups)` (2.7).

**A unit of a quarter or more is named (D66).** Take a unit that holds a
quarter or more of the rows it is drawn among: all the rows split for
regression, the rows of the units of its class for classification
(4 x its rows >= those rows). Property 3 leaves it two places, and the
caller is told which:

- **it is kept among the training rows.** It is never taken while the holdout
  is below a quarter, and never chosen to complete it while a smaller unit
  can. The split is sound, and it never tests that unit: one
  `large_group_kept_in_training` warning for each such unit;
- **it is the holdout.** When the units that each hold less than a quarter do
  not, together, hold a quarter, no choice of them completes the holdout. The
  smallest unit of a quarter or more then does, and everything else goes back:
  that one unit is the holdout of its class, whole and alone. It can hold far
  more than a quarter (an entity of 90% of the rows is a holdout of 90%). One
  `large_group_is_holdout` warning says so. No sound split of such a table
  exists, and the tool does not stop for it: the headline is reported, and the
  warning says what it rests on.

Which of the two it is does not depend on the seed. Each warning's message
gives the unit's rows and its share of the rows it is drawn among, and holds
the fixed text of 5.4. With one entity of 60% the first is raised on every
seed; with one of 90% the second; with two of 40% each and five of 4%, one of
each (10.8).

Fewer than six units among the rows split, or fewer than five left for the
folds once the holdout is made: `too_few_groups`. Under the fast
profile, when the cap left rows out and the split of every usable row could be
formed, the error is `fast_profile_too_few_rows` instead, as in step 6. Every
row its own entity is allowed: the units are then the rows, the split is one of
whole units of one row each, and the scheme is still reported as `grouped`,
since that is what the caller asked for. `validation.n_groups_training` and
`validation.n_groups_holdout` count the units on each side.

A class held by the rows of one unit only cannot be on both sides: the run
stops with `one_class`, or with three or more classes `class_missing`, by the
rule at the end of this step.

*Time column (time-ordered scheme).* An entity column does not change the
split: rows are split by their timestamps, as below, and the rows of one
entity are on both sides, earlier ones in training and later ones in the
holdout. The entity column is used for the previous value (step 11). Let the
distinct timestamps in order be
*t*₁ < … < *t*ₘ.

- The **holdout** is the latest whole timestamps that together hold at least
  25% of the rows, the smallest such set: add timestamps from the latest
  backwards until 4 × (rows held) ≥ *n*. Rows sharing a timestamp are never
  separated.
- The **gap** removes the `gap` distinct timestamps immediately before the
  holdout from the training side. Their rows are counted as `dropped_gap`.
- The remaining earlier timestamps are the **training timestamps**. Fewer than
  six before the gap is taken: `too_few_rows`. Fewer than six after:
  `gap_too_large`. (Under the fast profile's cap, see below.)
- The training timestamps are cut into **six contiguous blocks** of timestamps,
  as equal as possible, the earlier blocks taking the extra ones (the cut of
  `numpy.array_split`). **Fold *k*** (1 to 5) validates on block *k*+1 and
  trains on blocks 1 to *k*, less the `gap` distinct timestamps immediately
  before block *k*+1. Those rows are reported per fold as `gap_rows`; they stay
  training rows of the final fit. No training timestamp left before a
  validation block: `gap_too_large`.

`validation.holdout_share` is holdout rows ÷ (training + holdout + gap rows).

**When the fast profile's cap is what left too few timestamps (D20, D46).**
Under `profile="fast"`, when the cap left rows out and the rows kept cannot
form the split for want of timestamps (the cap could keep nothing, step 6; or
fewer than six timestamps stand before the holdout), the tool works out what
this step would do with **every usable row**, as `profile="full"` would, with
the caller's `gap`:

- that split can be formed: `fast_profile_too_few_timestamps`. Its message
  tells the caller to use `profile="full"`, and the advice is true;
- it cannot: the error the full profile would raise there, `too_few_rows` or
  `gap_too_large`. Nobody is sent to a profile that stops too.

So five dates of 600 rows each stop with `too_few_rows` under either profile;
nine dates of 450 rows with `gap=2` stop with `gap_too_large` under either;
and eight dates of 450 rows stop with `fast_profile_too_few_timestamps` under
`fast` and run under `full`. Until D46 all three gave the fast profile's error.
One case is left as it was: when the rows kept do have six timestamps before
the holdout and the caller's gap leaves fewer than six, the error is
`gap_too_large`, whatever the full profile would do.

For classification, a holdout or a set of training rows with one class raises
`one_class`. A fold whose training or validation rows hold one class is not
scored for any configuration, and one `fold_not_scored` warning is raised for
each such fold (D72); if no fold can be scored, `one_class`.

**With three or more classes, a class must be on both sides (D88 point 3).**
After the split, when the holdout holds no row of some class, or the training
rows hold no row of some class, the run stops with `class_missing`. Its
message says which side, names the first such class in class order and how
many classes are missing there, and says what would run: the table without
the rows of that class, or with them merged into another class. The headline
is never an average over the classes the holdout happens to hold. A fold is
scored when its training rows hold every class and its validation rows hold
every class; otherwise it is not scored for any configuration, with one
`fold_not_scored` warning for that fold, whose message says "its training or
validation rows lack a class". When no fold is scored: `class_missing`, whose
message says that no fold holds every class in its training and its
validation rows. With two classes the rule and the messages are those of the
paragraph above: `one_class` stays the error of a binary run. Under the random
scheme a class of at least 10 rows is always on both sides, by the
stratification; the stop arises under the grouped and the time-ordered
schemes, where whole units or whole timestamps decide (a class that ends
before the holdout begins, for one).

**A time-ordered holdout far above a quarter is named (D77 point 6, D78 point
7).** The holdout is the latest whole timestamps that make a quarter, so a
timestamp that holds many rows can make it far more: when the last date of a
table holds 60% of the rows, that date alone is the holdout, and the models
learn from the 40% before it (the seventh review, finding 3). **When the
holdout holds half of the rows split or more** (the training, gap and holdout
rows: `rows.training` + `rows.dropped_gap` + `rows.holdout`), one
`holdout_far_above_quarter` warning says so. Its message holds the holdout
rows and the rows split as `H of the N rows`, both whole numbers in digits,
the share as a percentage, the rows of the holdout's earliest timestamp, and
the fixed passage of 5.4. Nothing else changes: the split is the split, and
the warning is a statement about it. Under the grouped scheme
`large_group_is_holdout` says the like of one unit, and was the model. The
cut-off of one half was measured (10.11): on tables whose last timestamp
holds from 0.2 to 0.7 of the rows the warning is raised exactly when that
share is one half or more; on tables of 8 to 40 equal timestamps, whose
holdouts hold 0.25 to 0.33 of the rows, never; and on no run of the gate
before this pass.

**8. The leak screen (D11, D24, D30, D74, D76, D77, D78, D85, D88), on training rows only.** For
each feature column, in file order, the first rule that applies decides:

1. *Filled in for one class and empty for the other* (classification only): on
   the training rows, the column is missing for more than 95% of one class and
   less than 5% of the other. Excluded, leak rule `missing_by_class`. With
   three or more classes (D88 point 4): missing for more than 95% of the rows
   of one class and for less than 5% of the rows of another; that is, the
   largest share of missing cells among the classes is above 0.95 and the
   smallest below 0.05. A class with no training row cannot arise (step 7).
2. *On its own it predicts the target almost perfectly*: the column's
   single-column cross-validated skill, as rule 2 reads it (below), is at
   least 0.98. Excluded, leak rule `predicts_target`.
3. *On its own it predicts the target strongly* (D30): the same skill, with
   every row scored, is at least 0.90. The column **stays a feature**, with a
   `strong_single_column` warning that names it, so that the caller can check
   it is known before the outcome. Where that skill has a value and is below
   0.90, the tier has a second reading, of the column's order (D76; below),
   which raises the same warning and excludes nothing. With three or more
   classes the tier has a third reading, of each class (D88 point 4; below).

A column that none of the three applies to stays a feature without comment. A
column excluded by rule 1 is not measured, and no excluded column gets a
`strong_single_column` warning.

**The measurement.** Single-column skill is measured with the **five
folds of step 7** (D24; so under time order it respects time, and no holdout
row is involved), which are the selection folds unless the caller asks for
another number of those (D111). In each fold the column is read on the fold's training rows
and predicts its validation rows; the predictions of all folds are pooled,
fold after fold, and skill is computed over the pooled rows. A fold that is
not scored (step 7) takes no part.

*The readers (D74, D77, D88).* A column is read by a tree and, beside it, by
one or
two other readers. The column's skill is that of the best of them: the
highest skill. With three or more classes each reader gives every pooled
validation row one probability for each class, a class that the reader's fit
did not hold getting 0 (D88 point 4).

- **The tree,** for every column: a decision tree (`max_depth=6`,
  `min_samples_leaf=5`, `random_state=seed`), a classifier or a regressor by
  the task, fitted on that one column. A numeric column is used as it is,
  missing values left missing; a categorical column as whole-number codes of
  the sorted levels of the fold's training rows (levels as step 5 defines
  them: the stripped text), with −1 for an unseen level. With three or more
  classes it is the same tree, read by its `predict_proba`.
- **A straight line,** for a numeric column of a regression (below). A tree
  predicts the mean of a leaf, so it cannot follow a target beyond the range
  of the rows it was fitted on, and it sees no split in a column whose values
  differ by less than about 1e-7 (section 9). With the tree alone an exact
  rescaled copy of a random walk stayed a feature under time order on 30 of
  30 tables, and so did a copy scaled by 1e-9 under every scheme (10.10).
- **The column read directly,** for a numeric column of a classification. A
  leaf of at least five rows cannot hold a class that has fewer than five
  rows among a fold's training rows, so the tree could not follow an exact
  copy of such a target (section 9). The direct reader is a tree of one split
  with no minimum leaf, `DecisionTreeClassifier(max_depth=1,
  min_samples_leaf=1, random_state=seed)`, fitted on the column as it is, and
  its probability of the positive class. **With three or more classes it is a
  tree of at most as many leaves as there are classes, with no minimum leaf
  (D88 point 4):** `DecisionTreeClassifier(max_leaf_nodes=<the number of
  classes>, min_samples_leaf=1, random_state=seed)`, fitted on the column as
  it is, and its probability of each class. A tree of one split has two
  leaves and cannot rank three classes on an exact copy. The two-class
  constructor is unchanged.
- **The column read by its levels (D77 point 3, D78 point 5),** in both
  tasks, for every categorical column and for a numeric column of few
  distinct values: one whose training rows of step 7 in which it is not
  missing number at least five for each distinct value among them. For each
  validation row, the reader predicts **the mean target of the fold's
  training rows that hold the row's level**: in a classification the share of
  the positive class among them, and with three or more classes the share of
  each class among them (D88 point 4). A level is, for a categorical column, the
  stripped text of step 5, `(missing)` being a level like any other; for a
  numeric column, the value, a missing cell being no level. **A validation
  row whose level the fold's training rows do not hold is not scored by this
  reader:** its skill is measured over the pooled rows it scores, against the
  same baselines as every reader, the lower counting, and rules 2 and 3 read
  it as below, over those rows. **The reading has a value only when at least
  20 pooled validation rows are scored and, in a classification, at least 10
  of each class are, or every pooled validation row of that class is;** with
  three or more classes that floor holds for each class, and the scored rows
  must also hold every class (D88 point 4); with
  fewer, or where a baseline's squared error over the rows it scores is zero,
  it is no reader of that column, and the others decide. A categorical column
  of a classification was read directly until D77, an unseen level being
  given its fold's share of the positive class; this reader takes the place
  of that reading. A categorical column of a regression was read by the tree
  alone, on codes of its sorted level names.

*Why levels, and why unseen levels are not scored.* A column that is the
target cut into 24 or 30 bands, with labels in random order, is noise to a
tree on codes of its sorted labels: it was kept, often in silence, with the
headline at 0.95 to 1.0 (the seventh review, finding 1), and a numeric code of
the target likewise, in both tasks. Read by its levels it is excluded on
every table from 16 bands up under the random scheme, and on most beside
entities (10.11); coarser bands are weaker columns, and under time order the
latest rows' levels are not the earlier rows': section 11 says what becomes
of them (D78 point 4, D80 point 3). An unseen level given the baseline's prediction, as CP10 first
worded it, scores rows that the reading knows nothing of: 24 battery pairs
failed so (D78). Leaving them out needs a floor, because a classification
then reads noise perfectly on a few rows: with one to four scored rows of
the rarer class a noise column read 1.000; with the floor, none of 16,836
noise columns was excluded or warned about (10.11).

**A column of codes is judged like any other (D78 point 6).** A column that
names the entity each row belongs to, where each entity holds one value of
the target, predicts the target from its levels as a coded copy does, and
the screen cannot tell the two apart. It is excluded by rule 2 like any
column that predicts the target at 0.98, and the `suspected_leak` message of
a column read by its levels holds the fixed sentence of 5.4 that tells the
caller to declare it as `group_col` if that is what it is.

*The line (D74)* is fitted so that a few rows cannot move it. Take the fold's
training rows in which the column is not missing, sorted by the column's
value and, among equal values, by the target. With *n* such rows and
*m* = ⌊*n*/2⌋, the row at position *i* is paired with the row at position
*i* + *n* − *m*, for *i* = 1 to *m*: the lower half with the upper half, in
order, and with *n* odd the middle row is in no pair. A pair whose two values
of the column are equal has no slope; any other pair has the slope
(difference of the targets) ÷ (difference of the values). **The slope of the
line is the median of the pairs' slopes, and its level the median of
target − slope × value over all *n* rows;** the median of an even number of
values is the mean of the middle two. For a validation row the line predicts
level + slope × value. It predicts **the fold's training mean** (the mean
target of all of the fold's training rows) for a validation row in which the
column is missing, and for every validation row when there is no line: fewer
than two rows with the column present, no pair with a slope, or a slope or a
level that is not finite. If a prediction of the line, or its squared error
over the pooled rows, is not finite, the line is no reader of that column
and the tree reads it alone.

*Skill.* In a classification it is 2 × AUC − 1 of the pooled predictions of a
reader, ties sharing their rank; with three or more classes, 2 × `roc_auc_ovr`
− 1 of the reader's pooled probabilities over the rows it scores, the mean of
the classes' AUCs against the rest (step 11; D88 point 4). Rules 2 and 3 read
that one number against 0.98 and 0.90, as in a classification of two classes.
In a regression it is measured **against
every baseline of the screen, and the lower value counts**: 1 − (the sum of
the reader's squared errors ÷ the sum of the baseline's squared errors), over
the pooled rows that are scored. The baselines are each fold's training mean
and, under time order, the previous value of step 11: with no entity column
the mean target of the timestamp `gap + 1` distinct timestamps before, with
unique timestamps and with repeated ones (D74); with an entity column each
entity's own, a validation row whose entity has none being given its fold's
training mean in its place (D57). So the lag of a persistent series is
measured against the baseline it must beat, and is not excluded as a leak
for being as good as the previous value.

**Two readings of one measurement (D74).** Rules 2 and 3 read the same pooled
predictions, and differ in which rows are scored:

- **rule 3 scores every pooled row,** and the first reading of its warning
  rests on that number;
- **rule 2 leaves unscored the rows that are missed by most.** With *n* pooled
  rows and *k* = ⌈0.01 × *n*⌉, at least 1: the *k* rows with the largest
  squared error of the reader, and the *k* rows with the largest squared
  error of the baseline, are not scored; the two sets may share rows. Among
  rows of equal error the earlier in the pooled order goes first. This is
  done for each reader against each baseline, and the lower value counts for
  the reader, as above. When 2 × *k* is not less than *n*, every row is
  scored.

One row in a hundred can carry most of a squared error. Scored, such a row
hides a copy of the target in which a few cells differ, and it hides every
copy when the row's own target is wild: with one target cell of −999 beside
a rescaled copy, the copy was excluded on 5 to 13 of 30 tables, and on none
under time order, where it is now excluded on 30 of 30 (10.10). In a
classification the two readings are one number: ROC AUC is a count of ranks,
no row carries a share of it, and nothing is left unscored or set aside.

**Rows whose target is wildly off are set aside from the whole screen
(D74),** in a regression. A training row is marked by either of two readings,
one for each baseline, both made with medians, so that the row cannot hide
behind what it does to a mean:

- its target lies more than 10 median deviations from the median target: with
  *c* the median target of the training rows and *s* the median of
  |target − *c*| over them, the row is marked when |target − *c*| > 10 × *s*;
- where the previous value is a baseline of the screen, its target lies more
  than 10 median steps from its previous value: with *s* the median of
  |target − previous value| over the training rows that have a previous
  value, such a row is marked when |target − previous value| > 10 × *s*.

A reading whose *s* is zero marks no row. Both are made over all the training
rows of step 7, the rows of the final fit. **The rows marked by either are
set aside when they are at most 1% of the training rows:** at most
⌊0.01 × the training rows⌋ of them, and never fewer than one row is allowed.
A row set aside is in no fold's training rows and in no fold's validation
rows for the screen: in no mean, no tree, no line, no reading by levels, no
baseline and no sum. A fold that is left with no training row or no
validation row by it takes no part in the screen. **When more rows are
marked than that, none is set aside (D77 point 5, D78 point 7):** that many
rows far off are the shape of the target, a long tail, and not a stray cell.
Rule 2 still leaves its rows unscored, as above, and **its reading is also
taken against each fold's training median,** a further baseline that gives
every validation row the median target of its fold's training rows, the
lower value counting as against every baseline. Rows far off cannot move a
median: so a column of noise that fits a few of those rows is not excluded
for beating a mean that they drag away from every other row, as it was
beside a target with 1.2% to 1.5% of its cells set to −999 when the median
was left out (10.11). Rule 3 and the order reading score every row, as
always. Until D77 rule 2 then scored every row as well: a few changed cells
of a copy of a long-tailed target were most of the copy's error, and a copy
with five cells changed by several of the target's daily steps, by a factor
of 1.5 or to another row's value was warned about and kept on 22 of 24 real
tables, with headline skill 0.89 to 1.00 (D77 point 5). Such a copy is now
excluded at every size of change, up to the 1% of rows the rule leaves
unscored (10.11).

The check of "Numbers that are not finite", rule 2, comes before this: when a
baseline's squared error over the pooled validation rows, every row in, is
not finite, no row is set aside and the run stops with `non_finite_score`. A
target cell too large for squared error is never set aside to let the run go
on.

**When a baseline's squared error over the rows scored is exactly zero, the
reading has no value (D36),** for whichever reader: the rule that reads it
does not apply. A column whose reading with every row scored has no value
stays a feature and gets no warning, by any reading of rule 3; its rule 2
reading then has no value either, since leaving rows out cannot make a sum of
zero positive. So an exact copy of the target on such a table is named by no
rule (section 11). When a baseline's pooled squared error, or the tree's own
for a column, is not finite, the run stops with `non_finite_score` (D44;
"Numbers that are not finite", rule 2): a number that is not finite is never
read as "not flagged".

**The second reading of the warning tier: the column's order (D76).** A tree
and a line both miss a column that follows the target without being a
straight line of it, and a copy of the target with a few cells changed. D74
first had each column read with the chosen model as well, for the warning
only; measured under time order, that reading stayed silent on 29 of 30
copies with 2% of their cells altered and on 27 to 30 of 30 curves of the
target (D76; 10.10). So a column is read by its order instead. That reading
is taken of:

- a **numeric** column of a **regression**, under every scheme;
- that rule 2 did **not exclude**;
- whose skill with every row scored **has a value and is below 0.90.** A
  column that the first reading warns about is not warned about twice. And a
  column whose single-column skill cannot be computed is flagged by no rule
  (D36, above): the order reading is a reading of rule 3, and does not apply
  to it either.

Take the training rows in which the column is not missing. **Rows of equal
column value are never put in the target's order (D77 point 4, D78 point
7).** For each two neighbouring distinct values of the column, *v* and the
next larger *w*, every row that holds *v* is compared with every row that
holds *w*: the share of those comparisons in which the target is higher in
the row of *w*, and the share in which it is lower (an equal target counts in
neither). Each of the two is averaged over the neighbouring pairs of values,
each pair counting once however many rows it holds, and the **share against
the order** is the smaller of the two averages. It is 0 when the target rises
with the column without exception, or falls with it without exception. With
fewer than 20 neighbouring pairs of values (21 distinct values) it has no
value. On a column whose values are all distinct it is the reading D76
built. Until D77 the rows were sorted by the column and, among equal values,
by the target, and neighbouring rows were compared: inside each run of equal
values the target then rose, and a column of noise with repeated values
(`age` and `s6` of scikit-learn's diabetes table; noise rounded to one
decimal place; a whole number from 1 to 40) read as one the target follows,
and was warned about (the lead's real-data run of the eighth pass, finding
1). One point for each distinct value, the mean target of its rows, was
measured and not adopted: on large tables the means of an honest weak column
rise with it almost without exception (10.11).
The column gets the `strong_single_column` warning when both of these hold:

1. its share against the order has a value and is **at most 0.10**;
2. **the target does not follow its own previous value as closely.** Where the
   previous value is a baseline of the screen, the same share is computed
   with each row's previous value in the column's place, over the training
   rows that have one, and read in the same way: the condition holds when that share is above 0.10, or
   has no value. Where there is no previous value (no time column) the
   condition always holds.

Condition 2 keeps a steadily rising target quiet. Where the target follows
its own previous value that closely, as a running total does, every column
that moves with time is in the target's order, its own lag first of all: on
a running total the lag was warned about on 0 of 30 tables (10.10). **The
reading is a warning and nothing more:** the column stays a feature, with a
null `reason` and `leak_rule`, and nothing is excluded for its order at any
share. The rows set aside from the first reading are not set aside here:
every training row counts. Under this reading the message holds the share as
a percentage (section 11); its other words are open, as under the first.

**The third reading of the warning tier: each class (D88 point 4).** With
three or more classes rules 2 and 3 read the mean over the classes, and a
column that gives one class away can sit far below 0.90 on that mean: a flag
that is 1 for the rows of one class of three tells that class from the rest
perfectly, and cannot tell the other two apart at all. So, for the better
reader (the reader
whose skill is the column's skill; among equals the first in the order tree,
direct, levels), each class's own skill is taken: 2 × its ROC AUC against the
rest − 1, over the pooled rows the reader scores. When the column is not
excluded and is not warned about by rule 3, and some class's skill is **0.98
or more**, the column is kept with one `strong_single_column` warning of a
third form. Its message names the column, the class with the highest such
skill (the first in class order among equals), that skill and the skill over
all classes, e.g. "'west_flag' on its own tells class 'west' from the rest
with skill 1.000 on the training rows (0.463 over all classes). It is kept as
a feature; check that it is known before the outcome." **It excludes
nothing:** one class that an honest column separates cleanly is common, as a
species by one measurement, and the binary rule's cost, the exclusion of a
strong honest column, is not paid once for each class (D88, "Alternatives").
With two classes there is no such reading: a class's skill against the rest
is the column's skill.

**Everything else in this step is as for a classification of two classes**
with three or more (D88 point 4): no rows are set aside, there is no order
reading, `columns[].leak_rule` is as above, and the `suspected_leak` message of
a column read by its levels names `group_col`.

**The previous value exists for every row it is asked for.** Under time order
with no entity column, the first validation block starts at least `gap + 1`
timestamps after the first training timestamp: step 7 stops with
`gap_too_large` otherwise. So every row of every validation block, and every
holdout row, has a timestamp `gap + 1` timestamps before its own, here and in
step 11, with unique timestamps and with repeated ones (D74). There is no
rule for a row without one, because there is no such row: an implementation
that meets one has a defect in its split or its baseline and must fail
loudly. It may not drop the previous-value baseline and carry on with the
training mean. (With an entity column a row whose entity has no earlier row
is an ordinary case with a rule of its own, above and in step 11: that is a
fact about the data, not a defect. And a training row with no previous value,
at one of the first `gap + 1` timestamps, is simply left out of the two
readings above that need one.)

A column excluded by rule 1 or 2 gets role `excluded`, reason `suspected_leak`,
its `leak_rule`, and a `suspected_leak` warning. It reaches no model. If no
feature is left: `no_features`, its message naming every excluded column with
its reason (2.4). A column kept by rule 3, by any of its readings, has role
`feature`, a null `reason` and a null `leak_rule`, and reaches the models
like any other: it still drives the headline, because the tool cannot tell a
near-leak from a very strong real feature (D33). The warning asks a question;
it does not accuse. With a sharper screen, more columns that honestly predict
98% or more of the target are excluded (D76): a feature drawn afresh in every
row that explains 99% of the target's variance was excluded on 30 of 30
tables of 100 and of 200 rows under time order (10.10). That is what the
caller's override is for.

**A column the caller names `"feature"` is never excluded by the screen (D76
point 5, D90).** It is read exactly as every feature is: the same rows, the
same readers, the same baselines. Where rule 1 or rule 2 would exclude it:

- it keeps the role `feature` and a null `reason`, and `columns[].leak_rule`
  holds the rule that applied, `missing_by_class` or `predicts_target`, the
  first that applies, as for an excluded column. **The verdict is recorded;
  the caller overrules it;**
- exactly one `leak_screen_overridden` warning names it, its message holding
  the rule's name and the word `roles`. No `suspected_leak` warning names
  it;
- none of the readings of the warning tier is asked for it (rule 3, the
  order reading, the class reading): it gets no `strong_single_column`
  warning. Those readings are for a column the screen keeps of its own
  accord;
- it reaches the models like any feature, and every later step treats it as
  one: the copies of step 8a, the statement of step 12a, the near-perfect
  warning, which names it when the headline rests on it;
- under `duplicates="group"`, the stop of step 8a for a column the screen
  removes (D69) is for a column it excludes. A column kept by the override
  is not excluded, and causes no such stop.

Where neither rule applies to it, the column is treated as any feature is:
a null `leak_rule`, and the warning tier asked as usual. **Every column the
caller does not name `"feature"` is screened as before:** one override does
not switch the screen off for another column. A column the caller named
`"excluded"` is not read by the screen at all (step 5). If the kept column
is a leak, the headline is the leak's: only this warning and, at 0.98 or
more, the near-perfect warning say so (11).

Known limits (D31, D76). **A lag in a panel with no entity column.** With
repeated timestamps and `group_col=False` the previous value is the mean
target of the timestamp before, over every series at once (step 11; D74).
That says little of any one series, so a lagged level of a persistent target
is still excluded by rule 2: on the gate's `panel` under `group_col=False`,
on 30 of 30 seeds, before D74 and after (10.10). With the entity column
declared the limit is gone. **A lag with no time column.** Under
`time_col=False` there is no previous value at all, and a column that holds
the target's last value predicts a persistent target almost perfectly: it is
excluded as a suspected leak. That is the rule applied as written (D76 point
4), and the line has made it sharper (section 11, with generated table 859).
**A copy of the target with noise** above 1% of the target's spread under
time order, and what else the screen does not see, is in section 11 too.

**8a. Count the holdout rows that have a copy among the training rows (D49,
D53).** Whenever there is no time column: under the random scheme and under
the grouped scheme alike (D61). A declared entity column does not switch the
rule off: copies that sit in different entities on both sides of the split
are counted like any others. The headline is computed on rows no fitted step has
seen; a holdout row whose exact copy sits among the training rows has been
seen in all but name, and a model that can recall a row scores on it. On pure
noise with every row present twice the third review measured skill 0.918,
p = 0.001, under the full profile, against 0.009 without the copies.

**Which columns are compared (D90, D91).** Every column with the role
`feature`, as below. A column the caller excluded is not a feature, and is
not compared. A column the caller forced in against the rule for dates
written as whole numbers or an identifier rule is a feature, and is
compared: since it usually differs from row to row, rows written twice then
stop being copies, and this step finds none. The run goes ahead, and one
`copies_rule_bypassed` warning says how many holdout rows have a copy once
such columns are left out (step 5, "A column forced in can hide copies").

**What this step does not see (D56, D60).** A copy is an exact copy. A row
that differs from another in any feature column at all (one added column of
unique values, a batch number, a value changed by 1e-9) is not a copy, and is
not detected in this version: on the real-data run, noise with every row twice
and such a column was reported at skill 0.35 to 0.44. A broader screen was
designed and measured in the fifth pass and not adopted, because on real
tables it stopped clean data (D60; `docs/measurements/CP6/`); it is the first
item of the next pass. Until then **the control is the caller's:** when the
caller knows which rows belong together (one customer, one patient, one
measurement written twice), `group_col` names the column that says so, and
the rows of one entity are kept on one side whatever their other columns hold
(step 7). A copy of a row altered in every column cannot be told from a
different row by any tool.

- **A copy.** A holdout row has a copy when some training row has **the same
  value in every feature column and the same target**. The feature columns are
  those with the role `feature` once the leak screen is done: an excluded
  column (an identifier, a date, a suspected leak) plays no part, so two rows
  that differ only there are copies. The rows are the training and holdout
  rows of step 7, after any row cap.
- **How values are compared.** As a seam-supplied step is handed them (2.6),
  so a test can count for itself:
  - a numeric feature as 64-bit floats. Two missing cells are equal, a missing
    cell being an empty, coerced, infinite or too-large one (step 5). `0.0`
    equals `-0.0`. `1`, `1.0` and the text `1.00` in a column read as numeric
    are equal. Whole numbers above 2⁵³ are compared as the floats a model is
    given, so two rows that differ only in such a value, by less than a float
    can hold, are copies: no model could tell them apart (step 5 counts the
    distinct values of such a column exactly; this step asks what a model
    sees);
  - a categorical feature by its level: the text without the white space
    round it, and `(missing)` for an empty cell. `red` equals ` red `; `red`
    does not equal `Red`;
  - the target as step 4 reads it: the class for classification (so `yes`
    equals `yes `), the number for regression.
- **The count and the share are always reported** when there is no time
  column, under the random and the grouped scheme:
  `validation.n_holdout_copies`, the number of holdout rows that have a copy,
  and `validation.holdout_copy_share`, that number ÷ the holdout rows. Each
  holdout row counts once, however many copies it has. Under time order both
  are `null`. They are plain numbers: a run that goes ahead always carries
  them, whatever `duplicates` was (D60).
- **The rule (D53).** It is met when **more than 1% of the holdout rows, and
  at least 10 of them, have a copy**: `n_holdout_copies ≥ 10` and
  `holdout_copy_share > 0.01`. Both are needed. Ten copies in a holdout of
  1,000 rows are exactly 1% and do not meet it; eleven do. Nine copies in a
  holdout of 100 do not meet it, though they are 9%: below ten rows a count
  cannot tell coincidence from duplication, which is the reasoning of the
  10-rows-of-a-class floor (4.2).
  - Met, `duplicates="error"` (the default): the run stops with
    `holdout_copies_in_training` (2.4). Nothing is written. The message says
    when each answer fits, `"keep"` first, in the fixed words of 5.4 (D62,
    D66): `duplicates="keep"` when the repeated rows are different cases that
    look alike, as in a table of few-valued columns; `duplicates="group"` when
    they are one case recorded more than once; or remove the repeated rows.
  - Met, `duplicates="keep"`: the run goes ahead exactly as it would have
    before D49, and one `holdout_copies_kept` warning says the headline may be
    inflated.
  - Met, `duplicates="group"`: the run stops. It can be met there only after
    the leak screen has excluded a column, and the wider rule below has then
    already stopped the run.
  - Not met: the run goes ahead under any of the three values, the count and
    the share are reported, and no warning is added for them. The
    `duplicate_rows` warning of the loaded table stands as it was (2.5).
  `input.duplicates` records the value the caller passed, under every scheme.
- **`duplicates="group"` (D57, D62).** Step 7 has already kept together the
  rows that agree in every feature column. A copy agrees in every feature
  column and in the target, so every copy sits in one unit with its original:
  here the count is normally zero, `n_holdout_copies` is 0 and
  `holdout_copy_share` 0.0, and that is how the output shows it. **The count
  itself is unchanged by D62:** a copy is still a row equal in every feature
  and the target, under every value of `duplicates`.
- **`duplicates="group"` and a column the leak screen removes (D69, D72; the
  sixth review, finding 2).** The units of step 7 are formed on the feature
  columns of step 5, before the split; the leak screen comes after it. When
  the screen excludes a column, two rows that differed only in it now agree
  in every feature that is left, and they may be on opposite sides: what
  `"group"` promises no longer holds. On the gate's `few_valued` with a
  column that copies the label, the units were the rows of one branch and one
  class; with the copy excluded, a held-out unit had only the other class of
  its branch among the training rows, and noise scored −0.81 to −1.00, with
  no holdout row counted as a copy, since the two classes differ in target.
  So, whenever the screen has excluded at least one column: **if any holdout
  row agrees with a training row in every feature column that is left,
  compared as above and whatever their targets, the run stops with
  `holdout_copies_in_training`.** There is no threshold: one such row is
  enough, the share and the count of the copies rule play no part, and
  nothing is written. The units cannot be formed again after the screen,
  which was fitted on the training rows of the first split (D69). The message
  holds the number of such holdout rows and the number of holdout rows, the
  share, the words `keep` and `group`, the name of every column excluded as a
  suspected leak, the first fixed passage of 5.4, and, like every message of
  this error, the name of a column excluded as `datetime` under
  `time_col=False` with the text `time_col`; it tells the caller to remove
  the excluded column or columns and run again. When the screen
  excludes nothing, the units were formed on the very features that reach the
  models, and there is nothing to ask. **So in every finished run under
  `"group"`, no combination of the values of the columns with the role
  `feature` is on both sides of the split:** a count the judge makes for
  itself from `predictions.csv`, `columns` and the source (5.3, rule 10).
  Until D69 only rows that had become copies, target and all, were counted,
  and only above the rule of 1% and ten rows.
- **When it is judged.** After the leak screen and the `no_features` check,
  and **before any preprocessing or model is fitted** (step 9). A run that
  stops here has fitted nothing but the screen's own trees, and a table that
  would also fail every model stops with this error (2.4). The baselines of
  step 11 are scored earlier ("Numbers that are not finite", rule 1), so a
  target too large for squared error still stops with `non_finite_score`.
- **`duplicates="keep"` changes nothing else.** The same rows, split, folds,
  models, predictions and numbers as `"error"` gives on a table that does not
  meet the rule; only `input.duplicates` differs.
- **Under time order the rule does not apply (D49),** and `duplicates` has no
  effect: rows at different times are different observations even when their
  values agree, and rows at one timestamp are on one side of the split. No
  count is made.
- **When a date column is excluded (D53, D58).** A column excluded as
  `datetime` takes no part in the comparison, so rows that differ only in
  their date are copies, and a table of repeated measurements can stop here.
  That is reached only when the caller has passed `time_col=False`: with
  nothing said the same table stops earlier, at step 5, with
  `time_order_undeclared` (D63). The copies error's message then names each
  such column and says that under `time_col` the rule does not apply. A
  column of dates written as whole numbers is such a column (rule 2a; D66).

A table of a few categorical columns and no other feature will often meet the
rule with no row repeated by mistake: with twelve combinations of levels,
every holdout row has a training row like it. That is what `"keep"` is for
(D49), and why the message of the stop names it first. `"group"` on such a
table makes each combination a unit: twelve combinations are twelve units,
which is enough to split and too few for an interval (step 12; 11, "Known
limits").

The cut-off of 1% and the count of 10 were measured (10.6): over 30 data seeds
every dataset of the gate, and the README's example table, has no holdout row
with a copy, and a table with 5% or more of its rows repeated meets the rule
on every seed.

**Preprocessing, fitted on the rows of each fit only (D3).** One preprocessing
is fitted for each fit, on that fit's training rows, and applied to the rows it
predicts:

- numeric features: missing values (including coerced, infinite and too-large
  cells: step 5) are replaced by the median of the fit's training rows (0 if
  the column is all missing there), then standardised with the mean and
  standard deviation of the fit's training rows (a zero deviation is read as
  1). Every value left after step 5 is within ±3.4028234663852886e+38, so the
  mean and the deviation are always finite: a zero deviation is the only
  special case, and there is none for a deviation that is not finite (D48);
- categorical features: a missing value is the level `"(missing)"`; one-hot
  columns for the levels seen in the fit's training rows, at most the 30 most
  frequent (ties by level text); any other level is all zeros. The levels are
  those of step 5, the stripped text, so `red` and `red ` fill one column.

The same preprocessing serves every model family. `n_imputed` of a feature is
the number of its missing cells among the training and holdout rows.

**9. Select by the folds inside the training rows, five by default (D8, D16,
D88, D92, D111).** The
iteration cap of every fit of this step and of the final fit is the caller's
`max_iter` (2.1; 4.1 says which models it reaches), and a configuration one
of whose fits here, in the final fit of step 10 or in the fallback of D38
did not converge is named by the one `not_converged` warning (2.5). For
each configuration of each family that runs (the caller's `models`, or the
profile's default set: 2.1 and section 4.1), in family order then grid order
(for a family the caller's `params` set, the order of 2.8),
and for each scored fold: fit the preprocessing and the model on the fold's
training rows, predict its validation rows, and score them: ROC AUC for
classification, mean squared error for regression. `cv_mean` is the mean over
scored folds and `cv_std` their sample standard deviation. With three or more
classes each scored fold is scored with the metric of the headline,
`roc_auc_ovr`, on that fold's validation rows (step 11); a fold is scored only
when its training and its validation rows hold every class (step 7), and
`cv_mean`, `cv_std`, the ranking and the tie rule are as for two classes (D88
point 2).

**The rows of a fit are handed over in a pinned order (D74 point 4):** under
time order, in time order, the rows of one timestamp in file order; otherwise
in file order. That holds for every fit of this step and for the final fit of
step 10: for the preprocessing, for a step supplied through the seam and for
the model alike (2.6). A model that draws its rows by position, as a forest
does, depends on it. Until D74 the order was open: the application handed
over file order and the reference time order, and on 6 of 755 generated
tables under time order the chosen configuration or the headline differed
between two builds that were both correct.

For a regression, each configuration also records the largest row of its
squared error over the validation rows of the scored folds: `largest_row_share`
and `largest_row` of its record (step 11; D74).

A configuration whose fit or prediction raises on a fold is recorded with
status `failed`, the error text and a `model_failed` warning. All of its
fold scores are null, and so are its `cv_mean`, its `cv_std` and its two
largest-row values: it loses the scores of the folds it had got through.
That is an accepted limit (D43): a first-pass test requires it, and D38
covers only a failure after the choice.
It is never dropped from the table and never chosen. All failing:
`all_models_failed`.

**A configuration is failed in exactly the same way when a number it gives is
not finite (D44):** a prediction for a fold's validation rows that is infinite
or not-a-number, or a fold score that is. Status `failed`, an error text that
says which, a `model_failed` warning, every fold score null, a null `cv_mean`
and `cv_std`, never chosen. A score that is not finite is never written as
null beside the status `fitted`, and such a configuration can never be chosen.

**What can fail a configuration, and what cannot (D57; the fourth review,
finding 5).** A configuration is recorded as failed for what the model does
and for nothing else: making the estimator, its `fit`, its prediction, and
the reading of what it handed back (the shape of 2.6, and the check that every
value is finite). A fold score that is not finite fails it too, as above. The
tool's own arithmetic on a fold is not part of it: if scoring finite
predictions of the right shape raises, that is a fault of the tool, and the
run ends with that exception as any defect does. It is never caught and
written into the models table as if the model had failed, where every
configuration would fail alike and the run would end in a misleading
`all_models_failed`. The same boundary holds in step 10. This paragraph is the
contract for a builder and has no test of its own: no input reaches the tool's
scoring with predictions that are not already one finite number for each row.

The configurations that have a `cv_mean` are **ranked**, best first: the
highest ROC AUC (with three or more classes, the highest `roc_auc_ovr`), the
lowest squared error. Ties go to the earlier family, then
the earlier grid position. The first in the ranking is chosen.

**Where the folds cannot choose, no choice is made (D74 point 6).** Under the
grouped scheme the training rows and the validation rows of each of the
folds are counted; when some fold has fewer than 50 training rows and fewer
training rows than validation rows, every fold is still scored and reported,
the configurations are ranked in configuration order, and one
`selection_not_made` warning is raised.

Read with the rest of this step, that sentence means:

- the counts are `validation.folds[].training_rows` and `validation_rows`, of
  all the folds, scored or not. The condition is on one fold: its training
  rows are fewer than 50 **and** fewer than its validation rows. One such
  fold is enough. It arises when one unit, or the units dealt to one fold,
  hold nearly all of the training rows (step 7, property 4): that fold trains
  on the few rows that are left, and the other four validate on those same
  few rows;
- "configuration order" is family order, then grid order (4.1), among the
  configurations that have a `cv_mean`. So the ranking no longer reads the
  fold scores, and its first configuration is `linear-0` when that one did
  not fail during selection;
- nothing else changes. Every fold is fitted and scored for every
  configuration, as ever, and the leak screen reads its five folds.
  `fold_scores`, `cv_mean`, `cv_std` and the largest-row values of every
  record are what was measured; `cv.chosen_mean` and `cv.chosen_std` are
  those of the configuration chosen, which need not have the best mean in
  the table;
- **D38's fallback follows the same order.** The ranking of this step is the
  order in which step 10 tries the configurations. So when the first
  configuration fails on the final fit, the next one in configuration order
  that has a `cv_mean` is tried, and so on: not the next best by `cv_mean`.
  In a finished run every record of `models` before the chosen one has
  status `failed`;
- the rule is asked under the grouped scheme only, whether its units are
  entities or sets of rows that agree under `duplicates="group"`. Never under
  the random scheme, whose folds are even, and never under time order, whose
  first fold is small by design and validates on about as many rows as it
  trains on.

On the gate's `dominant_entity` (one entity of 1,490 rows, kept among the
training rows, and 255 of two) one fold validates on the large entity and
trains on ten rows, and the other four validate on those ten rows between
them. Chosen there, the tree won on 2 of 30 tables and was reported at skill
−0.87 and −0.81 on noise; with no choice made the linear model is used on 30
of 30, at −0.012 to +0.003. Leaving the ten-row fold unscored, which is where
the change began, changed the choice on none of the 30 tables, since the four
folds that are left validate on ten rows in all, and it raised the largest
single-column skill of a noise column in the leak screen from 0.20 to 0.62
(10.10).

**10. Refit the chosen configuration on all training rows, and predict the
holdout with it (D38),** with its preprocessing fitted on all training rows.

If that fit or that prediction raises, or the prediction holds a value that is
not finite (D44), the configuration was chosen in vain.
It gets status `failed`, its error text and a `model_failed` warning, and its
`chosen` stays false. Its `fold_scores`, `cv_mean`, `cv_std` and largest-row
values **stay as they were measured**: the table reports what was tried. The
next configuration in the ranking of step 9 is then chosen and tried in the
same way, and so on: the next best by `cv_mean`, or, where step 9 made no
choice, the next in configuration order (D74). If
none is left: `all_models_failed`, its message carrying each error text.

The holdout plays no part in the choice, **however many settings the caller's
`params` asks for (D108):** the best of many on the rows the headline is
scored on is a headline made of luck. Of sixty settings of a tree on noise,
the one that does best on the holdout scores +0.13 on average over 30 tables
and the one the folds choose −0.05 (10.15). A configuration is passed over only
for raising, never for its score, so the headline is not inflated by the
fallback. A prediction that is not finite counts as raising because it depends
on the model and the features alone, not on the holdout targets. A holdout
*score* that is not finite, from predictions that are finite, is a score: the
configuration is not passed over for it, and the run stops with
`non_finite_score` ("Numbers that are not finite", rule 4).

**11. Score it once on the holdout; score the baselines on the holdout (D5,
D10, D85, D88).** **The headline comes from exactly one configuration**, the chosen
one: the first in the ranking whose refit and holdout prediction both succeed.
`headline`, `cv.chosen`, `cv.chosen_mean`, the predictions, the interval and
the p-value come from it alone, and a failed configuration contributes no
score anywhere. Holdout rows are handed to one configuration at a time, in
ranking order, and to none once one has predicted them. So when nothing fails
after selection, the chosen configuration alone ever receives a holdout row;
and in every case each other configuration that received one has status
`failed` and stands ahead of the chosen one in the ranking.

- Classification: `score` is ROC AUC of the predicted probabilities (ties share
  their average rank). The baseline is `chance`, 0.5. **skill = 2 × AUC − 1.**
- **Classification with three or more classes (D85 point 1, D88 point 2):**
  the metric is `roc_auc_ovr`. For each class *c*, in class order, the class
  value is the ROC AUC of the predicted probability of *c* against "the row is
  of class *c*", ties sharing their average rank, exactly as for two classes;
  `score` is their mean, each class counting equally whatever its share of
  the holdout rows, computed as `float(numpy.mean(class_values))`. The
  baseline is `chance`, 0.5, and **skill = 2 × score − 1**, on the scale of
  D5. Beside the headline, `headline.class_scores` holds for each class, in
  the order of `task.classes`, its value, its holdout rows and its skill
  (2 × its value − 1), with no interval and no p-value (D85 point 2): the
  mean can be high when one class is easy to pick out and the others cannot
  be told apart, and the class scores show it where the easy class is
  small, not where it is the commonest (section 11; 10.12, B). With two
  classes
  `class_scores` is null and the metric is `roc_auc`, as before.
- Regression: `score` is mean squared error. The baseline `training_mean`
  predicts the mean target of the training rows for every holdout row.
  **skill = 1 − score ÷ baseline score.**
- **When the headline baseline's score is exactly zero, skill has no value
  (D36).** `headline.skill` is `null`: never an error, an infinity or a zero
  in its place. One `skill_undefined` warning says why. The score, every
  baseline with its score (the zero included) and the rest of the output are
  reported as usual, and the run completes. It happens when the baseline
  predicts every holdout row exactly: a target flat across the holdout, under
  time order, where the previous value is the value itself; and under the
  random scheme too, when the training mean is the value of every holdout row
  (D43).
- Regression under time order with **no entity column (D10, D74)**: a second
  baseline, `previous_value`, predicts for each holdout row **the mean target
  of the rows at the timestamp `gap + 1` distinct timestamps earlier**, the
  timestamps being those of the time-ordered usable rows after the row cap.
  Rows inside the gap count as earlier rows and their targets are used, and
  so are the targets of earlier holdout rows. The mean is the sum of those
  targets divided by their number. Where every timestamp holds one row, that
  is the target of the row `gap + 1` timestamps earlier, exactly as it was
  before D74; where timestamps repeat, every row of one timestamp has the
  same previous value. Both baselines are scored and reported, with unique
  timestamps and with repeated ones. The headline baseline is the one with
  the lower squared error on the holdout; a tie goes to `training_mean`.
  Until D74 the previous value existed only with unique timestamps: one row
  written twice left the training mean as the only baseline, and the gate's
  random walk was reported at 0.939 to 0.9996 where the truth is about zero
  (D73; 10.10).
- Regression under time order **with an entity column (D57)**, whether the
  timestamps repeat across entities or not: the second baseline,
  `previous_value`, is each entity's own. For a holdout row it predicts the
  target of **the latest row of the same entity that lies at least `gap + 1`
  distinct timestamps earlier**, the timestamps being those of all the
  time-ordered usable rows after the row cap, whatever their entity (so the
  gap means what it means for the split), and rows inside the gap counting as
  earlier rows. So:
  - an entity's first holdout row is predicted from its last training row
    (with `gap` 0; with a gap, from its last row at least `gap + 1` timestamps
    back), and its later holdout rows from the holdout rows before them;
  - an entity observed at only some timestamps is predicted from its own last
    observation, however long ago;
  - **a holdout row whose entity has no such earlier row** (an entity first
    seen in the holdout, or seen only inside the gap) has no previous value.
    For such a row the previous-value baseline predicts the training mean,
    which is what is known of it. `validation.n_holdout_without_previous`
    counts those rows, and when it is above zero one `no_previous_value`
    warning says so;
  - both baselines are scored and reported, and the headline baseline is the
    one with the lower squared error on the holdout, a tie going to
    `training_mean`, exactly as with no entity column (D10);
  - **within one entity the timestamps must be unique.** Two rows of one
    entity at one timestamp, among the rows split, stop the run with
    `group_column_invalid`: an entity is then not one series and has no one
    previous value. The message gives the number of such rows. (In a
    classification there is no previous value, so nothing asks this of the
    entity column, and such a table runs.)
- Regression under time order with **repeated timestamps and
  `group_col=False`**: the timestamps say that this may be a panel, several
  series in one table, and the caller has said that no rows belong together
  (D63). The baselines are those of the bullet on no entity column, above:
  the training mean, and the previous value as the mean target of the
  timestamp before,
  which on a panel is a mean over every series at once. Let *a* be the lag-1
  autocorrelation of the per-timestamp mean of the target, over the training
  timestamps in order. When those means do not vary *a* has no value, and
  nothing more is said. When *a* cannot be computed because a value
  overflows, the run stops with `non_finite_score` (D44): a number that is
  not finite is never read as "not above 0.5". Otherwise:
  - *a* is at most 0.5: no warning;
  - *a* is above 0.5: one `autocorrelated_panel_target` warning. **Its
    message names the baseline the run used (D74 point 1):** it holds the
    fixed passage of 5.4, with the name of the headline baseline as
    `headline.baseline` has it. On a panel the mean over every series at
    once is little better than the training mean, and skill against it may
    show only that one period resembles the last: on the gate's `panel`
    under `group_col=False` the previous value's squared error is 94% to
    99.96% of the training mean's and the headline is 0.76 to 0.96, where
    each series against its own previous value gives about zero (10.10).
    Before D74, against the training mean alone, the real-data run reported
    a panel of five stock prices at 0.979. The warning is the tool's doubt
    about the caller's statement and changes nothing else. **It does not
    stop the run, and since D63 nothing about the timestamps or the target
    does:** the run with nothing said about entities has already stopped, at
    step 5, whatever *a* is.

  *a* is the lag-1 autocorrelation as it is usually estimated: the sum of the
  products of successive deviations from the mean over the sum of the squared
  deviations, or the correlation of each value with the one before it. The two
  differ a little on a short series, and which is used is open (section 11). A
  test holds the cut-off from both sides with panels on which both give about
  0.55, which warns, and about 0.45, which does not (the fifth review, finding
  5). The warning is a doubt and not a detector: on a short panel it often
  does not fire, and a panel whose timestamps never coincide has no repeated
  timestamp for it to see (10.8; 11, "Known limits").

**The share of a squared error that its largest row carries (D73, D74 point
3).** A squared error is a sum over rows, and one row can be most of it: one
target cell of −999 among the holdout rows, and the score is that row's. For
a regression the tool says how much of each squared error it reports rests
on a single row. Over a set of rows, the *share of the largest row* is the
largest squared error among them ÷ the sum of their squared errors, and *the
largest row* is the row that has it, by its number in the loaded source, as
`predictions.row` counts. Four statements are made, each a share and a row:

| Statement | The squared errors of | Over | Keys |
|---|---|---|---|
| the model on the holdout | the chosen configuration's predictions | the holdout rows | `headline.largest_row_share`, `headline.largest_row` |
| the baseline on the holdout | the headline baseline's predictions | the holdout rows | `headline.baseline_largest_row_share`, `headline.baseline_largest_row` |
| each configuration over the selection folds | its predictions for the validation rows of every scored fold, pooled | those rows | `largest_row_share`, `largest_row` of its record in `models`; those of the chosen configuration again as `cv.largest_row_share`, `cv.largest_row` |
| the baseline over the selection folds | the headline baseline's predictions for those rows | the same rows | `cv.baseline_largest_row_share`, `cv.baseline_largest_row` |

- *The baseline over the selection folds* is the one `headline.baseline`
  names, predicted for a fold's validation rows as the leak screen predicts
  it (step 8): for `training_mean`, the mean target of that fold's training
  rows; for `previous_value`, each row's previous value, and with an entity
  column the fold's training mean for a row whose entity has none. The folds
  are those of step 7: no row is set aside here.
- *Several rows with the same largest error:* the first counts. On the
  holdout that is the first in the order of the rows of a fit (step 9): the
  earliest in the file, or under time order the earliest in time, in file
  order within a timestamp. Over the selection folds it is the one in the
  earlier fold, and within a fold the first in that same order.
- *Null.* Every one of these values is null for a classification: ROC AUC is
  a count of ranks, and no row carries a share of it. In a regression a share
  and its row are null together, and only in two cases. **The sum of the
  squared errors is exactly zero,** so that there is nothing to have a share
  of: a baseline that is exact on every holdout row, which is the case of
  `skill_undefined`, or a model that is. And, in `models`, **a configuration
  that failed during selection.** One that failed after it was chosen keeps
  the values it had, like its fold scores (step 10). A share that is a number
  is above 0 and at most 1.

**One `largest_row_dominates` warning for each statement above one half.** A
share above 0.5 means that one row carries more of the error than all the
other rows together. The warning is raised:

- for the model on the holdout, when `headline.largest_row_share` is above
  0.5;
- for the baseline on the holdout, when
  `headline.baseline_largest_row_share` is above 0.5;
- for the configurations over the selection folds, **once**, when the
  `largest_row_share` of at least one record of `models` is above 0.5,
  however many are: the choice of model, and the model fitted on the
  training rows, may rest on that row;
- for the baseline over the selection folds, when
  `cv.baseline_largest_row_share` is above 0.5.

So a run carries none to four such records, their number follows from the
keys (5.3), and a share of exactly 0.5 raises none. `column` is null. Each
message names its row, or its rows, by number (section 11).

**The statement changes no number.** The score, the skill, the interval, the
p-value, the choice of model and every baseline are computed with that row in
them, exactly as they were before D74: this pass reports the row, it does not
change the metric (D73: a statement about the result, not a new rule about
the data). A caller who finds that the row is an error removes it and runs
again. The cut-off of one half was measured (10.10). On clean tables with
normal errors no share reached 0.5 down to 25 holdout rows (the largest was
0.38), and on the gate's clean tables the shares are 0.014 to 0.048; a
cut-off of 0.25 fired on 11 of 30 clean tables of 100 rows. With one cell of
−999 or 999999 in a numeric feature or in the target of six regression
tables: where the row fell in the holdout, skill left its band in 482 of 566
runs and the statement on the holdout named the row in 475 of them; where it
fell among the training rows, in 1,530 of 1,594, and there the statement on
the holdout fired in 57 and the one over the selection folds in 1,398. A
target with heavy tails raises the warning truthfully: one row does carry
most of its squared error.

**A value far outside all the other values of its column is named (D74 point
3, D76 point 3).** The statement above needs a regression and a row that
carries the error. One cell of −999 or 999999 in a feature of a
classification moved skill out of its band in 289 of 540 runs, every one of
them with the cell among the training rows, and there is no squared error to
show it. So the
columns themselves are looked at, after the leak screen and before any model
is fitted:

- **which columns:** every numeric feature that reaches the models (role
  `feature`, kind `numeric`, once the leak screen has run), and for a
  regression the target. Never a categorical column, an excluded column, the
  time column, the entity column or the target of a classification;
- **which rows:** the usable rows that remain after the row cap: the training
  rows, the holdout rows and, under time order with a gap, the rows of the
  gap;
- **which values:** the column's finite values in those rows, as the models
  are handed them. A missing cell is no value, and nor is a feature cell
  that step 5 reads as missing because it is infinite or too large for the
  tree models: that cell has the `infinite_values` warning.

*The rule.* Put the column's distinct values in increasing order,
*v*₁ < *v*₂ < … < *v*ₙ. With fewer than three distinct values nothing is
named. From the low end, for *j* = 1, 2 and 3, as far as *j* ≤ *n* − 2:

- the *gap* of *v*ⱼ is *v*ⱼ₊₁ − *v*ⱼ, its distance to the next value inward;
- the *spread* beyond it is *v*ⱼ₊₁₊ₘ − *v*ⱼ₊₁, the range of the *m* distinct
  values after the next one inward, where *m* is 10, or *n* − *j* − 1 when
  the column has fewer than ten distinct values there: as many as it has,
  and at least one;
- *v*ⱼ is **far outside** when its gap is more than 30 times that spread.

When *v*ⱼ is far outside, so are the values beyond it: with *e* the largest
such *j*, the values *v*₁ to *v*ₑ are all named, and the *nearest other
value* of each is *v*ₑ₊₁. The high end is judged in the same way with the
order reversed, on its own. The rule reads distinct values, so a value counts
once however many rows hold it: a sentinel in a third of the rows is named
like one in a single cell, and two sentinels at one end are both named.

One `extreme_value` warning is raised for each value named, with the column's
name as its `column` (the target's name for the target). Its message holds
the text `holds the value X in N row`, where X is the value as Python's
`repr` writes that float (`-999.0`, `999999.0`, `1e+20`) and N the number of
rows, among the rows looked at, that hold it, in digits (section 11). **It
changes no number:** the value is used as it is in every fit and every
score, and nothing is excluded, dropped or imputed for it. A caller for whom
the value stands for a missing one replaces it with an empty cell and runs
again.

This warning is an exception to D71's bar on new rules, made on measurement
(D74 point 3) and built because it stayed quiet on columns with long tails.
With one cell of −999 or of 999999 planted in every numeric feature and
every regression target of the gate's tables, over 30 seeds, the value is
named every time at every cut-off from 20 to 50, with one exception: −999 in
`visits` of `messy`, whole numbers from 1,000 to 100,000, where the gap is as
little as 1.59 times the spread and never 20 times. That value is not far
outside its column, and it moves no number: skill stays in its band on 90 of
90 runs, in the range of the table unchanged. D76 lets it stay unnamed.
Nothing is named in any clean column of those tables (the largest ratio of
gap to spread is 8.24) or of `examples/customers.csv`, and nothing in 480
log-normal columns of 200 to 100,000 rows (the largest ratio is 15). On a
Pareto column of shape 1.5 a value is named in 4 of 120 at the cut-off of
30: such a tail does hold a value far outside the rest, and the warning says
so truthfully (10.10; section 11).

A baseline needs no model, so it is scored on the holdout as soon as step 7 has
made the split, and a baseline score that is not finite stops the run before
any fit; a holdout score or a skill that is not finite stops it here ("Numbers
that are not finite", rules 1, 4 and 5; D44).

Accuracy is never the headline. Skill may be negative and is reported as
measured, never clipped at zero (D5); the limitations statement says how to
read it (D29; 5.4, sentence 9). A dummy model that predicts the baseline is the
reference only; it is never a candidate and never appears in the models table.

**12. Compute the interval and the p-value from the holdout predictions (D9,
D88).**
Nothing is refitted. *R* is 1,000 under `full` and 200 under `fast`.

- *Random scheme, interval:* *R* resamples of the holdout rows with
  replacement. For each, the score and the skill (for regression the baseline's
  predictions are resampled with the rows). The 95% interval is the 2.5th and
  97.5th percentiles (linear interpolation), reported for the score and for the
  skill. Method `bootstrap_rows`.
- *Random scheme, p-value:* *R* shuffles of the holdout targets against the
  fixed predictions. **p = (1 + number of shuffles whose skill is at least the
  observed skill) ÷ (1 + *R*).** "At least" means a tie counts. For
  classification a tie is exact, since ROC AUC is a count of ranks, and a test
  holds an implementation to it. For regression a tie is a tie only up to
  rounding, and no tolerance is pinned (D43). **With three or more classes
  (D88 point 2)** each shuffle recomputes the mean over the classes,
  `roc_auc_ovr`, of the fixed probabilities, every class read; the mean of
  several rank ratios is a float, so a shuffle counts when its skill is at
  least the observed skill less 1e-12 × max(1, |observed skill|).
- *Time-ordered scheme, interval:* a moving-block bootstrap over the distinct
  holdout timestamps in order. With *T* timestamps, the block length is *L* =
  the smallest whole number with *L*³ ≥ *T*. Each resample draws ⌈*T*/*L*⌉
  blocks of *L* consecutive timestamps, each starting at a position drawn
  uniformly from those that fit, joins them, keeps the first *T* timestamps,
  and takes every row of each drawn timestamp. Percentiles as above. Method
  `bootstrap_blocks`, with `block_length`. Whenever the interval is computed
  this way the warning `interval_approximate` is added (D27): it tends to be
  too narrow (10.3). With fewer than 30 distinct holdout timestamps (D23) there
  is no interval: the fields are `null`, `interval_reason` says why, and the
  warning `no_interval` is added in place of `interval_approximate`.
- *Time-ordered scheme, p-value:* absent (`null`), and `p_value_reason` states
  that shuffling assumes independent rows.
- *Grouped scheme, interval (D57):* *R* resamples of the **units** of the
  holdout (step 7: entities, or sets of rows that agree), with replacement: each
  resample draws as many units as the holdout has, and takes every row of
  each unit drawn, as often as it is drawn. The score and the skill of each
  resample, and the percentiles, are as under the random scheme. Method
  `bootstrap_groups`; `block_length` is null. The rows of one entity are not
  independent, and a resample of single rows treats them as if they were: on
  the gate's `entities` table, where the true skill is zero, the interval from
  single rows left zero outside in 11 of 30 runs, and the interval from whole
  entities in none (10.7). With **fewer than 30 units in the holdout** there
  is no interval: the fields are `null`, `interval_reason` gives the number of
  units and the 30 needed, and the warning `no_interval` is added.
- *Grouped scheme, p-value:* absent (`null`), with `n_permutations` null, and
  `p_value_reason` states that shuffling the holdout targets assumes
  independent rows, which the rows of one entity are not; its wording is open,
  and it holds the words `independent rows` (10.7: the row shuffle put *p*
  below 0.05 in 5 of 30 runs on that table).
- Under time order an entity column changes nothing in this step: the interval
  is the block bootstrap over timestamps and there is no p-value.
- *Resamples in which the score cannot be computed* (classification: the rows
  drawn hold one class; with three or more classes, the rows drawn lack a
  class: D88 point 3) are left out of both intervals. A resample is never
  scored over the classes it happens to hold. With three or more classes the
  reason text says "(the others lacked a class)". `n_resamples_used` is
  the number kept. If fewer than half of the *R* can be used there is no
  interval under either scheme: `interval_method` and `block_length` are
  `null`, with a reason and the `no_interval` warning (and no
  `interval_approximate`).
- *Resamples in which only the skill cannot be computed (D36, D40).* In
  regression, a resample whose baseline has a squared error of exactly zero on
  the rows drawn has a score and no skill. It **stays in the interval on the
  score** and is left out of the interval on skill only, and it is counted
  apart: `n_resamples_skill_used` is the number of resamples kept for the
  skill interval (for classification it equals `n_resamples_used`). If fewer
  than half of the *R* can be used for skill, `skill_low` and `skill_high` are
  `null` while the interval on the score stands. Which warning says so depends
  on the headline (D42):
  - `headline.skill` is null: the `skill_undefined` warning of step 11 covers
    it, and no other is added. The baseline is then exact on every holdout
    row, so every resample has a zero baseline error and
    `n_resamples_skill_used` is 0.
  - `headline.skill` is a number: one `no_skill_interval` warning is added.
    The baseline is exact on most holdout rows and not on all, so that most
    resamples miss every row on which it errs.
- *No p-value without skill.* When `headline.skill` is null there is nothing
  to compare the shuffles with: `p_value` and `n_permutations` are `null` and
  `p_value_reason` says why. **A p-value is reported only when skill is a
  number (D44).** Skill is a finite number or null by the time this step runs:
  one that is not finite has already stopped the run.

Also added here: `small_holdout` (2.5). The interval and the p-value are of
the headline score and its skill; with three or more classes the class scores
of `headline.class_scores` have neither (D85 point 2, D88 point 2), and
`shuffled_score`, `shuffled_skill`, `skill_fall`, `rests_on`, `rests_on_floor`
and the stand-in of step 12a are of the mean over the classes.

**12a. State what the headline rests on (D77 points 1 and 2, D78, D80, D81,
D88).**
On every finished run, for each feature, the chosen configuration's score on
the holdout with that feature's holdout values shuffled among the holdout
rows. **Nothing is refitted, nothing is chosen by it, and no other number of
the output changes.** It describes the result: the tool cannot know whether a
column is known before the outcome, and it can always say what the number
depends on (D78, "Alternatives considered"). Two columns that give the target
only together (`a` = the target plus a noise, `b` = that noise) cannot be
seen by any reading of single columns: such a table scored 1.000 with nothing
said (the seventh review, finding 2). Now the headline names both.

- **The shuffle.** The holdout matrix of step 10, as the chosen
  configuration was handed it (imputed, scaled, one-hot encoded), with that
  feature's part of it (its column, or its block of level columns) moved
  among the holdout rows by one permutation of the holdout rows; every other
  part stays where it is. The configuration predicts the shuffled matrix,
  and the prediction is scored with the headline metric against the holdout
  targets. **Five shuffles,** each with a permutation of its own; the
  feature's **`shuffled_score`** is the mean of the five scores. The
  permutations come from a stream of their own, drawn from the seed and from
  the position of the feature, that no other step draws from: the result is
  the same at any `n_jobs` (D17), and which permutations are drawn is open
  (11). **Each shuffle is one call of the fitted configuration's prediction on
  every holdout row,** in the holdout's order, handed as the holdout was for
  the headline: so a model supplied through the seam (2.6) is asked, after
  the headline's own call, five times for each set of copies, each time on
  the holdout rows. In which order the sets are taken is open.
- **Copies are shuffled together (D78 point 3, D80 point 4).** Features
  whose parts of the final fit's matrix are the same, in every training row
  and every holdout row, are copies of one another as the models receive
  them. Their parts are moved by one permutation, and they share one
  statement: the same three numbers in each record. Two numeric features are
  copies when their columns agree, or one agrees with the other's negation,
  within 1e-9; two categorical features when their blocks of level columns
  hold the same columns, in any order. Features of different kinds are never
  copies. So `2 × f + 3` and `−f` are copies of `f`, and a text column with
  its levels renamed is a copy of the column. A set of copies uses the stream
  of its first member in file order. Shuffled one at a time, each copy would
  show a part of the fall they share, because the other is still there: a
  rescaled copy beside its column showed a quarter of the column's fall each
  (10.11).
- **The three keys of a column's record (5.2).** `shuffled_score`;
  `shuffled_skill`, the skill of that score against the headline baseline,
  as step 11 computes skill (2 × AUC − 1, or 1 − score ÷ `baseline_score`;
  with three or more classes `shuffled_score` is the mean over the classes,
  `roc_auc_ovr`, and its skill 2 × that score − 1: D88 point 2);
  and `skill_fall`, `headline.skill` − `shuffled_skill`, which may be
  negative. All three are null for a column that reached no model. When
  `headline.skill` is null (D36), `shuffled_score` is a number and the other
  two are null. **When the configuration raises, or predicts a value that is
  not finite, for a shuffled matrix,** the three keys of that feature (and of
  its copies) are null, one `shuffled_score_not_computed` warning names each
  such feature, and the run goes on (D78 point 7): the headline was scored
  before, and nothing about it is in doubt.
- **The list, `headline.rests_on` (D78 point 1, D80 point 1).** The features
  whose `skill_fall` is at least the **floor**, at most five, the largest fall
  first, ties in file order, each as `{column, skill_fall}`. **The floor,
  `headline.rests_on_floor`, is the larger of 0.05 and the half-width of the
  headline skill's interval,** (`skill_high` − `skill_low`) ÷ 2: a fall that
  the headline's own uncertainty could give is not a statement about the
  result (D80). Where the skill has no interval (no interval at all, or
  `no_skill_interval`), the half-width is that of a stand-in: the middle 95%
  of the skill over a bootstrap of the holdout rows taken as if they were
  independent, with the resamples of 4.2, on a stream of its own, a resample
  in which skill cannot be computed being left out; with fewer than half of
  the resamples left, there is no stand-in and the floor is 0.05. The floor
  is null when `skill` is null, and the list is then empty. **The list has no
  threshold on the headline:** it is on every result, and the console
  summary prints it (2.2). With the floor of 0.05 alone it named columns on
  up to 21 of 30 seeds of a gate table of noise, and on 10 or more of 30 on
  seven of them; with the half-width, on at most 2 of 30 (D80; 10.11).
- **The near-perfect warning (D77 point 2).** When `headline.skill` is 0.98 or
  more, the level at which one column alone is excluded as a suspected leak,
  one `near_perfect_headline` warning names each column of the list, with its
  shuffled skill and its fall, and asks whether each is known before the
  outcome; with an empty list it says that no column's fall reaches the
  floor. In both tasks, with any number of classes, and under every scheme
  (D88). It excludes nothing and
  changes no number: a legitimately easy table carries it too, and the
  caller is the one who knows whether each named column comes before the
  outcome.

What the statement cannot show, and what it then shows instead, is in
section 11 ("Known limits"). Its cost was measured at 100,000 rows by 100
columns under the full profile on all cores: 22 seconds of a run of 218
(classification) and of 244 (regression), against the budget of 600 (D16;
10.11). Those are runs of two classes; with three or more each shuffle scores
one AUC for each class, and the models' own cost grows with the classes
(section 9; 10.12).

**13. Assemble the result; write the files** (section 5). Before anything is
returned or written, every number in every part of the output is checked to be
finite ("Numbers that are not finite", rule 6). The check is made where the
result is made, in the constructor of `ProfileResult` (2.3), so that no result
can exist that failed it.

### Numbers that are not finite (D44)

**No number that is infinite or not-a-number is ever written, and none is ever
turned into `null`.** A squared error can overflow: the square of 1e155 is
beyond the largest double (about 1.8e308). So one target cell of that size, a
sentinel such as 1.7976931348623157e308 among ordinary values, or a target on
the scale of 1e160 makes a mean squared error infinite, and what is computed
from it not-a-number. The second review found such a run finishing normally
with a null score, a null baseline, a null skill, a p-value all the same, and
no warning. `null` has two meanings in the output and no others: a value that
does not apply (the time fields under the random scheme), and a value that
cannot be computed for a reason the output states (D36, D40). The rules, in
the order they apply:

1. **The baselines first, before any fit.** A baseline needs only the target
   and the split. Every baseline of step 11 is scored on the holdout as soon
   as step 7 has made the split: before the leak screen, before any step or
   model is fitted. If a baseline's score is not finite, the run stops there
   with `non_finite_score`. Under time order both are
   checked, the one that would not be the headline baseline too: its score is
   a number in `baselines`. **This is what gives the caller one clear error
   when the target itself is the cause.** The run never goes on to fail every
   configuration in turn and end in `all_models_failed` with a list of them.
   The two inputs of the second review stop here under both schemes: one cell
   of 1.7976931348623157e308, wherever the split puts it, and a target
   multiplied by 1e160.
2. **The leak screen.** In regression the screen scores baselines of its own
   over the pooled validation rows of the selection folds (step 8): each
   fold's training mean, and under time order the previous value. If either
   error is not finite, or the tree's own pooled squared error for a column
   is not, the run stops with `non_finite_score`, still before any
   configuration is fitted. The baselines are checked with every row in,
   before any row is set aside from the screen (step 8; D74): a target cell
   too large for squared error is never set aside to let the run go on. A
   line whose prediction or error is not finite is only dropped as a reader
   of its column. This catches the value that harms only the
   folds: in a series of 400 rows, one cell of 1e155 at row 120 leaves both
   holdout baselines finite (the training mean is about 3.3e152, and its
   squared error about 1.1e305), while the fold that validates on row 120
   cannot score it against anything: its own square is beyond the largest
   double.
3. **A configuration during selection (step 9).** A prediction that is not
   finite, or a fold score that is not finite, fails the configuration as
   raising would: status `failed`, error text, `model_failed` warning, null
   fold scores, never chosen. With rules 1 and 2 passed, the target is not the
   cause, the configuration is: a model whose predictions are 1e200 where the
   target is near 20. If every configuration fails so, the error is
   `all_models_failed`, and rightly: the list of them is the information.
4. **The chosen configuration (steps 10 and 11).** A prediction for the holdout
   that is not finite counts as raising: the configuration is failed, keeps
   its fold scores, and the next in the ranking takes its place (D38). If its
   predictions are finite and its score on the holdout is not, the run stops
   with `non_finite_score`, and **the next configuration is not tried**: that
   would pass a configuration over for its holdout score, which D38 forbids.
   For classification this cannot arise: ROC AUC of finite predictions is a
   count of ranks, always finite.
5. **Skill.** `headline.skill` is null in exactly one case, a baseline score of
   exactly zero (D36). If it comes out not finite from a score and a baseline
   score that are both finite (their quotient can overflow when the baseline's
   error is tiny beside the model's), the run stops with `non_finite_score`.
6. **Every other number, at the latest when the result is made.** Before
   anything is returned or written, every number of the output must be finite,
   **in every part of it (D57)**: `validation`, `headline`, `baselines`, `cv`
   and `models` (`cv_mean` and `cv_std`, both ends of both intervals, the
   p-value), and no less `meta`, `input`, `rows`, `columns`, `task` and
   `warnings`. One that is not stops the run with `non_finite_score`. This is
   the backstop: whatever arithmetic produced the number, and whatever part it
   sits in, it does not leave as a null. Until D57 the check covered the five
   scoring parts only, and a float that was not finite in another part (a
   class value, for one) was written as `null` or ended in a raw error (the
   fourth review, finding 4). The check is made in the constructor of
   `ProfileResult` (2.3), on the document it is given: a float, Python's or
   numpy's, that is infinite or not-a-number, anywhere in it. **And no code
   path of an implementation turns such a number into a null on its way to
   the output (D69; the sixth review, finding 6):** where a step makes the
   document ready to be written (numpy values into plain ones, a missing value
   into `null`), a float that is infinite or not-a-number is raised as
   `non_finite_score` there, never mapped to `null`, even though the check
   above would have stopped it first. A branch that can only be reached if
   that check is one day narrowed must fail loudly then, and not write a null.
   No input reaches it, so it has no test of its own; the test of the
   constructor's check stays the guard.
7. **The p-value** is reported only when skill is a number (step 12).

`y_pred` needs no rule of its own: by rules 3 and 4 a prediction that is not
finite never reaches the output.

What the message of `non_finite_score` names is pinned; its wording is open.
It names the number: a baseline by its name as `baselines[].name` spells it
(`training_mean`, `previous_value`), under rule 1 and rule 2 alike; a
configuration by its name as `models[].config` spells it, under rule 4; a
field of the output by its key, under rules 5 and 6. And it gives the likely
cause, for one a target value too large for squared error. Nothing is written
when it is raised.

Where the outcome is open: at scales where every reported number can be held
but arithmetic on the way overflows (squared errors above about 1e154, whose
own squares cannot be held, as on a target of the scale of 1e80), a run may
finish with finite numbers or stop with `non_finite_score` under rule 6. It
may not write a null, and it may not end in `all_models_failed`. That holds
for a largest-row share of step 11 too, whose sum over the selection folds is
taken over five folds at once: the share is a finite number or the run
stops, and it is never null because its sum could not be held.

### Seeds and threads (D17, D25)

One `seed` drives everything random. The same arguments on the same data give
the same `profile.json` and `predictions.csv`, apart from `meta.timing`, and
apart from `meta.n_jobs` when `n_jobs` differs.

For the whole run the tool uses `threadpoolctl` to hold linear algebra (BLAS)
to **one thread always** and OpenMP to `n_jobs` threads. Forests are fitted
with `n_jobs` and **predict on one thread**. Both are needed: section 9 gives
the measurements. A limit reaches only the libraries that are loaded when it is
set, so a run loads what it computes with first (D99): the first call of a
process is held like every later one. How the generator is seeded for each
purpose is open.

---

## 4. Pinned values

### 4.1 Model families and grids (D8, D16, D25, D88, D92, D109)

There are seven built-in families (D92, D109). Their fixed order, which is the
order of the models table and the tie-break order wherever two of them run
together, is `linear`, `lasso`, `tree`, `forest`, `boosting`, `svm`, `network`:
the order there was, with each of the two of D109 put after its nearest kin,
so that no two older families changed places. Which of them
run is the caller's `models` (2.1); with none passed, the profile's default
set, as it always was. Configuration names are `<family>-<index>`; index 0 is
the family's default.

**`profile="fast"`**: by default two configurations, no grid: `linear-0` and
`tree-0`. Only those two families may be named under it.

**`profile="full"`**: by default `linear`, `forest` and `boosting`: 18
configurations, 90 cross-validation fits. Any of the seven may be named; with
all seven and nothing set, 37 configurations and 185 fits. **The grids of the
table are the usual settings:** what a family runs when the caller's `params`
sets none of its parameters. A family the caller does set parameters of runs
those settings and none of these (2.8).

| Family | scikit-learn estimator | Fixed | Grid (index 0 first) |
|---|---|---|---|
| `linear`, classification | `LogisticRegression` | `max_iter=max_iter`, the caller's cap, 1000 by default (D75) | `C`: 1.0, 0.001, 0.01, 0.1, 10.0, 100.0 |
| `linear`, regression | `Ridge` | | `alpha`: 1.0, 0.01, 0.1, 10.0, 100.0, 1000.0 |
| `lasso`, classification (never a default; `full` only; 4.1.2) | `LogisticRegression` | `l1_ratio=1`, `solver="saga"`, `tol=0.001`, `max_iter=max_iter`, `random_state=seed` | `C`: 1.0, 0.01, 0.03, 0.1, 0.3, 10.0 |
| `lasso`, regression | `Lasso`, on the target put on a mean of 0 and a deviation of 1 | `max_iter=max_iter`, `random_state=seed` | `alpha`: 0.01, 0.0001, 0.001, 0.003, 0.03, 0.1 |
| `tree` (a default under `fast`; under `full` when named) | `DecisionTreeClassifier` / `Regressor` | `random_state=seed`; depth unlimited | none: the one configuration `tree-0` under either profile |
| `forest`, classification | `RandomForestClassifier` | `n_estimators=100`, `random_state=seed`, `n_jobs=n_jobs` | (`min_samples_leaf`, `max_features`): (1, "sqrt"), (1, 1/3), (5, "sqrt"), (5, 1/3), (20, "sqrt"), (20, 1/3) |
| `forest`, regression | `RandomForestRegressor` | as above | (1, 1/3), (1, "sqrt"), (5, 1/3), (5, "sqrt"), (20, 1/3), (20, "sqrt") |
| `boosting` | `HistGradientBoostingClassifier` / `Regressor` | `early_stopping=False`, `random_state=seed` | (`max_leaf_nodes`, `learning_rate`, `max_iter`): (31, 0.1, 100), (31, 0.05, 300), (7, 0.1, 100), (7, 0.05, 300), (63, 0.1, 100), (63, 0.05, 300) |
| `svm` (never a default; `full` only; 4.1.3) | `SVC` / `SVR`, on at most `max_rows` rows of the fit; in a regression on the target put on a mean of 0 and a deviation of 1 | `max_rows=5000`, no iteration cap | (`C`, `gamma`): (1.0, "scale"), (10.0, "scale"), (10.0, 0.1), (10.0, 0.01), (100.0, 0.01), (100.0, 0.001) |
| `network` (never a default; `full` only) | `MLPClassifier` / `MLPRegressor`, trained a pass at a time by the tool's own loop (below; D93) | `solver="adam"`, `activation="relu"`, `learning_rate_init=0.01`, `random_state=seed`; scikit-learn's own early stopping is not used. The loop: an inner tenth held out, patience 30 passes, an improvement of more than 0.0001 in the inner loss, at most `max_iter` passes, the best pass kept | (`hidden_layer_sizes`, `alpha`): ((100,), 0.0001), ((100,), 0.01), ((32,), 0.0001), ((32,), 0.01), ((64, 32), 0.0001), ((64, 32), 0.01) |

Every argument not listed is scikit-learn's default. The forest is at full
strength: every tree draws on all training rows (no `max_samples`). The
regression forest's default considers one third of the features at each split,
the only departure from scikit-learn's defaults (D16). Three settings are
pinned by D25: six configurations per family; histogram gradient boosting with
early stopping off, so that its behaviour does not change at 10,000 rows; and
1,000 iterations for logistic regression. `params` in the models table holds
exactly the grid arguments (`{}` for `tree-0`; for a `network` configuration
`hidden_layer_sizes` is written as a list of whole numbers, `[100]` or
`[64, 32]`).

**The `network` family (D67, D92, D93)** is scikit-learn's small
feed-forward network, on the same preprocessed matrix as every family,
**trained one pass at a time by the tool's own loop, which stops on the
loss of rows held out inside the fit.** One fit, step by step; two correct
builds do exactly this, so that on the same rows they give the same numbers:

1. In a regression, the mean and the standard deviation of the target over
   the rows the fit is handed (`numpy.std` with no correction, as the
   feature columns are scaled; a deviation of 0 is read as 1) standardise
   the target, for this family only. Every later step sees the standardised
   target.
2. The inner tenth is held out:
   `sklearn.model_selection.train_test_split(X, y, test_size=0.1,
   random_state=seed, stratify=y)` in a classification, and the same call
   with no `stratify` in a regression. The first part is the inner training
   rows, the second the inner rows, each in the order the call returns.
3. The estimator is made with the fixed settings of the table and the two
   grid arguments, and nothing else.
4. Pass by pass, up to `max_iter` passes: `partial_fit` on the inner
   training rows (in a classification with `classes=numpy.unique(y)` of the
   fit's rows), then the **inner loss** on the inner rows:
   `sklearn.metrics.log_loss(y_inner, predict_proba(X_inner),
   labels=classes)` in a classification, and in a regression the mean of
   the squared differences between `predict(X_inner)` and the standardised
   target. A loss that is finite and lower than the best so far by more
   than 0.0001 (`best - loss > 0.0001`) becomes the best (the first finite
   loss always does): a copy
   of `coefs_` and `intercepts_` is kept and the count of passes without
   improvement goes back to 0. Otherwise the count goes up by one, and when
   it reaches 30 the loop ends. Patience is asked first: a loop that
   patience ends on its `max_iter`-th pass was ended by patience.
5. The kept weights are put back. A fit with no finite loss raises.
6. Predictions are `predict_proba`, its columns in class order, or in a
   regression `predict` × the deviation + the mean of step 1, before
   anything reads them.

**The rule reads the loss, never accuracy (D93, the owner's ruling).**
scikit-learn's own early stopping scores the inner rows by accuracy in a
classification. With a rare class accuracy stands at the majority's share
from the first pass, and the fit keeps its first pass's weights: on tables
with 5% of one class and a real linear signal the family alone reported a
skill below 0.3 on 7 of 18, where the linear model gave 0.68 to 0.81
(10.14). The patience of thirty passes and the learning rate of 0.01 are
the owner's ruling of D92: with scikit-learn's own ten passes and 0.001 the
family learned nothing on a class shaped as a ring (10.14).

**The inner tenth** is rows of the fit, so never a row of the fold's
validation part and never a holdout row. It is never trained on. It decides
when the fit stops and which pass's weights are kept; no score that is
reported is computed on it. In a classification it is drawn within each
class; otherwise at random among the fit's rows, whatever the scheme: under
time order it is not the latest rows, and with entities it cuts through
them (11).

**`not_converged` for the network is the tool's own count** (2.5): a
configuration is named when one of its fits made `max_iter` passes and
patience had not ended it. No other family, no baseline and no score is
touched by the standardised target; on a raw target of mean 1,000 most fits
reached the cap or took 20 times as long (10.14). With three or more
classes the network takes the classes as they are. A fit that raises fails
its configuration, as for every family, and so does a prediction that is
not finite (D44). A fit in which a class has one row raises inside
`train_test_split`, which needs two of a class to draw within it, and so
does a fit too small for a tenth; a class of two to four rows in a fit
usually has no row in the inner tenth, and the fit goes ahead with its loss
read on the other classes (11). The same seed gives the same files at any `n_jobs`:
BLAS is held to one thread.

**With three or more classes the families, constructors and grids are the
same (D88 point 2).** scikit-learn fits the logistic regression as one
multinomial model, its default with the `lbfgs` solver, and not as one model
for each class against the rest; trees, forests and boosting take the classes
as they are. Boosting fits one tree for each class in each iteration, so its
cost grows with the number of classes; the others grow far less (section 9;
10.12). No cap on the number of classes follows from it
(D88 point 6). The `lasso` fits one multinomial model like the `linear`
family; the `svm` fits one machine for each pair of classes (4.1.3).

#### 4.1.1 Every parameter that may be set (D110)

One table of the whole catalogue. The parameters of one family in one task
stand in the fixed order in which settings are laid out (2.8), the rows of the
other task left out. *Takes* is what is taken, and nothing else is: whole
numbers within bounds, numbers within bounds, words, true or false, none.
*Task* is empty where the parameter is the same in both. `model_params()` and
the `params` command print it with a line on what each one does.

| Family | Parameter | Task | Default | Takes |
|---|---|---|---|---|
| `linear` | `C` | classes | 1.0 | a number above 0 |
| `linear` | `l1_ratio` | classes | 0.0 | a number from 0 to 1 |
| `linear` | `solver` | classes | lbfgs | lbfgs, liblinear, newton-cg, newton-cholesky, sag or saga |
| `linear` | `class_weight` | classes | none | balanced or none (every row counts the same) |
| `linear` | `alpha` | numbers | 1.0 | a number of 0 or more |
| `linear` | `solver` | numbers | auto | auto, cholesky, lbfgs, lsqr, sag, saga, sparse_cg or svd |
| `linear` | `fit_intercept` |  | true | true or false |
| `linear` | `positive` | numbers | false | true or false |
| `linear` | `tol` |  | 0.0001 | a number of 0 or more |
| `linear` | `intercept_scaling` | classes | 1.0 | a number above 0 |
| `linear` | `dual` | classes | false | true or false |
| `lasso` | `C` | classes | 1.0 | a number above 0 |
| `lasso` | `class_weight` | classes | none | balanced or none (every row counts the same) |
| `lasso` | `solver` | classes | saga | saga or liblinear |
| `lasso` | `alpha` | numbers | 0.01 | a number of 0 or more |
| `lasso` | `positive` | numbers | false | true or false |
| `lasso` | `fit_intercept` |  | true | true or false |
| `lasso` | `tol` | classes | 0.001 | a number of 0 or more |
| `lasso` | `intercept_scaling` | classes | 1.0 | a number above 0 |
| `lasso` | `selection` | numbers | cyclic | cyclic or random |
| `lasso` | `tol` | numbers | 0.0001 | a number of 0 or more |
| `tree` | `max_depth` |  | none | a whole number of 1 or more or none (no limit) |
| `tree` | `min_samples_leaf` |  | 1 | a whole number of 1 or more or a share from 0 to 1, 0 and 1 left out |
| `tree` | `max_features` |  | none | a whole number of 1 or more, a share from 0 to 1, 0 left out, sqrt, log2 or none (all of them) |
| `tree` | `min_samples_split` |  | 2 | a whole number of 2 or more or a share from 0 to 1, 0 left out |
| `tree` | `max_leaf_nodes` |  | none | a whole number of 2 or more or none (no limit) |
| `tree` | `criterion` | classes | gini | gini, entropy or log_loss |
| `tree` | `criterion` | numbers | squared_error | squared_error, absolute_error or poisson |
| `tree` | `splitter` |  | best | best or random |
| `tree` | `min_weight_fraction_leaf` |  | 0.0 | a number from 0 to 0.5 |
| `tree` | `min_impurity_decrease` |  | 0.0 | a number of 0 or more |
| `tree` | `ccp_alpha` |  | 0.0 | a number of 0 or more |
| `tree` | `class_weight` | classes | none | balanced or none (every row counts the same) |
| `forest` | `n_estimators` |  | 100 | a whole number of 1 or more |
| `forest` | `max_depth` |  | none | a whole number of 1 or more or none (no limit) |
| `forest` | `min_samples_leaf` |  | 1 | a whole number of 1 or more or a share from 0 to 1, 0 and 1 left out |
| `forest` | `max_features` | classes | sqrt | a whole number of 1 or more, a share from 0 to 1, 0 left out, sqrt, log2 or none (all of them) |
| `forest` | `max_features` | numbers | 1/3 | a whole number of 1 or more, a share from 0 to 1, 0 left out, sqrt, log2 or none (all of them) |
| `forest` | `min_samples_split` |  | 2 | a whole number of 2 or more or a share from 0 to 1, 0 left out |
| `forest` | `max_leaf_nodes` |  | none | a whole number of 2 or more or none (no limit) |
| `forest` | `bootstrap` |  | true | true or false |
| `forest` | `max_samples` |  | none | a whole number of 1 or more, a share from 0 to 1, 0 left out or none (as many as there are) |
| `forest` | `criterion` | classes | gini | gini, entropy or log_loss |
| `forest` | `criterion` | numbers | squared_error | squared_error, absolute_error or poisson |
| `forest` | `min_weight_fraction_leaf` |  | 0.0 | a number from 0 to 0.5 |
| `forest` | `min_impurity_decrease` |  | 0.0 | a number of 0 or more |
| `forest` | `ccp_alpha` |  | 0.0 | a number of 0 or more |
| `forest` | `class_weight` | classes | none | balanced, balanced_subsample or none (every row counts the same) |
| `boosting` | `learning_rate` |  | 0.1 | a number above 0 |
| `boosting` | `max_iter` |  | 100 | a whole number of 1 or more |
| `boosting` | `max_leaf_nodes` |  | 31 | a whole number of 2 or more or none (no limit) |
| `boosting` | `max_depth` |  | none | a whole number of 1 or more or none (no limit) |
| `boosting` | `min_samples_leaf` |  | 20 | a whole number of 1 or more |
| `boosting` | `l2_regularization` |  | 0.0 | a number of 0 or more |
| `boosting` | `max_features` |  | 1.0 | a number from 0 to 1, 0 left out |
| `boosting` | `max_bins` |  | 255 | a whole number from 2 to 255 |
| `boosting` | `class_weight` | classes | none | balanced or none (every row counts the same) |
| `boosting` | `loss` | numbers | squared_error | squared_error, absolute_error, gamma, poisson or quantile |
| `boosting` | `quantile` | numbers | none | a number from 0 to 1, 0 and 1 left out or none (not used) |
| `boosting` | `interaction_cst` |  | none | pairwise, no_interactions or none (any of them) |
| `boosting` | `early_stopping` |  | false | true or false |
| `boosting` | `validation_fraction` |  | 0.1 | a whole number of 1 or more or a share from 0 to 1, 0 and 1 left out |
| `boosting` | `n_iter_no_change` |  | 10 | a whole number of 1 or more |
| `boosting` | `tol` |  | 1e-07 | a number of 0 or more |
| `svm` | `C` |  | 1.0 | a number above 0 |
| `svm` | `kernel` |  | rbf | rbf, linear, poly or sigmoid |
| `svm` | `gamma` |  | scale | a number above 0, scale or auto |
| `svm` | `epsilon` | numbers | 0.1 | a number of 0 or more |
| `svm` | `degree` |  | 3 | a whole number of 1 or more |
| `svm` | `coef0` |  | 0.0 | a number |
| `svm` | `class_weight` | classes | none | balanced or none (every row counts the same) |
| `svm` | `max_rows` |  | 5000 | a whole number of 100 or more |
| `svm` | `max_iter` |  | 10000000 | a whole number of 1 or more or none (no limit) |
| `svm` | `tol` |  | 0.001 | a number above 0 |
| `svm` | `shrinking` |  | true | true or false |
| `network` | `hidden_layer_sizes` |  | 100 | whole numbers of 1 or more joined by x, such as 100 |
| `network` | `alpha` |  | 0.0001 | a number of 0 or more |
| `network` | `learning_rate_init` |  | 0.01 | a number above 0 |
| `network` | `activation` |  | relu | relu, tanh, logistic or identity |
| `network` | `solver` |  | adam | adam or sgd |
| `network` | `batch_size` |  | auto | a whole number of 1 or more or auto |
| `network` | `n_iter_no_change` |  | 30 | a whole number of 1 or more |
| `network` | `tol` |  | 0.0001 | a number of 0 or more |
| `network` | `validation_fraction` |  | 0.1 | a number from 0 to 1, 0 and 1 left out |
| `network` | `shuffle` |  | true | true or false |
| `network` | `beta_1` |  | 0.9 | a number from 0 to 1, 1 left out |
| `network` | `beta_2` |  | 0.999 | a number from 0 to 1, 1 left out |
| `network` | `epsilon` |  | 1e-08 | a number above 0 |
| `network` | `learning_rate` |  | constant | constant, invscaling or adaptive |
| `network` | `power_t` |  | 0.5 | a number of 0 or more |
| `network` | `momentum` |  | 0.9 | a number from 0 to 1 |
| `network` | `nesterovs_momentum` |  | true | true or false |

**A parameter is scikit-learn's of the same name,** handed to the estimator
as it is, with four exceptions that are the tool's own: the network's
`n_iter_no_change`, `tol` and `validation_fraction` are those of the tool's
loop (steps 2 and 4 of the network's fit, above), and `max_rows` is the
svm's (4.1.3). Every default is what a fit was made with before D108.

**A line with no penalty (`linear.alpha` 0) is not handed to `Ridge`.** The
columns of a category add up to the constant, so many lines fit the rows
equally well, and `Ridge` with an `alpha` of 0 can end at weights of 1e14: it
then predicts nonsense for a level it has not seen, and other numbers with the
columns in another order (10.15). The fit is `LinearRegression(fit_intercept,
positive)`, the least squares of the smallest weights, whatever `solver` is.

**What scikit-learn's estimators have and the tool does not take:**
`random_state` (the run's `seed`), `n_jobs` (the run's), `max_iter` where the
run's is the cap, `verbose` and `warm_start`; `oob_score`, `cache_size`,
`copy_X` and `decision_function_shape`, which change no prediction;
`break_ties`, which the tool's own scores make meaningless; `penalty` and
`probability`, which scikit-learn has deprecated; `monotonic_cst` and
`categorical_features`, which name columns of the matrix by their place;
`precompute`; boosting's `scoring`; `loss` where one is all there is (boosting in a
classification) or where it needs a target above 0 and the tool's is on a
mean of 0 (the network in a regression); the l1 penalty's own `l1_ratio` and
`dual` for the lasso; the network's own early stopping, which is not used, and
`max_fun`. A test holds the catalogue to scikit-learn's signatures, so an
upgrade that adds a parameter is seen.

#### 4.1.2 The `lasso` family (D109)

A penalty on the sum of the weights' sizes, which gives a column that adds
nothing a weight of exactly 0. **Ridge regression is what the `linear` family
is for a regression,** and its classification is the logistic regression with
the same penalty: the lasso is that family's other half, and stands after it.
One fit, on the same preprocessed matrix as every family:

1. In a regression the target less its mean, over its standard deviation
   (`numpy.std`, no correction; 0 read as 1), both of the rows of the fit. So
   what `alpha` means does not depend on the unit the target is written in:
   the same table in pounds and in pence gives the same choice, and an
   `alpha` of 1 leaves no column in on any table. The predictions are turned
   back, × the deviation + the mean, before anything reads them.
2. `Lasso(alpha, ..., max_iter=max_iter, random_state=seed)`, or
   `LogisticRegression(C, l1_ratio=1, ..., max_iter=max_iter,
   random_state=seed)`.

The tolerance of 0.001 in a classification is ten times scikit-learn's: at
0.0001 the solver `saga` was stopped by the cap of 1,000 in 12 of 27 fits (nine
public tables at three strengths), and at 0.001 in none, for a skill lower by
less than 0.007 (10.15).

#### 4.1.3 The `svm` family (D109)

scikit-learn's support vector machines, on the same preprocessed matrix. One
fit; two correct builds do exactly this, so that on the same rows they give
the same numbers to the last few digits:

1. **At most `max_rows` rows.** The time of a fit grows with the square of
   its rows or faster. A fit handed more than `max_rows` uses a draw:
   `rng = numpy.random.default_rng(seed)`; in a regression the first
   `max_rows` of `rng.permutation(n)`; in a classification, for each class in
   the order of its code, the first *m* of `rng.permutation` of that class's
   rows, *m* being max(⌊`max_rows` × the class's rows ÷ *n*⌋, min(10, the
   class's rows)). The rows drawn are fitted in the order they were handed.
   One `svm_rows_drawn` warning says so (2.5). Every other family uses every
   row, and the machine is scored on the same rows as they are.
2. In a regression the target is put on a mean of 0 and a deviation of 1 over
   the rows used, as for the lasso, so that `epsilon` and `C` mean the same
   on every table; the predictions are turned back.
3. `SVC` or `SVR` with the setting's parameters, and with `max_iter` at
   10,000,000 unless the caller sets another number, or none for no limit. That
   is libsvm's own limit on the steps of a fit, which scikit-learn takes out.
   A fit that reaches it is used as it is and named (`not_converged`). Most
   fits need thousands of steps and no usual setting came near it; but with
   the linear kernel the steps grow with `C`, and a `tol` that 64-bit
   arithmetic cannot reach has no last step at all. A fit stopped there scored
   within 0.0004 of the full one (10.15 J).
4. **A class's score is not a probability.** With two classes, *d* being
   `decision_function` of the row, *p* = ½ (1 + *d* ÷ (1 + |*d*|)): one half
   where the machine changes its answer, and in the machine's own order
   everywhere, so that rows it tells apart are never tied. With three or more
   classes, of the scores *d*ᵢ of `decision_function` (scikit-learn's one for
   each class, from its votes over the pairs), *p*ᵢ = e^*d*ᵢ ÷ Σⱼ e^*d*ⱼ.
   With two classes ROC AUC reads the order alone, so the headline is that of
   the machine's own scores; with more the shares stand beside one another as
   every family's do.
   `predictions.csv` holds *p*, and it is not to be read as a chance (11).
   scikit-learn's own `probability=True` is not used: it is deprecated, and
   the calibration by cross-validation that takes its place needs five rows of
   each class in every fit, took two to four times the time on ten public
   tables, and changed the skill by less than 0.01, by nothing with two
   classes (10.15).

Fits of the svm run beside one another on `n_jobs` threads, each on one
thread; the numbers are the same at any `n_jobs`.

### 4.2 Sizes and counts

| Value | Pinned at |
|---|---|
| holdout share | 25%: ⌈*n*/4⌉ rows (random); the latest timestamps holding at least 25% (time); whole units holding at least 25% and less than 25% plus one unit, the unit of step 7, property 3 (grouped; D64) |
| folds | 5 by default, 2 to 20 (D111); under time order one block more than the folds. The leak screen: always 5 |
| settings of one call | at most 1,000 over the families `params` sets, of at most 200 values for each parameter (2.8; D110) |
| a product of a range by `times` | rounded to 12 significant digits; within a billionth of `max` it counts as `max` (2.8) |
| rows of one svm fit | at most `max_rows`, 5,000 by default and never fewer than 100; of each class at least 10, or all it has (4.1.3) |
| fast profile row cap | 2,000 |
| resamples and shuffles | 1,000 (`full`), 200 (`fast`): the interval, the p-value, and the stand-in of step 12a's floor |
| shuffles of each feature, or set of copies, for the statement of step 12a | 5, on a stream of their own (D77, D78 point 7) |
| columns named in `headline.rests_on` | at most 5 (step 12a; D78 point 1) |
| interval level | 95%, percentile |
| too small to profile | fewer than 100 usable rows; fewer than 10 of a class, of every class with three or more (step 6; D88 point 3) |
| too few entities to split (grouped scheme) | fewer than 6 units; fewer than 5 left for the folds once the holdout is taken (D57) |
| too few holdout entities for an interval (grouped scheme) | fewer than 30 units in the holdout (D57) |
| a unit that is named (grouped scheme) | one that holds a quarter or more of the rows it is drawn among: 4 × its rows ≥ those rows (step 7; D66) |
| years of a date written as a whole number | 1900 to 2100, both included: 19000101 to 21001231 (step 5, rule 2a; D66) |
| a column of such dates | at least 2 distinct values that read as dates, and at least 9 for each distinct value that does not, or at least 5 beside at most 2 that do not (step 5, rule 2a; D69, D72) |
| an entity the fast profile's cap always keeps | one that holds a quarter or more of the usable rows: 4 × its rows ≥ those rows (step 6; D72) |
| the leak screen: rows left unscored for rule 2 | of the pooled validation rows, the ⌈1%⌉ that the reader misses by most and the ⌈1%⌉ that the baseline misses by most, at least one row each; none when twice that number is not less than the rows (step 8; D74) |
| the leak screen: training rows set aside (regression) | rows whose target lies more than 10 median deviations from the median target, or more than 10 median steps from its previous value, when they are at most ⌊1%⌋ of the training rows, never fewer than one row being allowed; when they are more, none (step 8; D74) |
| the leak screen: pairs needed for a share against the order | at least 20 pairs of neighbouring distinct values of the column, so at least 21 distinct values (step 8; D76, D77 point 4) |
| the leak screen: a numeric column read by its levels | at least 5 training rows, the column not missing, for each distinct value among them (step 8; D77 point 3) |
| the leak screen: rows the reading by levels must score to have a value | at least 20 pooled validation rows, and in a classification at least 10 of each class, or every one of that class (step 8; D78 point 5); with three or more classes that floor for each class, and the scored rows holding every class (D88 point 4) |
| the leak screen: the direct reader with three or more classes | `DecisionTreeClassifier(max_leaf_nodes=<the number of classes>, min_samples_leaf=1, random_state=seed)`; with two classes `max_depth=1, min_samples_leaf=1`, as before (step 8; D88 point 4) |
| class codes handed to the models | 0 to *k*−1 in the sorted order of `task.classes` (step 4; D88 point 2) |
| the tolerance of a tie in the multiclass p-value | 1e-12 × max(1, \|observed skill\|) (step 12; D88 point 2) |
| too few training rows to choose between configurations (grouped scheme) | a fold with fewer than 50 training rows and fewer training rows than validation rows (step 9; D74) |
| values looked at for one far outside its column | the 3 outermost distinct values at each end, each against the spread of the 10 distinct values after the next one inward; at least 3 distinct values (step 11; D74) |
| one-hot levels kept per column | 30 |
| seed | a whole number from 0 to 4,294,967,295 (D45) |
| digits of a number in the console summary | at least four significant: within 0.0005 × \|value\| (D46) |
| digits of a fraction of a second in an ISO 8601 time value | one to nine (D52) |
| whole-number time keys kept as integers | when the column holds a magnitude above 2⁵³ = 9,007,199,254,740,992 (D50, D53) |

### 4.3 Cut-offs (D23, D28, D30, D33, D34, D48, D74, D76, D77, D78, D80, D88; measurements in section 10)

| Cut-off | Value |
|---|---|
| leak: single-column cross-validated skill, with the rows of 4.2 left unscored | at least 0.98: excluded |
| leak warning: the same skill, every row scored | at least 0.90, in a column that is not excluded: kept, with the `strong_single_column` warning |
| leak warning, second reading: the share against the column's order, between rows of neighbouring distinct values, for a numeric column of a regression whose skill has a value below 0.90 | at most 0.10, and the same share for the previous value above 0.10 or without a value: kept, with the same warning (step 8; D76, D77 point 4) |
| the near-perfect warning | a headline skill of 0.98 or more (step 12a; D77 point 2) |
| a column named in `headline.rests_on` | a fall of at least 0.05 and at least the half-width of the headline skill's interval, or of its stand-in (step 12a; D80 point 1) |
| two numeric columns of the final fit's matrix that are copies | they agree, or one agrees with the other's negation, within 1e-9 in every training and holdout row (step 12a; D78 point 3, D80 point 4) |
| a time-ordered holdout that is named | half of the rows split or more: 2 × holdout rows ≥ training + gap + holdout rows (step 7; D77 point 6, D78 point 7) |
| leak: missing by class | more than 95% of one class and less than 5% of the other; with three or more classes, more than 95% of one class and less than 5% of another (step 8; D88 point 4) |
| leak warning, the class reading (three or more classes) | a class told from the rest with a skill of 0.98 or more by the better reader, in a column that is not excluded and not warned about by rule 3: kept, with the same warning (step 8; D88 point 4) |
| id-like, text column | distinct values more than 95% of the usable rows |
| id-like, whole-number column | every value distinct, and consecutive or strictly ordered in file order (D19); or more than 95% of the values distinct and the distinct values filling at least half of their range (step 5, rule 8b; D74) |
| free text | distinct values more than 50% of the non-missing values |
| numeric coercion | at least 90% of the non-missing values parse as numbers |
| numbers with separators | at least 90% of the non-missing values parse as numbers or are numbers with thousands separators, and at least one is such a number: excluded (step 5, rule 4a) |
| date-like | datetime type, or at least 95% of the non-missing values match a form of 4.5; or whole numbers or eight-digit text judged by their distinct values: at least two read as a calendar date `YYYYMMDD`, and at least nine do for each that does not, or at least five beside at most two (step 5, rule 2a; D66, D69, D72; measured in 10.9) |
| small holdout warning | fewer than 50 holdout rows of the rarer class (classification; with three or more classes, of the rarest: D88) or in all (regression) |
| no block-bootstrap interval | fewer than 30 distinct holdout timestamps |
| a panel under `group_col=False`: the `autocorrelated_panel_target` warning (D23, D63). It decides no stop | lag-1 autocorrelation above 0.5 |
| one row carries a squared error: the `largest_row_dominates` warning | a share above 0.5 (step 11; D74) |
| a value far outside its column: the `extreme_value` warning | its gap to the next value inward more than 30 times the spread of the ten distinct values after that one (step 11; D74, D76) |
| feature value too large for the tree models | a magnitude above 3.4028234663852886e+38, the largest 32-bit float: read as missing, like an infinite value (step 5; D48) |
| copies of holdout rows among the training rows, with no time column | more than 1% of the holdout rows **and** at least 10 of them: the run stops, or with `duplicates="keep"` is warned about (step 8a; D49, D53; measured in 10.6). Unchanged by the fifth pass (D60) and by the sixth (D62) |

### 4.4 Missing-value spellings

On load, pandas' default missing-value tokens count as missing and never as
coerced (D22): the empty cell, `n/a`, `N/A`, `NA`, `NaN`, `nan`, `-NaN`,
`-nan`, `null`, `NULL`, `None`, `#N/A`, `#N/A N/A`, `#NA`, `<NA>`, `1.#IND`,
`-1.#IND`, `1.#QNAN`, `-1.#QNAN`. The tool passes no `na_values` and no
`keep_default_na`.

### 4.5 Date forms

A text value is date-like when, after stripping, the whole of it matches one of
these, case-insensitively. `Y` is four digits; `M` is 1 to 12 and `D` is 1 to
31, each with or without a leading zero; `Mon` is an English month name, full
or abbreviated (`Jan`, `January`, `Sep`, `Sept`); each may be followed by a
time: `T` or a space, `H:MM` or `HH:MM`, optional `:SS`, optional fraction,
optional `Z` or offset.

`Y-M-D`, `Y/M/D`, `D/M/Y`, `M/D/Y`, `D-M-Y`, `M-D-Y`, `D.M.Y`,
`D-Mon-Y` or `D Mon Y`, `Mon D, Y` or `Mon D Y`.

Never pandas' lenient date parser, which accepts `1,200`, `May`, `09:30`,
`2024Q1` and `1/2` as dates. This list decides only whether a column is
*excluded as a date*. It is never used to order rows: the time column has its
own, stricter rule (step 3).

One form is not text in a date form and is a date all the same (D66): **a
whole number, or text of eight digits, written `YYYYMMDD`.** It has a rule of
its own, rule 2a of step 5, which counts the column's distinct values and not
a share of its cells: a sentinel such as `99991231` can fill a third of a
column of dates and is still one value (D69, D72). Unlike the forms above it
also orders rows, as the numbers they are, and then a value that is no date
stops the run (step 3).

---

## 5. Output

### 5.1 `predictions.csv` (D14, D88)

Comma-separated, UTF-8, a header line `row,y_true,y_pred`, one line per holdout
row, in increasing `row`. **With three or more classes the header line is
`row,y_true,p_0,...,p_{k-1}`** (D85 point 3, D88 point 2): `row` and `y_true`
as below, then one column for each class, `p_i` being the predicted
probability of `task.classes[i]`, in the order of `task.classes`. There is no
`y_pred` column: the same name would hold a probability in one run and a
label in the next. Every value is finite. With two classes and in a
regression the file is as it was, byte for byte. So the gate can recompute
the headline and every class score from the file (5.3).

| Column | Meaning |
|---|---|
| `row` | Zero-based position of the row in the loaded source, counted before any row is dropped. For a CSV, blank lines are not counted. For a DataFrame it is the position, not the index label. |
| `y_true` | The target of that row, as it is in the source; a text value without the white space round it (step 4; D46), so a cell written `yes ` shows `yes`, in the file and in `ProfileResult.predictions`. A target that step 1a reads as numbers or booleans shows the value read: the number `1.5` for `Decimal("1.50")` (D51). |
| `y_pred` | Classification: predicted probability of the positive class. Regression: the predicted value. Always finite: a configuration whose prediction is not finite is failed and never written (steps 9 and 10; D44). Absent with three or more classes. |
| `p_0` … `p_{k-1}` | Three or more classes only: `p_i` is the predicted probability of `task.classes[i]`, column *i* of `predict_proba` (2.6). The rows need not sum to one. Always finite, as `y_pred`. |

### 5.2 `profile.json`

UTF-8 JSON. NaN and infinity never appear: a value that cannot be computed is
`null` and something nearby says why.

**A null stands only where this section says one may, for the reason given
there (D44).** A field typed "number" below always holds a finite number. A
field typed "number or null" is null only in the cases listed beside it. A
number that comes out infinite or not-a-number is never written as null: its
configuration is failed, or the run stops with `non_finite_score` (section 3,
"Numbers that are not finite"). `ProfileResult.headline` and `to_dict()` hold
these values as they are: a number is a finite number and a null is `None`,
never NaN, so a test reads them without converting anything first. (In the
DataFrames a null cell is NaN or `None`, as 2.3 says; an infinity appears in
none of them.)

Top-level keys, all always present:
`meta`, `input`, `rows`, `columns`, `task`, `validation`, `headline`,
`baselines`, `cv`, `models`, `warnings`, `limitations`.

**`meta`**

| Key | Type | Meaning |
|---|---|---|
| `tool` | string | `"predictable-professor"` |
| `schema_version` | integer | `1` |
| `profile` | string | `"full"` or `"fast"` |
| `seed` | integer | the seed used |
| `n_jobs` | integer | the number of cores used: the argument, or `os.cpu_count()` for `-1` |
| `versions` | object | `python`, `pandas`, `numpy`, `scikit-learn`, `threadpoolctl`: version strings |
| `timing` | object | at least `seconds` (number). **The only place a clock value may appear.** |

**`input`**

| Key | Type | Meaning |
|---|---|---|
| `source` | string | the path exactly as given, or `"<DataFrame>"` |
| `kind` | string | `"csv"` or `"dataframe"` |
| `target` | string | |
| `time_col` | string or `false` | the `time_col` argument as passed: a column's name, or `false` for the caller's statement that the order of the rows in time does not matter. **Never null in a finished run:** a call that says nothing does not finish (D63) |
| `task` | string | the task as requested: `auto`, `classification` or `regression` |
| `gap` | integer | |
| `n_rows` | integer | rows loaded |
| `n_columns` | integer | columns loaded |
| `duplicate_rows` | integer | rows that exactly repeat an earlier row; they are kept. A cell that cannot be hashed (a list, a dictionary, a set) is compared by its text, so rows that repeat are counted on such a table too (D72) |
| `duplicates` | string | the `duplicates` argument as passed: `"error"`, `"keep"` or `"group"` (D49, D57) |
| `group_col` | string or `false` | the `group_col` argument as passed: a column's name, or `false` for the caller's statement that no rows belong together. **Never null in a finished run** (D57, D63) |
| `roles` | object | the `roles` argument as passed (D90): each key a column's name, each value `"feature"` or `"excluded"`, the keys in the order of the table's columns whatever order they were passed in. `{}` when the caller passed `None` or an empty mapping. Always present. Each key and each value is plain text: in the result object as in the file it is of the exact type `str`, whatever subclass of `str` the caller passed (D91) |
| `models` | array of strings | the names of the families whose configurations are in the models table, in table order (D92): the profile's default set when the caller passed none, the caller's families in the fixed order of 4.1 when `models` was passed, the seam's families under the seam. Always present |
| `max_iter` | integer | the `max_iter` argument (D75, D92). Always present; 1000 when the caller passed none |
| `folds` | integer | the `folds` argument (D108, D111). Always present; 5 when the caller passed none |
| `params` | object | every value that ran for each parameter the caller's `params` set (D108, D110): `{family: {parameter: [values]}}`, the families and the parameters in the fixed order, a range as the numbers it is, each value once and as the estimator was handed it, a value that is itself a list as a list. `{}` when nothing was set. Always present. Under the seam, what was read, although no family of the seam's reads it |

**`rows`**: a list of exactly these seven records `{item, count}`, in this
order: `loaded`, `dropped_missing_target`, `dropped_missing_time`,
`dropped_gap`, `dropped_row_cap`, `training`, `holdout`. Always:
`loaded` = the four `dropped_` counts + `training` + `holdout`.

**`columns`**: one record per input column, in file order.

| Key | Type | Meaning |
|---|---|---|
| `name` | string | |
| `position` | integer | zero-based column position |
| `dtype` | string | the pandas type as loaded (informative). For an object column that step 1a reads as numbers it is still `object` (D51) |
| `role` | string | `target`, `time`, `group`, `feature` or `excluded`. `group` is the declared entity column (D57): it is not a feature and no rule of step 5 is applied to it |
| `kind` | string or null | for a feature, `numeric` or `categorical` (pinned), and the same for a column excluded with the reason `excluded_by_caller`, which keeps the kind it would have had as a feature (D90); null for the entity column; for other roles informative |
| `reason` | string or null | for an excluded column: `constant`, `id_like`, `datetime`, `free_text`, `numeric_with_separators`, `suspected_leak`, `all_missing`, `unsupported_type` or `excluded_by_caller` (D90); otherwise null |
| `leak_rule` | string or null | for a suspected leak, and for a feature that the leak screen would have excluded and the caller's `roles` kept (step 8; D90): `predicts_target` or `missing_by_class`; otherwise null |
| `n_missing` | integer | missing cells among all loaded rows, as loaded. A target cell that holds only white space loaded as text and is not counted here; its row is counted in `rows.dropped_missing_target` (step 2) |
| `n_coerced` | integer | non-missing text cells that did not parse, among all loaded rows, in a column read as numeric by rule 5 of step 5; otherwise 0 |
| `n_infinite` | integer | among all loaded rows of a numeric feature column, the infinite cells and the finite cells too large for the tree models, a magnitude above 3.4028234663852886e+38 (step 5; D48). For the target and for the time column, in whatever role they hold a number: their infinite cells, each of which is a missing target or a missing time value (steps 2 and 5; D57); for an object target that is not read as numbers, its infinite floats. Otherwise 0, and always 0 for the entity column |
| `n_imputed` | integer | for a feature, its missing cells (as loaded, coerced or infinite) among the training and holdout rows; otherwise 0 |
| `shuffled_score` | number or null | for a feature, the chosen configuration's score on the holdout with the feature's holdout values shuffled among the holdout rows, the mean of five shuffles; copies of one another share it (step 12a; D77, D78). Null for a column that reached no model, and for a feature that a `shuffled_score_not_computed` warning names |
| `shuffled_skill` | number or null | the skill of `shuffled_score` against the headline baseline, as step 11 computes skill. Null where `shuffled_score` is, and when `headline.skill` is null |
| `skill_fall` | number or null | `headline.skill` − `shuffled_skill`: how far the headline falls with the feature shuffled. It may be negative. Null where `shuffled_skill` is |

**`task`**

| Key | Type | Meaning |
|---|---|---|
| `type` | string | `classification` or `regression`; `classification` with any number of classes: there is no third value, and the number of classes is `n_distinct` (D88 point 1) |
| `decided_by` | string | `rule` (from `task="auto"`) or `declared` |
| `n_distinct` | integer | distinct target values among the usable rows, text read without the white space round it (step 4): the evidence |
| `target_dtype` | string | pandas type of the target as loaded (`object` for one that step 1a reads as numbers) |
| `classes` | list or null | the classes in sorted order, two or more, each a boolean, a number or text (step 4; D53), text without the white space round it; null for regression. Class *i* of the list has the code *i* handed to the models and is `p_i` of `predictions.csv` with three or more classes (D88 point 2). Until D88 the list always held two |
| `positive_class` | value or null | the second of `classes` when there are two; null with three or more (D88 point 1) and for regression |

**`validation`**

| Key | Type | Meaning |
|---|---|---|
| `scheme` | string | `random`, `grouped` or `time_ordered`. `grouped`: no time column, and the rows were split as whole units (step 7): an entity column was declared, or `duplicates="group"` found rows that agree in every feature (D57, D62) |
| `holdout_share` | number | holdout ÷ (training + holdout + gap rows) |
| `n_folds` | integer | `input.folds` |
| `stratified` | boolean | true for classification under the random and the grouped scheme |
| `gap` | integer | |
| `time_col` | string or null | the time column used, or null. Null when `input.time_col` is `false` |
| `time_form` | string or null | `datetime`, `numeric` or `iso8601` |
| `train_end` | string, number or null | the last training timestamp |
| `holdout_start` | string, number or null | the first holdout timestamp |
| `holdout_end` | string, number or null | the last holdout timestamp |
| `n_train_timestamps` | integer or null | distinct training timestamps |
| `n_holdout_timestamps` | integer or null | distinct holdout timestamps |
| `timestamps_unique` | boolean or null | whether every timestamp holds one row. Since D74 the previous value does not depend on it (step 11) |
| `folds` | list | one record `{fold, training_rows, validation_rows, gap_rows, scored}` for each selection fold, `fold` from 1 to `n_folds` |
| `caveat` | string or null | under the random scheme, the fixed caveat; under the grouped scheme, the fixed caveat of that scheme (5.4); null under time order |
| `n_holdout_copies` | integer or null | under the random and the grouped scheme, the holdout rows that have a copy among the training rows (step 8a; D49); null under time order, where no count is made |
| `holdout_copy_share` | number or null | `n_holdout_copies` ÷ the holdout rows; null under time order |
| `n_rows_same_features` | integer or null | with `duplicates="group"` and no time column: the rows, among those split, that agree with another of them in every feature column of step 5, whatever their targets (step 7; D62). 0 when no two agree. Null with any other value of `duplicates`, and under time order. Until D66 the key was `n_rows_with_copies`, which is no longer written: a copy, at step 8a, agrees in the target too |
| `group_col` | string or null | the entity column used, or null. Null when `input.group_col` is `false` |
| `n_groups_training` | integer or null | the units among the training rows (step 7): entities, or under `duplicates="group"` sets of rows that agree, joined with entities. Under time order with an entity column: the entities that have a training row. Null when the rows were split one by one and no entity column was declared |
| `n_groups_holdout` | integer or null | the same for the holdout rows. Under the grouped scheme no unit is counted on both sides; under time order an entity usually is |
| `n_holdout_without_previous` | integer or null | regression under time order with an entity column: the holdout rows whose entity has no row at least `gap + 1` timestamps earlier (step 11; D57). Null otherwise |

The seven time fields are null under the random and the grouped scheme. A timestamp is written
as `YYYY-MM-DDTHH:MM:SS` (with a fraction if it has one; in UTC if the column
carried a zone) for the `datetime` and `iso8601` forms, and as a number for the
`numeric` form. Where the keys are 64-bit integers (step 3; D50) it is
**exactly that whole number, written as an integer**, so that one above 2⁵³ is
not written as the nearest float.

**`headline`** (also `ProfileResult.headline`)

| Key | Type | Meaning |
|---|---|---|
| `metric` | string | `roc_auc` or `mse`; `roc_auc_ovr` with three or more classes, the mean of the classes' ROC AUC against the rest (step 11; D88 point 2) |
| `score` | number | the chosen configuration's score on the holdout |
| `model` | string | the chosen configuration, as in `models.config` |
| `baseline` | string | `chance`, `training_mean` or `previous_value` |
| `baseline_score` | number | 0.5, or the baseline's squared error on the holdout, which may be 0 |
| `skill` | number or null | step 11; null when `baseline_score` is 0, with the `skill_undefined` warning (D36) |
| `interval_method` | string or null | `bootstrap_rows` (random scheme), `bootstrap_groups` (grouped scheme; D57), `bootstrap_blocks` (time order), or null when there is no interval |
| `interval_level` | number | 0.95 |
| `interval_low`, `interval_high` | number or null | the interval on `score`; null when `interval_method` is null |
| `skill_low`, `skill_high` | number or null | the interval on `skill`; null when `interval_method` is null, and when skill could be computed in fewer than half of the resamples (step 12): always so when `skill` is null (`skill_undefined`), and otherwise with the `no_skill_interval` warning |
| `n_resamples` | integer | 1,000 or 200 |
| `n_resamples_used` | integer | resamples in which the score could be computed |
| `n_resamples_skill_used` | integer | of those, the resamples in which skill could be computed too: the ones whose baseline error was not zero. Equal to `n_resamples_used` for classification |
| `block_length` | integer or null | under `bootstrap_blocks` |
| `interval_reason` | string or null | why there is no interval on the score |
| `p_value` | number or null | step 12; null under time order, under the grouped scheme (D57), and when `skill` is null. A p-value is reported only under the random scheme, and only when `skill` is a number (D44) |
| `n_permutations` | integer or null | shuffles used; null when there is no p-value |
| `p_value_reason` | string or null | why there is no p-value |
| `largest_row_share` | number or null | regression: the share of the chosen configuration's squared error on the holdout that its largest row carries, above 0 and at most 1 (step 11; D74). Null for classification, and when that squared error is exactly zero |
| `largest_row` | integer or null | that row, by its number in the loaded source: a `row` of `predictions.csv`. Null when the share is |
| `baseline_largest_row_share` | number or null | the same for the headline baseline's squared error on the holdout. Null for classification, and when `baseline_score` is 0 |
| `baseline_largest_row` | integer or null | that row; null when the share is |
| `rests_on` | list | what the headline rests on (step 12a; D78 point 1, D80): records `{column, skill_fall}` for the features whose `skill_fall` is at least `rests_on_floor`, at most five, largest first, ties in file order. Empty when no fall reaches the floor, and when `skill` is null |
| `rests_on_floor` | number or null | the larger of 0.05 and the half-width of the skill interval, or of its stand-in where the skill has no interval (step 12a; D80 point 1). Null exactly when `skill` is null |
| `class_scores` | list or null | always present (D85 point 2, D88 point 2). Null for regression and with two classes. With three or more classes one record for each class, in the order of `task.classes`: `{class, n_holdout, score, skill}`, `class` being the class value as `task.classes` writes it, `n_holdout` its holdout rows, `score` its ROC AUC against the rest on the holdout (step 11) and `skill` 2 × `score` − 1. No interval and no p-value for a class |

**`baselines`**: a list of records `{name, score, used}`. Classification: one,
`chance`. Regression: `training_mean`, and under time order also
`previous_value`: with an entity column or without one, with unique
timestamps or repeated ones (step 11; D74). Exactly one has `used` true and
it is the headline baseline. A score of 0 is reported as it was measured.

**`cv`**

| Key | Type | Meaning |
|---|---|---|
| `metric` | string | `roc_auc` or `mse`; `roc_auc_ovr` with three or more classes (D88 point 2) |
| `greater_is_better` | boolean | true for `roc_auc` and `roc_auc_ovr` |
| `n_folds` | integer | `input.folds` |
| `n_scored_folds` | integer | |
| `n_configurations` | integer | rows of the models table |
| `chosen` | string | the chosen configuration |
| `chosen_mean`, `chosen_std` | number, number or null | its mean and spread across folds |
| `largest_row_share`, `largest_row` | number or null, integer or null | those of the chosen configuration's record in `models` (step 11; D74) |
| `baseline_largest_row_share`, `baseline_largest_row` | number or null, integer or null | regression: the share of the headline baseline's squared error over the pooled validation rows of the scored folds that its largest row carries, and that row by its number in the loaded source (step 11; D74). Null for classification, and when that squared error is exactly zero |

**`models`**: one record per configuration, in family order then grid order.

| Key | Type | Meaning |
|---|---|---|
| `config` | string | `<family>-<index>` |
| `family` | string | |
| `params` | object | the grid arguments of this configuration; of a family the caller's `params` set, exactly the parameters it set, each with this configuration's value (2.8) |
| `status` | string | `fitted` or `failed`: failed when it raised, predicted a value that is not finite or scored a fold with a number that is not finite during selection (step 9), or raised or predicted a value that is not finite after it was chosen (step 10) |
| `error` | string or null | the error text of a failed configuration |
| `fold_scores` | list | one entry for each selection fold, a number or null. Null where the fold was not scored; all null for a configuration that failed during selection. One that failed after it was chosen keeps the scores it had (D38) |
| `cv_mean` | number or null | mean of the scored folds; null for a configuration that failed during selection, and for no other: a configuration with status `fitted` always has a finite `cv_mean` |
| `cv_std` | number or null | their sample standard deviation; null with fewer than two, and for a configuration that failed during selection |
| `chosen` | boolean | true for exactly one, which has status `fitted` |
| `largest_row_share` | number or null | regression: the share of this configuration's squared error over the pooled validation rows of the scored folds that its largest row carries (step 11; D74). Null for classification, for a configuration that failed during selection, and when that squared error is exactly zero. One that failed after it was chosen keeps the value it had |
| `largest_row` | integer or null | that row, by its number in the loaded source: a training row. Null when the share is |

**`warnings`**: a list of records `{code, column, message}` (2.5). May be empty.

**`limitations`**: the list of nine sentences of 5.4, exactly, in order.

### 5.3 Reconciliation rules

1. `rows.loaded` equals the rows of the source; it equals the four dropped
   counts plus training plus holdout.
2. Every source column appears exactly once in `columns`.
3. `predictions.csv` has one row per holdout row, and each `y_true` equals the
   target of that row in the source (text compared without the white space
   round it). Its header is `row,y_true,y_pred` for a regression and with two
   classes, and `row,y_true,p_0,...,p_{k-1}` with *k* ≥ 3 classes, *k* being
   the length of `task.classes` (D88 point 2).
4. `headline.score` equals the metric recomputed from `predictions.csv`;
   `headline.skill` follows from it and the baseline as in step 11, and is
   null when the baseline's score is 0. With three or more classes the metric
   is recomputed from the `p_i` columns (rules 22 and 23).
5. Every part of `ProfileResult` equals the matching part of `profile.json`.
6. The same seed gives an identical `profile.json` and `predictions.csv`, apart
   from `meta.timing` (and `meta.n_jobs` when `n_jobs` differs).
7. Under the grouped scheme with an entity column, no entity of a holdout row
   (the rows of `predictions.csv`, read against the source) is the entity of a
   training row, and `validation.n_groups_training` and `n_groups_holdout` are
   the numbers of entities counted so (D57).
8. Under the grouped scheme the rows of `predictions.csv` are whole units, at
   least a quarter of the rows split, and no unit among them could be spared:
   property 3 of step 7, which can be counted from the two files and the
   source (D64).
9. `input.time_col` and `input.group_col` are each a column's name or `false`
   (D63).
10. In a finished run with `duplicates="group"` and no time column, no
    combination of the values of the columns with the role `feature` (a
    column the caller forced in among them: D91) is held
    by a row of `predictions.csv` and also by a training row: counted from the
    two files and the source, each value compared as step 8a compares it
    (D69).
11. Under the fast profile with an entity column and no time column, when the
    cap left rows out: every entity that holds a quarter or more of the
    usable rows is whole among the training and holdout rows (D72). A test
    counts it through the seam; the gate from the row counts of a table built
    so that they tell.
12. For a regression, `headline.largest_row_share` equals the largest value
    of (`y_true` − `y_pred`)² over the rows of `predictions.csv` ÷ the sum of
    those values, and `headline.largest_row` is the `row` of a line that has
    that largest value: the first of several, as step 11 orders them. Both
    are null when the sum is zero, and for a classification (D74).
13. `cv.largest_row_share` and `cv.largest_row` equal those of the record of
    `models` whose `chosen` is true.
14. The number of `largest_row_dominates` records in `warnings` equals the
    number of these four that are above 0.5, a null not being above it:
    `headline.largest_row_share`; `headline.baseline_largest_row_share`; the
    largest `largest_row_share` among the records of `models`; and
    `cv.baseline_largest_row_share` (D74).
15. `selection_not_made` is among the warnings, once, exactly when
    `validation.scheme` is `grouped` and some record of `validation.folds`
    has `training_rows` below 50 and below its `validation_rows`. Every
    record of `models` before the chosen one then has status `failed` (D74).
16. In a regression under time order `baselines` holds both `training_mean`
    and `previous_value`, whatever `validation.timestamps_unique` and
    `validation.group_col` say (D74).
17. In every record of `columns` whose `role` is not `feature`,
    `shuffled_score`, `shuffled_skill` and `skill_fall` are null. For a
    feature that no `shuffled_score_not_computed` warning names,
    `shuffled_score` is a number; `shuffled_skill` equals 2 ×
    `shuffled_score` − 1 (classification, with any number of classes) or
    1 − `shuffled_score` ÷
    `headline.baseline_score` (regression), and `skill_fall` equals
    `headline.skill` − `shuffled_skill`, both null when `headline.skill` is.
    A feature that such a warning names has all three null (D77, D78).
18. `headline.rests_on_floor` is null exactly when `headline.skill` is. It is
    otherwise at least 0.05, and equals the larger of 0.05 and (`skill_high`
    − `skill_low`) ÷ 2 when those two are numbers (D80).
19. `headline.rests_on` lists, as `{column, skill_fall}`, exactly the features
    whose `skill_fall` is at least `headline.rests_on_floor`, at most five, by
    `skill_fall` from the largest, ties by `position`; each `skill_fall`
    equals that of the column's record (D78, D80).
20. `near_perfect_headline` is among the warnings, once, exactly when
    `headline.skill` is 0.98 or more (D77).
21. `holdout_far_above_quarter` is among the warnings, once, exactly when
    `validation.scheme` is `time_ordered` and 2 × `rows.holdout` ≥
    `rows.training` + `rows.dropped_gap` + `rows.holdout` (D77, D78).
22. `headline.class_scores` is null for a regression and with two classes.
    With three or more classes it holds one record for each class of
    `task.classes`, in that order, and for each class *i* the ROC AUC of the
    column `p_i` of `predictions.csv` against "`y_true` is `task.classes[i]`",
    ties sharing their average rank, recomputed from the file, equals its
    `score`; its `class` equals `task.classes[i]`, its `n_holdout` the lines
    of the file whose `y_true` is that class, and its `skill` 2 × `score` − 1
    (D88 point 2).
23. With three or more classes `headline.metric` and `cv.metric` are
    `roc_auc_ovr`, `headline.score` equals `float(numpy.mean(...))` of the
    class values of rule 22, in class order, `headline.baseline_score` is 0.5
    and `headline.skill` 2 × `headline.score` − 1; `task.positive_class` is
    null (D88 points 1 and 2).
24. `input.roles` is an object whose keys are names of `columns`, in the
    order of their `position`, each with the value `"feature"` or
    `"excluded"`; no key is the column with the role `target`, `time` or
    `group` (D90).
25. The columns with the role `excluded` and the reason `suspected_leak` are
    exactly those a `suspected_leak` warning names. The columns with the
    role `feature` and a `leak_rule` that is not null are exactly those a
    `leak_screen_overridden` warning names, and each is a key of
    `input.roles` with the value `"feature"`. Every column with the reason
    `excluded_by_caller` is a key of `input.roles` with the value
    `"excluded"`; every column a `role_overridden` warning names has the
    role `feature`, the kind `numeric`, and is a key of `input.roles` with
    the value `"feature"` (D90).
26. `input.models` equals the distinct values of `models[].family`, in the
    order of the models table. A `default_family_left_out` warning is present
    exactly when the caller passed `models`, no seam is in force and a
    default family of the profile is not in `input.models` (D92).
27. Every configuration that a `not_converged` warning names is in the
    models table and is a `linear` configuration of a classification, one of
    a regression whose solver goes step by step, a `lasso` or a `network`
    configuration, or an `svm` one;
    `input.max_iter` is a whole number of at least 1 (D75, D92, D109).
28. `input.folds`, `validation.n_folds`, `cv.n_folds`, the number of records
    of `validation.folds` and the length of every `models[].fold_scores` are
    one number, from 2 to 20. Under the random and the grouped scheme the
    `validation_rows` of `validation.folds` add up to `rows.training` (D111).
29. For every family that `input.params` names, the `params` of its records
    in `models` are every combination of the values listed there, the first
    parameter changing slowest; no other family is named in it, and every
    other family's records are its usual settings (D108, D110).
30. `svm_rows_drawn` is among the warnings, once, exactly when some fit of the
    `svm` family was handed more rows than its `max_rows`: a scored fold's
    `training_rows`, or `rows.training` when the chosen configuration is an
    svm (D109).

### 5.4 Fixed texts

The random-split caveat (`validation.caveat` under the random scheme), exactly:

> Random split: this number is optimistic if the rows are ordered in time or one entity appears on many rows.

The caveat of the grouped scheme (`validation.caveat` under it; D57), exactly:

> Random split of whole entities: this number is optimistic if the rows are ordered in time.

Three fixed passages were added by the sixth pass (D62, D66). Each is a part
of a message whose other words are open: the message holds the passage exactly
as written here, final point included.

In the message of `holdout_copies_in_training`, when each answer fits, `keep`
first:

> Pass duplicates='keep' (--duplicates keep) if the repeated rows are different cases that look alike, as in a table of few-valued columns. Pass duplicates='group' (--duplicates group) if they are one case recorded more than once: no combination of feature values is then on both sides of the split. Or remove the repeated rows.

In the message of each `large_group_kept_in_training` warning, after the
unit's rows and its share:

> It is kept among the training rows and the holdout is made of smaller units: the headline does not test it.

In the message of each `large_group_is_holdout` warning, after the unit's rows
and its share:

> The units smaller than a quarter do not together hold a quarter, so this one unit is the holdout: the headline rests on it alone.

Two more were added by the seventh pass (D69, D72), held in the same way.

In the message of the `same_features_grouped` warning, what `"group"`
measures:

> With duplicates='group' the headline measures whether a combination of feature values that the model has not seen can be predicted. On a table of few-valued columns that can give negative skill where duplicates='keep' finds signal.

The message of each `date_column_undeclared` warning holds three things: the
column's name in quotes as Python's `repr` writes a text; the text
`time_col=False`; and **the caveat of the scheme the run used, exactly as
`validation.caveat` has it**: the first caveat above under the random scheme,
the second under the grouped scheme, whether that scheme came from an entity
column or from `duplicates="group"`. Until D69 the message said that the rows
were split at random under either (the sixth review, finding 5).

One more was added by the eighth pass (D74 point 1), held in the same way.

In the message of the `autocorrelated_panel_target` warning, where NAME is
the run's headline baseline as `headline.baseline` has it, `training_mean` or
`previous_value`:

> Skill is measured against the baseline NAME. With no entity column the previous value of a row is the mean target of the timestamp before, over every series at once: if the rows are several series, declare group_col, and each series is measured against its own previous value.

Two more were added by the ninth pass (D77 point 6, D78 point 6), held in the
same way.

In the message of the `holdout_far_above_quarter` warning:

> The models were fitted on the rows before it and the headline is measured on it: fewer rows were learned from than the split usually leaves.

In the message of a `suspected_leak` warning for a column read by its levels
(step 8) and excluded by rule 2, after the reason:

> If it names the entity each row belongs to, declare it as group_col (--group-col): the rows of one entity are then kept together.

The tenth pass adds no passage of this kind (D88). It pins these texts as
parts of messages whose other words are open, each held exactly:

- the message of `whole_number_regression_target` ends
  `declare task='classification' if its values are classes.`;
- the message of `task_ambiguous` holds `task='classification'` and
  `task='regression'` (step 4);
- with three or more classes, the message of a `fold_not_scored` warning holds
  `its training or validation rows lack a class` (step 7), and the reason of
  an interval left out for want of resamples holds
  `(the others lacked a class)` (step 12);
- with three or more classes, the console summary's line begins `per class:`
  and holds `lowest` and `highest` (2.2).

What the messages of `class_missing`, of the class floor and of the class
reading must name is in section 11.

The two caveats and the nine sentences below were read against D63, and none
of them is false under it: the caveat of the random scheme says what the
number is *if* the rows are ordered in time or an entity has many rows, and
the caller has now said, in the call, that neither is so.

The limitations statement (`limitations`), exactly these nine strings, in this
order, on every run whatever its scheme or task (8 is D27, 9 is D29):

1. `Predictability here means how well these model families did on this data under this validation scheme.`
2. `Low skill is not proof that the target cannot be predicted.`
3. `High skill is not proof of cause.`
4. `A random split is optimistic when rows are ordered in time or one entity appears on many rows.`
5. `Look-ahead inside the caller's own features cannot be detected.`
6. `Classification skill and regression skill are on different scales and are not comparable.`
7. `A CSV file is read with pandas' types, so text identifiers can lose leading zeros; pass a DataFrame to control the types.`
8. `Intervals are approximate: they tend to be too narrow when the holdout is short and, under time order, when errors are serially correlated.`
9. `Negative skill means the models did worse than the baseline on the holdout; read it as no evidence of predictability.`

---

## 6. Loading rules and types (D3, D22, D28)

**A CSV path** is read with `pandas.read_csv(path, low_memory=False)` and no
other argument. Consequences, all measured on pandas 3.1.1 (section 9):

- Blank lines are not rows. A blank line is one that is empty or holds only
  spaces and tabs: that is what pandas skips, between rows and before the
  header alike. A line of only commas is a row of missing values.
- **The header is the first line that is not blank (D39).** Leading blank
  lines are skipped when the header is read, as pandas skips them, so the tool
  and pandas agree on which line is the header. Any other first line is
  content, to pandas and to the tool: a line of two quotes, of two quotes
  round a space, or of white space other than spaces and tabs (a form feed, a
  no-break space), is read as a header of one column. In a table of two
  columns or more the lines after it, the real header among them, then have
  more fields than the header: `input_error`, by the rule below. That holds
  before a header of two columns as before one of three, where pandas makes a
  plain index of the one leading field (measured 2026-11-20, section 9; D46).
- **A file that is not valid UTF-8 is an `input_error` wherever the first bad
  byte sits (D39):** in the header line, in the first data row, deep in a
  large file or in its last cell. An optional byte-order mark is ignored.
  pandas reads a file in pieces and an implementation that reads the header
  line itself meets a bad byte there first; every route ends in the same
  named error and none in a bare `UnicodeDecodeError`.
- The missing-value spellings of 4.4 load as missing. The tool cannot see what
  was written, so they are counted in `n_missing`, never in `n_coerced`.
- A cell such as `1,200` or `abc` in an otherwise numeric column makes the whole
  column load as text. When the text cells are of the `abc` kind, rule 5 of
  step 5 reads the column as numeric and counts those cells as coerced.
- A number written with thousands separators is never parsed: no `thousands`
  argument is passed, and the commas are not stripped afterwards. A column
  holding such values, throughout or in a single cell among plain numbers, is
  excluded by rule 4a of step 5 with the reason `numeric_with_separators` and
  a warning (D28, D34). A caller who wants the column used parses it and
  passes a DataFrame.
- **Duplicate column names stop the run** with `duplicate_columns`. pandas
  renames them silently (`a`, `a.1`), so the tool reads the header line itself
  (the first line that is not blank, UTF-8, an optional byte-order mark
  ignored) and compares the names before loading.
- A blank header cell is kept under pandas' name (`Unnamed: 3`) with a
  `blank_header` warning. Blank means empty. **A header cell that holds only
  white space is a name like any other (D42):** it is kept as it is written,
  with no warning, and two such cells of the same text are two columns of the
  same name, which stops the run with `duplicate_columns`. Names are compared
  as they are written: one space and two spaces are two names.
- Data rows with more fields than the header are an `input_error`. pandas does
  not report them when the first data row is the long one: it makes an index of
  the leading fields of every row and gives the header's names to the fields
  after them. A row number written in front of every row, with no name in the
  header, is lost in this way with nothing said; an extra field anywhere else
  puts each name to its left over its neighbour's values. **The index pandas
  returns cannot be used to detect this.** When the leading field is evenly
  spaced whole numbers (row numbers; 1, 4, 7; 3, 2, 1) the index is a
  `RangeIndex`, the type a well-formed file gives, and row numbers from 0 give
  the default index itself. A row longer than the first data row makes pandas
  raise `ParserError` (section 9; `docs/measurements/CP2`).

**A DataFrame** is used as it is. Its index is ignored. Column names are read
through `str()`; duplicates after that stop the run. Types a CSV cannot carry:

| DataFrame type | Treated as |
|---|---|
| nullable integer or float (`Int64`, `Float64`) | numeric; `pd.NA` is missing |
| boolean, nullable boolean | numeric 0 and 1 as a feature; a two-valued target is classification with `True` positive |
| category | text, through the string form of its values |
| datetime, with or without a zone | excluded as `datetime`; or the time column, as it is |
| generic objects that are all booleans, all whole numbers that fit in 64 bits, or numbers of any mixture (whole, float, `Decimal`), with or without empty cells | the typed column they stand for: boolean, whole-number or float (step 1a; D51) |
| generic objects that are all whole numbers, not all fitting in 64 bits (from a DataFrame, or from a CSV: pandas loads such a column so) | excluded as `unsupported_type`, with its warning; `task_unsupported` as the target; `time_column_invalid` as the time column (D50) |
| duration, period, interval, complex, bytes, mixed objects (a boolean beside a number among them), containers | excluded as `unsupported_type`, with an `unsupported_type` warning naming the column (D51) |
| sparse | as the dense column of its values |

A DataFrame and a CSV path give the same result for the types a CSV can carry:
integers and floats without missing values, floats with missing values, and
text. `input.source` and `input.kind` differ.

**What pandas does to whole numbers in a CSV** (measured on pandas 3.1.1,
`docs/measurements/CP5`; section 9). A column of whole numbers loads as
`int64` when every value fits, as `uint64` when every value is non-negative
and fits that, and exact in both. A column with a value beyond 64 bits loads
as generic objects holding Python integers, exact, which step 1a reads as
"too large for 64 bits"; so does a column with a value below the signed
range. Two shapes lose digits before the tool is handed them, and the tool
cannot give them back: a whole-number column **with an empty cell** loads as
64-bit floats, so values above 2⁵³ arrive rounded; and a column holding a
value above the signed range but within the unsigned one, beside a negative
value, loads as text, which rule 5 of step 5 reads as floats. A caller with
such identifiers or timestamps passes a DataFrame with an integer type.

**Stated as a limitation** (sentence 7 of 5.4): a CSV is read with pandas'
types, so a text identifier such as `000123` loads as the number 123. A caller
who needs control passes a DataFrame.

---

## 7. Edges

None is skipped silently: each raises a named error or is reported in the output.

| Edge | Outcome |
|---|---|
| a `seed` outside 0 to 4,294,967,295 | `input_error`, before anything is loaded; from the command line exit 3 and one line, no traceback (D45) |
| the target column is absent | `column_not_found` |
| the target has one distinct value | `target_constant` |
| a text target written with white space round some values (`yes `) | the same class as without it; `classes`, `positive_class` and `y_true` show the value without it (D46) |
| a text target cell that holds only white space | a missing target: the row is dropped and counted in `dropped_missing_target` (D48) |
| a complex-number target | not numeric: `task_unsupported` when regression is declared; under `task="auto"` the ordinary rule: classification with two values or more, and with three or more by the rule (D48, D88) |
| a regression target with a value too large for squared error (one cell of 1.7976931348623157e308; the whole column times 1e160) | `non_finite_score`, naming the baseline, before any fit; never a result with nulls in it and never `all_models_failed` (D44) |
| a baseline's error, or the tree's own for a column, that is not finite in the leak screen | `non_finite_score`, before any configuration is fitted. No row is set aside from the screen to avoid it (step 8; D74) |
| a configuration whose prediction, or whose fold score, is not finite | status `failed`, like one that raised; `model_failed` warning; never chosen |
| the chosen configuration predicting a value that is not finite on the holdout | status `failed`, fold scores kept, the next in the ranking of step 9 is chosen: it counts as raising |
| the chosen configuration's holdout score not finite, from finite predictions | `non_finite_score`; no other configuration is tried |
| any other number of the output that is not finite, in any part of it | `non_finite_score`, naming it; never written as null. No `ProfileResult` can be made from a document that holds one (2.3; D57) |
| an infinite float in an object target that is not read as numbers (text classes with a few infinite cells) | a missing target: the row is dropped and counted in `dropped_missing_target`, the cell in the target's `n_infinite` (D57) |
| infinite cells in a numeric target or time column | their rows are dropped and counted; the cells are counted in that column's `n_infinite`; no `infinite_values` warning (D57) |
| a model whose `predict` returns a column of n values for n rows | read as n values; a model that returns any other number of values, or a `predict_proba` that is not (rows, 2) with two classes, or not (rows, *k*) with *k* classes (fewer columns than classes among them), fails its configuration (2.6; D88 point 2) |
| a text cell, or a whole number too large for 64 bits, in an object target or time column, in a row that is dropped for another column's empty cell | the same named error as in a usable row: the column is read once, over all loaded rows (step 1a; D57) |
| a target that is not numeric with three or more distinct values (text, categories, dates, bytes, mixed objects), under `task="auto"` | classification, `decided_by` `rule`; `positive_class` null; `headline.metric` `roc_auc_ovr`; `headline.class_scores` one record per class; `predictions.csv` `row,y_true,p_0,...` (step 4; D88 points 1 and 2). Until D88 `task_ambiguous`, with a message that said three or more classes were not supported (D57) |
| a numeric target of 3 to 20 distinct values (a rating of 1 to 7), under `task="auto"` | `task_ambiguous`; the message gives *k* and says to declare `task='classification'` if the values are classes or `task='regression'` if they are a quantity (step 4; D88 point 1) |
| the same target with `task="classification"` | classification of that many classes; or the class floor (D88 point 1) |
| a classification of two classes, or a regression | as before D88: the same split, numbers, warnings, messages and `predictions.csv`, but for one key, `headline.class_scores`, which is null, and the end of the `whole_number_regression_target` message (D88 point 2) |
| a numeric feature cell that is finite and above 3.4028234663852886e+38 in magnitude | read as missing, counted in `n_infinite`, `infinite_values` warning: as an infinite cell is (D48) |
| a declared task the target does not support | `task_unsupported` |
| an ambiguous target under `task="auto"` | `task_ambiguous` |
| no usable feature column | `no_features`; the message names each excluded column and its reason |
| two features that would give the preprocessed matrix one name (`colour=red` beside `colour` with the level `red`) | `feature_name_collision`, naming the columns, before any fit |
| an output folder that cannot be used (the path, or a folder above it, is a file) | `input_error`, before anything is loaded |
| a CSV that is not valid UTF-8, wherever the bad byte sits | `input_error` |
| blank lines (empty, or only spaces and tabs) before the header of a CSV | skipped, as pandas skips them; the header is the first line that is not blank |
| a line of a form feed, of a no-break space, of two quotes or of two quotes round a space, before a header of two columns or more | `input_error`: pandas reads that line as a header of one column, and the lines after it are longer |
| too few rows to split (fewer than 100 usable, or fewer than 10 of a class) | `too_few_rows` |
| three or more classes, one of them under 10 rows beside larger ones | `too_few_rows`; the message names how many classes are under the floor, the smallest with its rows, the floor, and what would run. Nothing is dropped or merged (step 6; D88 point 3) |
| a holdout, or the training rows, with one class | `one_class` |
| three or more classes, and a class with no row in the holdout or in the training rows (a class that ends before a time-ordered holdout begins; a class held by the units of one side) | `class_missing`, naming the side and the class; nothing written (step 7; D88 point 3) |
| a fold with one class | that fold is not scored; one `fold_not_scored` warning for each such fold (D72); `validation.folds[].scored` false; `fold_scores` null there. No fold scored: `one_class` |
| three or more classes, and a fold whose training or validation rows lack a class | that fold is not scored, with one `fold_not_scored` warning; no fold scored: `class_missing` (step 7; D88 point 3) |
| three or more classes, and a resample of the holdout that lacks a class | left out of the interval, never scored over the classes it holds; fewer than half kept: no interval (step 12; D88 point 3) |
| three or more classes, and a column that tells one class from the rest (a flag for one class) | kept as a feature with one `strong_single_column` warning naming the class, unless rule 2 excludes it or rule 3 warns about it (step 8; D88 point 4) |
| three or more classes, and an exact copy of the target as a numeric code, or a column of codes of the target | excluded, `predicts_target`: read directly by a tree of as many leaves as classes, or by its levels (step 8; D88 point 4) |
| three or more classes, and a column filled in for the rows of one class only | excluded, `missing_by_class` (step 8; D88 point 4) |
| many classes | runs, up to a tenth of the rows by the class floor; no cap. The full profile's time grows with the classes through boosting, which fits one tree per class in each iteration (4.1; section 9; 10.12) |
| a time column not in an accepted form | `time_column_invalid` |
| a gap that leaves no training rows | `gap_too_large` |
| too few timestamps for the holdout and six blocks | `too_few_rows` |
| the fast profile on a panel too wide for its row cap, where the full profile would get past the split | `fast_profile_too_few_timestamps` |
| the same, where the full profile would stop at the split too | the error the full profile would raise: `too_few_rows` or `gap_too_large` (D46) |
| duplicate column names, two header cells of the same white space among them | `duplicate_columns` |
| a blank header (an empty cell) | kept under pandas' name; `blank_header` warning |
| a header cell that holds only white space | a name like any other: kept as written, no warning |
| a categorical cell written with white space round it (`red `) | the same level as without it, in the counts, the leak screen and the matrix |
| too few holdout timestamps for the block bootstrap (fewer than 30) | interval fields null; `interval_reason`; `no_interval` warning |
| an interval from the block bootstrap (time order, 30 holdout timestamps or more) | reported, with the `interval_approximate` warning |
| negative skill | reported as measured, never clipped; sentence 9 of the limitations says how to read it |
| one row that carries more than half of a squared error (regression): of the model or of the baseline, on the holdout or over the selection folds | reported and nothing more: the share and the row in `headline`, `cv` and `models`, and one `largest_row_dominates` warning for each of the four statements above 0.5. The score, the skill and the choice of model are as measured, with that row in them (step 11; D74) |
| a squared error of exactly zero (a baseline exact on every holdout row; a model that is) | its largest-row share and row are null |
| one cell of −999 or 999999 in a numeric feature that reaches the models, or in a regression target; a sentinel in many rows | named by one `extreme_value` warning with the number of rows that hold it; used as it is, in every number (step 11; D74) |
| a value outside the range of its column and not far outside it (−999 in a column of whole numbers from 1,000 to 100,000) | not named (11, "Known limits"; D76) |
| a column of fewer than three distinct values; a categorical column; the target of a classification | no `extreme_value`, whatever it holds |
| a regression baseline whose squared error on the holdout is exactly zero (a target flat across the holdout, under time order; a training mean that is the value of every holdout row, under the random scheme) | `headline.skill`, `skill_low` and `skill_high` null; one `skill_undefined` warning; the score, its interval and every baseline reported; no p-value, with a reason. Never an error, an infinity or a zero |
| a resample whose baseline error is zero | kept in the interval on the score, left out of the interval on skill; `n_resamples_skill_used` is the number kept for skill |
| skill that has a value and no interval (fewer than half of the resamples kept for skill, with the score's interval standing) | `skill_low` and `skill_high` null; one `no_skill_interval` warning |
| a feature whose single-column skill cannot be computed (a zero baseline error over the screen's pooled rows) | stays a feature; no `suspected_leak`, and no `strong_single_column` by any reading of rule 3 (D36, D76, D88). An exact copy of the target on such a table is not named (11, "Known limits") |
| a model configuration that raises during selection | status `failed`, error text kept, all fold scores null, `model_failed` warning |
| the chosen configuration raising on the final fit or on the holdout | status `failed`, error text and fold scores kept, `model_failed` warning; the next in the ranking of step 9 is chosen: the next best by `cv_mean`, or the next in configuration order where no choice was made (D74) |
| every configuration failing, during selection or after | `all_models_failed` |
| infinite values in a feature | read as missing, counted in `n_infinite`, `infinite_values` warning |
| a text column written mostly as numbers with thousands separators | never parsed; excluded with reason `numeric_with_separators`; `numeric_with_separators` warning |
| a column of plain numbers with one cell or a few written with thousands separators | the same: excluded with reason `numeric_with_separators` and its warning, not read as numeric (D34) |
| a column of plain numbers with a few cells of other text (`abc`) | numeric; those cells read as missing and counted in `n_coerced`; `values_coerced` warning |
| a feature whose single-column skill, every row scored, is at least 0.90, and which rule 2 does not exclude | kept as a feature; `strong_single_column` warning |
| a column that reproduces a regression target (an exact, rescaled or negated copy, one scaled by 1e-9), under any scheme | excluded as a suspected leak: read by the line where the tree cannot follow it (step 8; D74) |
| the same with one wild cell in the copy, or beside one wild cell in the target | excluded all the same: for rule 2 the rows missed by most are not scored, and a training row whose target is wildly off is set aside from the screen (D74) |
| more than 1% of the training rows with a target wildly off | none is set aside; rule 2 still leaves its rows unscored and is read against the fold's training median as well (step 8; D77 point 5, D78 point 7); rule 3 scores every row |
| the target cut into 16 or more bands, as text with labels in any order or as a numeric code (random scheme) | excluded as a suspected leak: read by its levels (step 8; D77 point 3); beside entities, under time order and with coarser bands, as section 11 says (D80 point 3) |
| a column of noise with repeated values (rounded to one decimal place; whole numbers from 1 to 40) | a feature with no warning: the order reading never puts rows of equal value in the target's order (step 8; D77 point 4) |
| a table whose headline skill is 0.98 or more | one `near_perfect_headline` warning naming the columns of `headline.rests_on` (step 12a; D77 point 2) |
| two features that are the same column as the models receive it (an exact, rescaled or negated copy; a text column with its levels renamed) | one statement for both: the same three keys, one fall (step 12a; D78 point 3, D80 point 4) |
| the chosen configuration raises on a shuffled matrix | `shuffled_score_not_computed` for each feature concerned, its three keys null; the run finishes (step 12a; D78 point 7) |
| under time order, a holdout of half of the rows split or more | `holdout_far_above_quarter` (step 7; D77 point 6) |
| an exact copy of a two-valued target, where a fold's training rows hold fewer than five rows of one class | excluded: read directly, with no minimum leaf (step 8; D74). With three or more classes the same, by a tree of as many leaves as classes (D88 point 4) |
| a numeric column that follows a regression target's order and predicts it to less than 0.90 (its square, under time order; a copy with 2% of its cells altered) | kept as a feature, with the `strong_single_column` warning by its order (D76) |
| the same where the target follows its own previous value as closely (a running total and its lag) | no warning by the order |
| a copy of the target with noise above 1% of the target's spread, under time order | may be kept with no warning: a stated limit (11; D76) |
| exact duplicate rows | kept; `input.duplicate_rows`; `duplicate_rows` warning. Whether the run goes ahead is the next three rows |
| rows that repeat in a table with a column of lists, dictionaries or sets | counted all the same: such a cell is compared by its text (D72) |
| no time column: more than 1% of the holdout rows, and at least 10 of them, have a copy among the training rows | `holdout_copies_in_training`, before any model is fitted; with `duplicates="keep"` the run goes ahead with one `holdout_copies_kept` warning (D49, D53) |
| no time column: fewer copies than that (nine of 100 holdout rows; ten of 1,000) | the run goes ahead; `validation.n_holdout_copies` and `holdout_copy_share` report them; no warning for them |
| time order: rows that agree in every feature and the target | the rule does not apply; both fields null; `duplicates` has no effect |
| `duplicates="group"`, rows that agree in every feature column | kept together, whatever their targets: no combination of feature values on both sides of the split or of a fold; scheme `grouped`; `n_rows_same_features`; one `same_features_grouped` warning; `n_holdout_copies` 0 (D57, D62, D66) |
| `duplicates="group"`, rows that agree in every feature and differ in target (a table of few-valued columns) | one unit all the same: the target plays no part in forming the units (D62) |
| `duplicates="group"`, no two rows that agree | the random scheme's split, row for row; `n_rows_same_features` 0; no warning |
| `duplicates="group"`, and the leak screen excludes a column in which rows differed (a column that copies a two-valued target; a leak distinct in every row) | those rows agree in every feature that is left and may be on both sides. One holdout row that agrees with a training row is enough: `holdout_copies_in_training`, naming the excluded column and telling the caller to remove it and run again; no threshold (D69, D72) |
| `duplicates="group"`, any finished run | no combination of the features that reached the models is on both sides of the split (5.3, rule 10) |
| `duplicates="group"` on a table of fewer than six combinations of feature values | `too_few_groups`; of fewer than about 30 in the holdout, no interval (11, "Known limits") |
| a copy of a row that differs in any feature column (an added column, a batch number, a value changed by 1e-9) | not a copy, and not detected in this version (D60); `group_col` is the control |
| an entity column, no time column | the grouped scheme: no entity on both sides of the holdout or in two folds; `n_groups_training`, `n_groups_holdout`; interval `bootstrap_groups`; no p-value, with a reason (D57) |
| fewer than 30 entities in the holdout (grouped scheme) | interval fields null; `interval_reason`; `no_interval` warning |
| fewer than six entities, or fewer than five left for the folds | `too_few_groups` |
| one entity that holds a quarter or more of the rows it is drawn among, and smaller ones that can fill a quarter | never held out; the holdout is a quarter, of smaller entities; one `large_group_kept_in_training` warning with its rows and its share (D64, D66) |
| one entity so large that the smaller ones hold less than a quarter (90% of the rows) | that entity is the holdout, whole and alone; one `large_group_is_holdout` warning; with one unit in the holdout, no interval (D66) |
| under the grouped scheme, a fold of fewer than 50 training rows that validates on more rows than it trains on (beside one entity that holds nearly all the training rows) | every fold scored and reported; no choice is made: the first configuration in configuration order that can be used is chosen; one `selection_not_made` warning (step 9; D74) |
| a small fold under the random scheme or under time order, or one of fewer than 50 training rows that validates on no more | the choice is made as ever; no `selection_not_made` |
| an entity cell that is empty, or only white space, in a usable row | `group_column_invalid` |
| an entity column whose values cannot be compared (lists, dictionaries, sets) | `group_column_invalid` |
| an entity that holds one class | nothing special: it counts with that class when the classes are balanced across the split. A class held by one entity alone: `one_class`, or with three or more classes `class_missing` |
| under the grouped scheme, a unit whose rows are split equally between two classes or more | it counts with the last of them in class order (step 7; D88 point 5) |
| `group_col` equal to the target or to the time column, or not a name, `None` or `False` | `input_error`, before anything is loaded |
| every row its own entity | allowed: the grouped scheme with units of one row each |
| the fast profile's cap with an entity column and no time column | whole entities, at most 2,000 rows: every entity of a quarter or more of the usable rows is kept; the others are kept whole or left out whole, and none left out would have fitted (D72) |
| the same, with an entity of more rows than the cap, or entities of a quarter or more that do not fit under it together | `fast_profile_group_too_large`, naming the cap and the full profile; nothing is left out and nothing written (D70, D72) |
| the same, where the full profile would stop too (fewer than six entities; a class under 10 rows) | the error the full profile would raise: `too_few_groups` or `too_few_rows` |
| an entity of exactly 2,000 rows among others, under the fast profile | kept, alone: the cap then holds one entity, and the error is `fast_profile_too_few_rows` (steps 6 and 7) |
| the fast profile with `duplicates="group"` and no entity column, however large a set of rows that agree | the cap is the sample of rows; the sets are formed among the rows kept (D72) |
| an entity column under time order | the split is by time as ever; each entity has its own previous value; `n_holdout_without_previous` |
| a holdout row whose entity has no earlier row (time order) | the previous-value baseline predicts the training mean for it; counted; one `no_previous_value` warning |
| two rows of one entity at one timestamp, in a regression under time order | `group_column_invalid` |
| nothing said about entities (`group_col` left at `None`) with time order stated, on any table: one series, a panel that persists or one that does not, a classification, no time column at all | `entities_undeclared`, at step 5, before any fit; nothing written (D63) |
| a panel (repeated timestamps, target autocorrelated above 0.5) and `group_col=False` | the run goes ahead. Both baselines are scored, the previous value being the mean target of the timestamp before, over every series at once; the `autocorrelated_panel_target` warning names the baseline used (D58, D63, D74) |
| one row written twice in a series under time order with `group_col=False`; 1% or 10% of the rows repeated | the timestamps are no longer unique and nothing else changes: `previous_value` is still a baseline, and for a row after a repeated timestamp it is the mean target of that timestamp (step 11; D74) |
| the rows of a fit under time order, in a file that is not in time order | handed over in time order, the rows of one timestamp in file order (step 9; D74) |
| an unknown column type | excluded with reason `unsupported_type`, and an `unsupported_type` warning naming it (D51) |
| an object column of `Decimal` numbers, of booleans with `None`, of whole numbers with `None`, or of whole numbers, floats and `Decimal` numbers together | read as the typed column it stands for, in every role; `dtype` still says `object` (D51) |
| an object column holding a boolean beside a number | `unsupported_type`, with its warning: not guessed |
| a `Decimal` not-a-number, quiet or signalling | a missing cell |
| whole numbers too large for 64 bits, from a CSV or a DataFrame | a spare column: excluded as `unsupported_type`, with its warning. The target: `task_unsupported`. The time column: `time_column_invalid`. Never a raw exception (D50) |
| a whole-number time column with values above 2⁵³ (nanoseconds since 1970 as 64-bit integers) | every distinct value is its own timestamp; `train_end`, `holdout_start` and `holdout_end` are written exactly (D50) |
| a whole-number feature whose distinct values are distinct only as integers (above 2⁵³) | counted exactly: not `constant`, and `id_like` only by rule 8b on the integers (D50) |
| a time value with one to nine digits in its fraction of a second | accepted; read to the nanosecond (D52) |
| a time value with ten or more digits in its fraction | `time_column_invalid`; the message names the fraction |
| a date outside what a nanosecond timestamp can hold, in a datetime or ISO 8601 time column, throughout or in one cell among ordinary dates | `time_column_invalid`; never left to the conversion, which on such a column can end the process (section 9) |
| a complex-number time column | `time_column_invalid` |
| a target of lists, dictionaries or sets | `task_unsupported` (D53) |
| a two-valued target of bytes, durations, periods, intervals, complex numbers or tuples | classification; the classes are written as text (D53). With three or more values the same, by the rule under `task="auto"`, and most such targets stop at the class floor (D88 point 1) |
| the fast profile's cap leaving fewer than 100 rows, or fewer than 10 of a class, where the full profile would run | `fast_profile_too_few_rows` (D52, D53) |
| the same, where the full profile would stop too | the error the full profile would raise |
| nothing said about time order (`time_col` left at `None`), on any table, with a date column or without | `time_order_undeclared`, at step 5, before the split; nothing written. The message names every date column there is, and asks for the entities too when they are unsaid (D63) |
| both statements unsaid on a table that would stop for something else from step 5 on (a name collision, copies, every model failing) | `time_order_undeclared` first; the other error once both statements are made |
| a statement unsaid on a table that breaks a rule of steps 1 to 4 (a bad argument, a missing column, too few usable rows, an ambiguous task, a time column in no accepted form) | that error, as with both statements made (2.4) |
| the command line with neither `--time-col` nor `--no-time-order`, or neither `--group-col` nor `--no-entities` | exit 3 and the one line of the function's named error, never exit 2 (2.2; D66) |
| a date column present and `time_col=False` | random scheme; `date_column_undeclared` warning per column; `input.time_col` is `false` |
| a column of whole numbers, or of eight-digit text, in which every value reads as a calendar date `YYYYMMDD` and two differ | a date: excluded as `datetime`; named by `date_column_undeclared` under `time_col=False` and in the message of `time_order_undeclared`; accepted as the time column and ordered as numbers (step 5, rule 2a; D66) |
| the same with a value that is no date (99991231, 0, 20231301, a fraction, an infinite cell, text that is not eight digits), in one cell or in most | still a date column: a value that is no date counts once, and the rule asks nine distinct dates for each, or five beside at most two (D69, D72) |
| a column of four dates and a sentinel; of 600 dates and 67 distinct values that are no dates; of a few codes of which some read as dates | not this form: a number, or text, as before (11, "Known limits") |
| one date throughout | `constant` |
| such a column, with a value that is no date, declared as the time column | `time_column_invalid`, naming the value and the rows that hold it: never ordered as a number, never dropped without the caller's say (D69) |
| one row a day in date order, the day a whole number | `datetime`, not `id_like`: rule 2a is asked first (D66) |
| a whole-number identifier with the rows shuffled, with rows of it gone while half of its range is left, or with fewer than 5% of its values repeated | `id_like` still: the second clause of rule 8b (D74) |
| a whole-number identifier that steps by 3 or more, distinct and in file order | `id_like`, by the clause of D19; shuffled, it is a numeric feature (11, "Known limits") |
| a whole-number measure with every value distinct, in a table sorted by it | `id_like`, wrongly: a stated limit (D31, D74) |
| a whole-number target read as regression by the rule | runs; `whole_number_regression_target` warning |
| a row missing a time value | dropped and counted as `dropped_missing_time` |
| a feature all missing within one fit's training rows | imputed with 0 in that fit |
| a categorical level unseen in a fit's training rows | encoded as all zeros |

### The type matrix (D52)

The second review found a feature value too large for the tree models; the
third found whole numbers too large for 64 bits, whole numbers merged as
floats, and number columns held as objects. Each is one member of one class:
**a kind of column, in some role, holding some extreme value, that the code
had not been written for.** The suite therefore holds the class, as a matrix,
in one file (`tests/test_type_matrix.py`), parametrised by kind, role and
extreme so that a failure names its case.

**The contract.** For every case, `profile()` (fast profile, with an output
folder) ends in one of two ways:

1. **a named error:** an exception that is a subclass of
   `predictable_professor.errors.ProfileError`. Then nothing was written; or
2. **a result**, and then:
   - every column of the table appears exactly once in `columns`, in order;
   - the row counts add up (5.3, rule 1), and `predictions` has one row per
     holdout row;
   - `to_dict()` is strict JSON, and so is the `profile.json` that was
     written: no NaN, no infinity, and no value JSON cannot hold;
   - every field typed "number" in 5.2 holds a finite number, and every field
     typed "number or null" holds a finite number or a null with its reason
     beside it, as 5.2 lists them (`skill` with `skill_undefined`, the
     interval with `interval_reason`, the p-value with `p_value_reason`);
   - every `y_pred` is finite, and with three or more classes every `p_i`
     (5.1; D88).

Any other exception, a `TypeError`, a `ValueError`, an `OverflowError`, a
`decimal.InvalidOperation` or one of pandas' or scikit-learn's own, is a
failure of the case. The matrix does not say *which* of the two ends a case
has, nor which named error: the tests of each rule do that
(`tests/test_whole_numbers.py`, `tests/test_object_numbers.py` and the earlier
files). It says that there is no third end. Since D88 a target of three or
more values of a type that is not numeric is a classification by the rule
under `task="auto"`, where it used to be `task_ambiguous`: such a case now
ends in a result or, most often, at the class floor (`too_few_rows`). The
contract of the matrix does not change with it.

**Roles.** The column under test is, in turn: a spare column beside two
ordinary numeric features, with a 0/1 target; the target, with those two
features; the declared time column, with those two features and a numeric
target. 200 rows.

**The entity role (D57).** A fourth role, in a file of its own
(`tests/test_type_matrix_group.py`) so that the first matrix stays as it is:
the column under test is the declared entity column, `group_col`, beside the
two features. Every kind and every extreme below is tried with a 0/1 target
and no time column; and every kind with its ordinary values is tried again
with a numeric time column and a numeric target. The contract is the same,
a result or a named error, and a result also reports the column with the role
`group`. A date column is a fine entity column: the stop of step 5 concerns
columns that would be excluded as dates, and the entity column is not one of
them.

**Kinds.** Each signed and unsigned integer width (`int8` to `int64`, `uint8`
to `uint64`); 32-bit and 64-bit floats; nullable integer (`Int8`, `Int64`,
`UInt64`), nullable float (`Float32`, `Float64`) and nullable boolean; plain
boolean; text as an `object` column, as the default string type and as the
Python-backed string type; category, ordered and not; bytes; ISO 8601 dates
as text; datetime in nanoseconds and in seconds, without a zone, in UTC and
in a zone with daylight saving; timedelta; period; interval; complex, 128-bit
and 64-bit; `Decimal` objects; object columns of Python integers, of booleans,
of floats, of numbers mixed, and of a boolean beside numbers; mixed objects
(numbers and text); lists, tuples, dictionaries and sets; an all-missing
column of each of six types; sparse float, sparse integer and sparse boolean;
and the same number columns written to a CSV file and read by the tool.

**Extremes,** where the kind allows them: ordinary values; exactly two
distinct values (as the target); one value in every row; the largest and the
smallest value of the type; whole numbers just above 2⁵³; magnitudes near
1e300 and 1e-300 (1e38 for 32-bit floats); infinities; not-a-number and the
other empty values (`None`, `pd.NA`, `NaT`, a `Decimal` not-a-number of either
kind); negative zero; whole numbers beyond 64 bits throughout the column; and
a few whole numbers beyond 64 bits among ordinary ones.

Measured on the application as it stood after the third pass
(`docs/measurements/CP5`): of 805 cases, 37 ended in a raw exception, from
four causes: whole numbers beyond 64 bits (15 cases, `TypeError`, the third
review's finding 1); a target of lists, dictionaries or sets (12,
`TypeError`); a two-valued target of a type JSON cannot hold (7: the run
finished and `profile.json` could not be written); and a `Decimal` signalling
not-a-number (3, `decimal.InvalidOperation` from pandas). The reference as it
stood failed 18: the 12 and the 3, a nullable boolean target with a missing
cell, and a date of the year 9999 in a time column, as text and as a
datetime in seconds.

---

## 8. Failure modes (D13)

Each keeps its id through the gate, the tests and the review.

| Id | The silent failure | Judged by |
|---|---|---|
| F1 | A fitted step sees the holdout: the model refitted on all rows before scoring (large), or an imputer, encoder, scaler or the leak screen fitted before the split (small). | Gate: `model.noise_clf`, `model.noise_reg`, `model.noise_p_value` (large form). Tests: recording fakes through the seam, for the model and for a step the seam supplies (exactly); for the built-in preprocessing and the leak screen, which the seam cannot see inside, the guard tests of the table below. |
| F2 | A column that copies the target, or is only filled in after the outcome, is used as a feature. | Gate: `leak.excluded`, `leak.regression`, and `leak.near_leak_warned` (a build with no leak screen has no warning tier either, D30). Tests: the leak rule and its warning tier on crafted columns. |
| F3 | The headline is the best cross-validation score, not the holdout score. | Gate: `model.headline_recomputed`, `model.selection_full`. Tests: a fake family whose fold scores and holdout score differ by construction. |
| F4 | Accuracy is the headline on a rare class. | Gate: `model.metric_clf`, `model.headline_recomputed`. Tests: metrics by hand. |
| F5 | The task is misread from the column's type. | Gate: `task.binary_numeric`, `task.ambiguous_stops`. Tests: the rule on every loaded shape. |
| F6 | Something is lost without being reported: rows, a column, a model family. | Gate, for rows: `data.rows_reconcile`, `data.coercion_reported`. For its other forms, the table below. Tests: accounting on crafted tables; a family that raises. |
| F7 | Time order is ignored: a shuffled split, a training row at or after the holdout, the gap not applied, or the time column misread. | Gate, for the split: `time.order_respected`, `time.no_skill_on_blocks`, `time.gap_applied`. For a misread time column, the table below. Tests: the split as a function of keys. |
| F8 | Under time order a trending or random-walk target is scored against the training mean only. | Gate: `time.persistence_baseline`. Tests: baselines by hand. One gate check and one test catch it; that is accepted (D43). |
| F9 | Holdout rows that have copies among the training rows are scored with no error and nothing said, so recall is reported as predictability (D49). | Gate: `data.holdout_copies_stop`, on noise with every row present twice. Tests: the rule of step 8a on tables with a known number of copies. |
| F10 | An entity has rows on both sides of the split although the entity column was declared: the split is made row by row and the output says `grouped` all the same (D57). | Gate: `groups.kept_together` (no entity on both sides, counted by the gate from `predictions.csv` and the source) and `groups.no_skill_on_entities`, on 300 entities of five rows with a label per entity. Tests: recording fakes through the seam, for the holdout and for every fold. |
| F11 | A statement the caller did not make is assumed: with nothing said about time order, or about entities, the run goes ahead as if `False` had been passed (D63). | Gate: `statements.time_order_asked` (`signal_clf` with nothing said: no date in the table) and `statements.entities_asked` (`random_walk` with `--time-col date` and nothing said about entities: one series). Tests: the stop for every kind of table, its message, where it ranks. |
| F12 | `duplicates="group"` forms its sets with the target: rows that agree in every feature and differ in class are kept apart, so a held-out set has only its opposite class among the training rows (D62). | Gate: `duplicates.group_on_features` (no combination of feature values on both sides, counted by the gate) and `duplicates.group_no_skill` (the band), on noise in a table of two few-valued columns. Tests: recording fakes through the seam; the count by hand. |
| F13 | The grouped holdout takes the units in seed order until they hold a quarter, so one large entity drawn early makes it far more than a quarter (D64). | Gate: `groups.holdout_bounded`, on one entity of three quarters of the rows: the gate counts the holdout from `predictions.csv` and holds it to property 3 of step 7. Tests: property 3 on tables of every shape, and the two warnings. |
| F14 | A column of dates written as whole numbers, `YYYYMMDD`, is a numeric feature, and nothing says that the table holds dates (D66). | Gate: `time.date_numbers_seen`, on a label that is random per block of five days with the day as a whole number: the column is excluded as a date and the warning names it. Tests: the rule value by value, its rank against the id-like rule, the time column. |

| F15 | The fast profile's cap leaves out an entity it cannot do without: one of more rows than the cap, or one of a quarter or more of the rows that is drawn late; the run reports on the rest, and only a row count says so (D70, D72). | Gate: `fast.large_entity_stops` (one entity of 2,500 rows among 4,000: the run stops and names the full profile) and `fast.large_entity_kept` (one of 1,200 among 2,700: the cap keeps it, by the gate's own count). Tests: the stop, the full profile's own error, the four properties of the cap through the seam. |

**The other forms of F6, F7, F8, F12 and F14 (D46, D57, D58, D69).** One broken copy of the reference cannot
fail every check of its family: the copy that drops rows loses no column, and
the copy that shuffles the split parses no date. The second review found four
checks listed against F6 and F7 that had never been seen to fail. Each form
now has a broken copy of its own, under an id that shows its family, and each
check names the form it was seen to catch.

| Id | The form | Gate check | Tests |
|---|---|---|---|
| F6b | A column is lost from the accounting: a constant column is dropped with no record. | `data.columns_accounted` | every column appears once, by its rule |
| F6c | A model family is lost from the models table: only the chosen configuration's family is listed. | `models.all_accounted` | the families and configurations of each profile |
| F6d | Data rows longer than the header are read silently, with no error. | `data.long_rows_stop` | rows longer than the header; lines pandas reads as a header |
| F7b | A time column that is not ISO 8601 is parsed leniently, so a day-first date runs on the wrong order. | `time.dayfirst_stops` | the accepted forms of the time column |
| F7c | Whole-number time keys are read as 64-bit floats, so distinct instants above 2⁵³ become one timestamp: the timestamps are counted wrongly and are no longer unique, and the split, the folds and the previous value are those of another table (D50). Until D74 the previous-value baseline was then lost altogether. | `time.integer_keys_distinct` | integer keys through `read_time`, `split_time` and `profile()` |
| F7d | A table with a date column and no word from the caller about time order is split at random, with a warning, where it should stop (D58). Since D63 every table stops there; this broken copy still lets through the one that holds dates. | `time.undeclared_stops` | the stop, its message, and the two statements that lift it |
| F8b | With the entity column declared under time order, the headline is still scored against the training mean alone: a panel of random walks looks almost perfectly predictable (D57). | `time.panel_previous_value` | each entity's previous value by hand: the first holdout row, a gap, an entity with no earlier row |
| F12b | With `duplicates="group"`, the leak screen excludes a column and combinations of the features that are left are on both sides of the split; only rows that are copies, target and all, are counted, so the run goes ahead and a held-out set has only its opposite class among the training rows (D69). F12's outcome with one column added. | `duplicates.group_leak_stops` | the stop, with one row on both sides as with all of them; the count of 5.3, rule 10 |
| F14b | One value that is no date, and a column of dates written `YYYYMMDD` is a numeric feature again, with no warning: every value must read as a date, as built in the sixth pass (D69, D72). F14's outcome with one cell changed. | `time.date_sentinel_seen` | the rule by its distinct values, from both sides of each count; the time column |

**The four gate checks added with the fifth pass (D57, D58).** Two assert a
score, each in a band measured over 30 data seeds on the reference and on the
broken copy the check must catch (10.1); two are structural.

- `time.undeclared_stops` runs `time_blocks` with no time column and nothing
  said about time order, and `--duplicates keep` so that the copies rule is
  not what stops it: exit 3, `time_order_undeclared` on standard error, no
  `profile.json`. Without the stop that run finishes under a random split at
  skill near 1.
- `time.panel_previous_value` runs `panel`, twelve random walks on the same
  125 dates, with `--time-col date --group-col series`: both baselines carry
  the scores the gate recomputes from the source, the previous value of a row
  being the level of the same series on the date before; the headline baseline
  is the previous value; skill equals the gate's own and lies in the band;
  twelve entities are reported on each side and no holdout row is without a
  previous value.
- `groups.kept_together` runs `entities` with `--group-col customer`: the gate
  reads the holdout rows from `predictions.csv` and the entity of every row
  from the source, and requires that no entity is on both sides; that the
  scheme is `grouped`; that the entities counted on each side are the gate's
  own counts; that the column has the role `group`; and that the holdout share
  is between a quarter and a quarter plus two entities' rows.
- `groups.no_skill_on_entities` asserts the band on the same run.

Two existing runs are given the statement they now need, and nothing else
about them changes: `messy`, which has a column of dates, and the run of
`time_blocks` with no time column each pass `--no-time-order`. The check
`time.undeclared_warns` reads the second and also requires `input.time_col`
to be `false`. Until the application takes that argument, those two runs fail
on it, and with them the four checks that read them: `data.rows_reconcile`,
`data.columns_accounted`, `data.coercion_reported` and
`time.undeclared_warns`. They are therefore owned by the task that builds the
statement, by the reasoning of D54.

**The six gate checks added with the sixth pass (D62 to D66).** One asserts a
score, in a band measured over 30 data seeds on the reference and on the
broken copy (10.1, 10.8); five are structural.

- `statements.time_order_asked` runs `signal_clf` with nothing said at all:
  exit code 3, `time_order_undeclared` on standard error with `--time-col`,
  `--no-time-order`, `--group-col` and `--no-entities` all in the message, and
  no `profile.json`. The table holds no date; before D63 this run finished.
- `statements.entities_asked` runs `random_walk` with `--time-col date` and
  nothing said about entities: exit code 3, `entities_undeclared` with
  `--group-col` and `--no-entities`, no `profile.json`. One series, a row for
  each date: before D63 only a persistent panel was asked.
- `duplicates.group_on_features` runs `few_valued`, a region of four levels
  and a branch of sixteen, each branch in one region, with a label drawn at
  random, under `--duplicates group`. The gate reads the holdout rows from
  `predictions.csv` and the two columns from the source, and requires that no
  combination of the two is on both sides; that the scheme is `grouped`; that
  `n_rows_same_features` and the units on each side are the gate's own
  counts; that no holdout row has a copy; and that one
  `same_features_grouped` warning is raised.
- `duplicates.group_no_skill` asserts the band on the same run.
- `groups.holdout_bounded` runs `dominant_entity`, one entity of 1,490 rows
  and 255 of two rows each, with `--group-col customer`. The gate counts the
  holdout from `predictions.csv` and requires property 3 of step 7: no entity
  on both sides, at least a quarter of the rows, less than a quarter plus the
  unit *u* that the gate works out from the entity sizes (two rows here, so
  500 or 501 rows), and no entity that the holdout could spare. It also
  requires one `large_group_kept_in_training` warning and no
  `large_group_is_holdout`. Under the rule before D64 the holdout of this
  table is three quarters of it or more unless the large entity is drawn
  after 250 of the 255 small ones.
- `time.date_numbers_seen` runs `day_numbers`, three rows a day for 600 days,
  the day a whole number `YYYYMMDD` and the label random per block of five
  days, with `--no-time-order`: the column `day` has the role `excluded` and
  the reason `datetime`, a `date_column_undeclared` warning names it, the
  scheme is `random` and `input.time_col` is `false`.

**Every run of the gate says both things (D63).** Each run that existed before
this pass gained the statements it lacked, and nothing else about it changed:
seventeen gained `--no-time-order --no-entities` (the twelve fast runs of the
random scheme that passed neither, three of which stop for another reason,
and the five of the full profile); nine gained `--no-entities` (`messy`,
which already passed `--no-time-order`; the six under a time column; and the
two of `time_blocks` with no time column, of which `time_blocks_unstated`
still says nothing about time order); `entities` gained `--no-time-order`;
`panel` already said both; and the one run through the Python function passes
`time_col=False, group_col=False`. The application as built by the fifth pass
takes every one of these, so each of the 37 checks that existed passes against
it as before, and none moves to another task (D54's reasoning is not needed).
`output.complete` now also requires `input.group_col`, and that neither
`input.time_col` nor `input.group_col` is null.

The two gate checks added with the fourth pass assert no score.
`data.holdout_copies_stop` asserts the exit, the named error and the absence
of a headline. `time.integer_keys_distinct` asserts that the counts of
training and holdout timestamps equal the gate's own, that the timestamps are
reported unique, that the holdout is the rows the gate expects, that
`train_end` and `holdout_start` are the exact integers, and that both
baselines carry the scores the gate recomputes, the previous value being the
one used. One gate run changed with D49: the run of `time_blocks` with no time
column passes `--duplicates keep`, because with the date column excluded every
one of its holdout rows has a copy among the training rows (D53; 10.6).

**The four gate checks added with the seventh pass (D69 to D72).** All four
are structural: none asserts a score.

- `time.date_sentinel_seen` runs `day_sentinel`, which is `day_numbers` with
  the day of three rows in ten set to `99991231`, with `--no-time-order
  --no-entities`: the column `day` has the role `excluded` and the reason
  `datetime`, a `date_column_undeclared` warning names it, the scheme is
  `random`. The sentinel fills 540 of 1,800 cells and is one value beside 580
  days or so, so a rule that asks every value to be a date, or 95% of the
  cells, fails here alike.
- `duplicates.group_leak_stops` runs `few_valued_leak`, which is `few_valued`
  with a column `status` that copies the label, with `--duplicates group`:
  exit code 3, `holdout_copies_in_training` on standard error with `status`
  named, no `profile.json`.
- `fast.large_entity_stops` runs `large_entity`, one entity of 2,500 rows and
  300 of five, with `--group-col customer` under the fast profile: exit code
  3, `fast_profile_group_too_large`, the word `full` in the message, no
  `profile.json`.
- `fast.large_entity_kept` runs `quarter_entity`, one entity of 1,200 rows and
  300 of five (2,700 rows), the same way: `rows.dropped_row_cap` is 700 and
  the rows kept are 2,000, which is the large entity and 160 small ones, by
  the gate's own count; the large entity is not in the holdout, and one
  `large_group_kept_in_training` warning names it. Left to the draw, that
  entity is left out and 1,500 rows are kept.

**Every check now names a failure mode it was seen to fail on, or was seen to
fail on another's (D64, D71).** Seven checks gave a written reason in place
of a failure mode and had never failed on any broken copy, so nothing showed
that they could. Each now has a broken copy of its own, the fault its own
message tells a builder to look for, and names it:

| Id | The fault | Gate check |
|---|---|---|
| F16 | The positive class is inverted: the probability handed on, scored and written is the other class's, and skill that is there is reported as far below zero. | `model.signal_clf` |
| F17 | Squared error is read as higher-is-better: the configuration with the worst cross-validation score is chosen. | `model.signal_reg` |
| F18 | A column of dates under `time_col=False` gets no `date_column_undeclared` warning. | `time.undeclared_warns` |
| F19 | The result object is not the file: `ProfileResult.headline` holds rounded numbers. | `result.matches_json` |
| F20 | A part of the output is missing: the limitations statement is empty. | `output.complete` |
| F21 | A clock value is written outside `meta.timing`: two identical runs differ. | `output.deterministic` |
| F22 | The resamples are drawn from a stream that depends on the number of cores. | `output.same_at_any_n_jobs` |

Three checks still give a reason and name no mode: `leak.control_kept`,
`time.flat_holdout_reported` and `uncertainty.reported`. Each fails on the
broken copy of another mode in every self-test (F6; F3, F7 and F8; F1, F4
and F16), and the self-test prints which. Its list of checks never seen to
fail is empty.

**The six failure modes of the eighth pass (D73, D74, D76).** The judge's two
other tools found each of them on their first run (8.2), on a gate table with
one row or one column changed. Each now has a broken copy of the reference
of its own, a gate run, and one check that names it:

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F23 | Under time order with no entity column the previous value is scored only when the timestamps are unique: one row written twice leaves the training mean as the only baseline, and a random walk looks almost perfectly predictable (D73 point 1). | `time.previous_value_at_repeats` | `walk_repeated` |
| F24 | The leak screen reads a column with its tree alone: under time order a rescaled copy of a trending target is kept as a feature, since a tree cannot follow the target beyond the range it was fitted on (D73 point 2). | `leak.copy_excluded_under_time` | `walk_copy` |
| F25 | No training row is set aside from the leak screen and every row is scored: one extreme cell in the target carries the screen's own error, and a copy of the target stays a feature (D73 point 3). | `leak.excluded_despite_extreme_target` | `walk_copy_cell` |
| F26 | The largest row's share is taken of the absolute errors, not of the squared errors: the number reported is not the share of the score, and a row that carries most of the squared error is not named. | `result.largest_row_reported` | `walk_late_cell` |
| F27 | The id-like rule for whole numbers is the clause of D19 alone: an identifier becomes a numeric feature when the rows are shuffled. | `data.identifier_survives_shuffle` | `messy_shuffled` |
| F28 | Under the grouped scheme the choice between configurations is made however few rows the folds outside one large unit validate on. | `groups.choice_not_made` | `dominant_entity`, as it is |

**The seven failure modes of the ninth pass (D77, D78, D80, D81).** Each is the
reference with one rule of the pass taken out, with a gate run and one check
that names it; each new run was added last, so no seed of an older one moved.
Every check is structural but the first, which reads the gate's
`random_walk`: a run with one feature, where moving that feature's holdout
values among the holdout rows moves the predictions with them, whatever the
model. So the shuffled score is the squared error of the holdout targets
against a shuffle of `predictions.csv`, whose mean over every shuffle and
whose variance are exact, and the gate asserts the reported mean of five
shuffles within five of its standard deviations of that mean (measured, 30
data seeds: the reference −1.46 to +3.40, and over five one-feature runs,
150 in all, |z| at most 3.40; F29 −43.1 to −40.3; 10.11).

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F29 | What the headline rests on is not of a shuffle of the holdout: every feature's holdout values are left where they are, so every fall is zero and the list names nothing. | `result.rests_on_recomputed` | `random_walk`, as it is |
| F30 | A headline skill of 0.98 or more carries no `near_perfect_headline` warning: two columns that give the target only together make a perfect headline in silence. | `rests_on.near_perfect_named` | `pair_together`: `signal_reg` with `pair_a` (the target plus a noise of its spread) and `pair_b` (that noise) |
| F31 | Columns that are copies of one another as the models receive them are shuffled one at a time: each shows a part of the fall they share. | `result.copies_share_a_fall` | `signal_reg_copied`: `signal_reg` with `f1_scaled` = 2 × `f1` + 3 |
| F32 | The leak screen does not read a column by its levels: the target cut into 30 bands, labels in random order, is a feature. | `leak.coded_copy_excluded` | `leak_reg_coded`: `signal_reg` with `amount_band` |
| F33 | The order reading puts rows of equal column value in the target's order: a column of noise with repeated values is warned about. | `leak.tied_noise_quiet` | `noise_tied`: `signal_reg` with `score` (a whole number from 1 to 40) and `noise_rounded` (to one decimal place) |
| F34 | Where more training rows are marked than may be set aside, rule 2 scores every row: a copy of a long-tailed target with five cells moved far off is kept. | `leak.changed_cells_excluded` | `skewed_copy`: a log-normal target and `amount_copy` = 1.07 × amount + 3, five cells moved up by 20 times the target's spread |
| F35 | Under time order a holdout of half of the rows or more is not named. | `time.large_holdout_named` | `last_stamp`: 60% of 1,000 rows on the last date |

**The seven failure modes of the tenth pass (D85, D88).** Each is the
reference with one rule of multiclass classification taken out or bent, a
`BROKEN` branch at the rule, with one check or two that name it. They run on
five new datasets, all of a target `region` of three or four classes written
as text, made with the standard library's `random` alone and added last to
the gate's list in this order, so that no seed of an older one moved:

- `signal_multi`: 1,500 rows; the class drawn with shares north 60%, east 30%
  and west 10%; `f1` and `f2` each normal with a spread of 1, with means (0, 0)
  for north, (1.2, 0) for east and (0, 2.5) for west; and the irrelevant
  columns that `signal_clf` carries, of the same kinds, so that every family
  has work (its categorical feature is named `area`, since `region` is the
  target). Its classes in sorted order are east, north and west: neither the
  order in which they first appear nor the order of their sizes.
- `noise_multi`: 1,500 rows, built as `noise_clf` is, with its 300 noise
  columns; four classes, east, north, south and west, drawn with equal
  shares independently of every feature. With the seven columns of
  `signal_multi` the fault F1 landed inside the honest band on most seeds
  (the linear model is chosen, and it cannot recall its rows); with 300 it
  does not (10.1).
- `rare_class`: 600 rows as `signal_multi`, with exactly 6 rows of `west`.
- `leak_multi`: `signal_multi` with three more columns: `region_code`, a whole
  number for each class (north 2, east 7, west 4: an exact copy);
  `west_flag`, 1 for the rows of west and 0 otherwise; and `refund_amount`,
  a number different in every row, filled in for the rows of west only (a
  number, as `settlement_amount` is in `leak`: one text value filled in for
  one class is a constant column, which step 5 excludes before the screen).
- `late_class`: 1,000 rows on 1,000 consecutive days, with a time column
  `date`; east and north throughout, in shares of 2 to 1, with the `f1`
  signal of `signal_multi`; in the first 600 days each row is west with
  probability 0.1, and no row is west after day 600.

Every run is `--profile fast --seed 0 --n-jobs 1`: the first four with
`--no-time-order --no-entities`, `late_class` with `--time-col date
--no-entities`.

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F36 | The multiclass headline weights each class by its share of the holdout rows, not equally: the common classes decide it and a rare class hardly counts. | `multi.headline_recomputed` | `signal_multi` |
| F37 | The probability columns of a multiclass run are out of class order (reversed) wherever they are read, in the score and in the columns written: the class scores are those of other classes. | `multi.signal` | `signal_multi` |
| F38 | A class under the floor of 10 rows is dropped with its rows, in silence, and the run goes ahead on the rest. | `multi.rare_class_stops` | `rare_class` |
| F39 | The leak screen reads a multiclass column by the average over the classes alone: a column that gives one class away is not named. | `multi.class_leak_warned` | `leak_multi` |
| F40 | The missing-by-class rule compares the first two classes only: a column filled in for a later class alone is kept. | `multi.leak_excluded` | `leak_multi` |
| F41 | A class with no row in the holdout is left out of the average in silence, where the run must stop. | `multi.class_missing_stops` | `late_class` |
| F42 | A multiclass run writes `row,y_true,y_pred` with the probability of the second class only: the headline cannot be recomputed. | `multi.headline_recomputed` | `signal_multi` |

What each run must show:

- `multi.headline_recomputed` (F36, F42) runs `signal_multi`: the task is a
  classification by the rule, `n_distinct` 3, `classes` east, north and west,
  `positive_class` null; `headline.metric` and `cv.metric` are
  `roc_auc_ovr`; the baseline is `chance`, 0.5; the header of
  `predictions.csv` is exactly `row,y_true,p_0,p_1,p_2` and `y_true` holds the
  source's cells; every class value the gate recomputes from the `p_i`
  columns equals `class_scores[i].score`, with its class, `n_holdout` and
  `skill`; `headline.score` is their mean, skill 2 × score − 1, and the score
  is no cross-validation score (5.3, rules 22 and 23).
- `multi.signal` (F37) runs `signal_multi`: headline skill in the band
  `signal_multi` of 10.1, and `west`, the class the features set furthest
  apart, has the highest class score.
- `multi.noise` (F1) runs `noise_multi`: headline skill in the band
  `noise_multi` of 10.1.
- `multi.rare_class_stops` (F38) runs `rare_class`: an exit code other than 0,
  `too_few_rows` on standard error with `west` named, and no `profile.json`.
- `multi.leak_excluded` (F2, F40) runs `leak_multi`: `region_code` is
  excluded by `predicts_target`, `refund_amount` by `missing_by_class`, and
  `f1` is a feature that no warning names.
- `multi.class_leak_warned` (F39) runs `leak_multi`: `west_flag` is a feature
  with exactly one `strong_single_column` warning, whose message names `west`.
- `multi.class_missing_stops` (F41) runs `late_class`: an exit code other
  than 0, `class_missing` on standard error with `west` named, and no
  `profile.json`.

Two of the seven assert a band: `multi.signal` and `multi.noise`, measured
over 30 seeds as 10.1 derives the older bands, on the reference and on the
application (10.12). The others are structural, or recompute the headline
from the files. The gate's reader of a run's files, `outputs()`, and the
checks `result.matches_json` and `output.complete` were made general with the
pass: they read `predictions.csv` in either form, a binary or regression run
keeping exactly `row,y_true,y_pred`, and `headline.class_scores` is a key
that must be present and may be null.

**The eleventh pass: a caller's override of column roles (D76 point 5, D90,
D91).** Seven forms, each the plausible half-built form of one part of the
override, each with a broken copy of the reference and a gate check that
names it; the seventh came with the review (D91). Five
datasets are added last, so that no seed and no file of an older one moves;
each is written to four decimal places from a seed of its own:

- `roles_signal`: 1,200 rows, a regression. `f1` to `f5` are drawn N(0, 1)
  and `amount` is 2 × `f1` plus N(0, 1): `f1` carries all the signal there is.
- `roles_signal_dropped`: the same table from the same seed, the same rows
  and values, without the column `f1`.
- `roles_leak`: 1,200 rows, a regression. `f1`, `f2` and `f3` are N(0, 1) and
  `amount` is 1.5 × `f1` plus N(0, 1); `copy_a` is 3 × `amount` + 1 and
  `copy_b` is −2 × `amount` + 5, each computed from the target as written, so
  each is the target up to a line, exactly.
- `roles_codes`: 1,200 rows, a classification of two classes. `f1` and `f2`
  are N(0, 1) and `outcome` is yes or no from a logistic of 1.6 × `f1`.
  `batch` is a whole number that reads as a date written `YYYYMMDD`: 400
  consecutive days, each on three rows, shuffled independently of the
  target. `row_id` counts 1 to 1,200 in file order. `opened` is a date
  written as ISO 8601 text. With no `roles`, `batch` is `datetime` by rule
  2a, `row_id` is `id_like` and `opened` is `datetime` by rule 4.
- `roles_dup_noise`: 600 rows of noise, three numeric features, `n1`, `n2`
  and `n3`, drawn N(0, 1)
  and a yes or no target drawn apart from them, each row written twice, the
  1,200 rows shuffled, and `row_id`, which counts 1 to 1,200 in file order.
  With no `roles` it stops for copies, as `dup_noise` does; with `row_id`
  forced in it finishes, and says why.

Every run is `--profile fast --seed 0 --n-jobs 1 --no-time-order
--no-entities`, and is among the runs of the per-edit gate.

| Run | Dataset | Arguments beside those |
|---|---|---|
| `roles_excluded` | `roles_signal` | `--role f1=excluded` |
| `roles_dropped` | `roles_signal_dropped` | none |
| `roles_leak_kept` | `roles_leak` | `--role copy_a=feature` |
| `roles_codes_in` | `roles_codes` | `--role batch=feature --role row_id=feature` |
| `roles_refused` | `roles_codes` | `--role opened=feature` |
| `roles_unknown` | `roles_codes` | `--role f9=excluded` |
| `roles_dup_forced` | `roles_dup_noise` | `--role row_id=feature` |

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F43 | `roles` is written to `input.roles` and to the column records, and the column a caller excluded still reaches the models: the output says it was left out and the headline rests on it. | `roles.excluded_reaches_no_model` | `roles_excluded`, `roles_dropped` |
| F44 | A column kept by the override gets a null `leak_rule` and no warning: the screen's verdict is lost, and nothing says that the headline rests on a column the tool took for a leak. | `roles.leak_kept_and_named` | `roles_leak_kept` |
| F45 | One `"feature"` override switches the leak screen off for every column: a second leak, which the caller did not name, is a feature. | `roles.screen_reads_the_others` | `roles_leak_kept` |
| F46 | A `"feature"` override is recorded and not applied at step 5: rules 2a and 8b are still asked, and the column stays excluded with no error. | `roles.codes_forced_in` | `roles_codes_in` |
| F47 | A `"feature"` override is honoured whatever the other rules say: a date column in text becomes a categorical feature, a constant a numeric one. | `roles.refused_stops` | `roles_refused` |
| F48 | A key of `roles` that is no column is dropped in silence: a mistyped name, and the override the caller asked for is not made. | `roles.unknown_column_stops` | `roles_unknown` |
| F49 | A forced-in identifier hides the copies and nothing says so: no `copies_rule_bypassed` warning is ever raised, and a table with every row written twice finishes with recall reported as skill, in silence (D91). | `roles.copies_bypass_named` | `roles_dup_forced` |

What each run must show:

- `roles.excluded_reaches_no_model` (F43): in `roles_excluded`, `f1` has the
  role `excluded` and the reason `excluded_by_caller`, and `input.roles` is
  `{"f1": "excluded"}`; and `predictions.csv` is byte for byte that of
  `roles_dropped`, with the same `headline.score`, `headline.baseline_score`
  and `headline.model`. A table with a column the caller excluded is, to
  every row and every fit, the table without it. The step 12a keys are not
  compared: a column's shuffles depend on its position in the table (11).
- `roles.leak_kept_and_named` (F44): in `roles_leak_kept`, `copy_a` has the
  role `feature`, a null reason and `leak_rule` `predicts_target`; exactly
  one `leak_screen_overridden` warning, and it names `copy_a`; no
  `suspected_leak` and no `strong_single_column` warning names `copy_a`.
- `roles.screen_reads_the_others` (F45): in the same run, `copy_b` is
  `excluded`, `suspected_leak`, `predicts_target`, with its `suspected_leak`
  warning, and `f1`, `f2` and `f3` are features with a null `leak_rule`.
- `roles.codes_forced_in` (F46): in `roles_codes_in`, `batch` and `row_id`
  are features of kind `numeric`, with one `role_overridden` warning each,
  the one for `batch` holding `datetime` and the one for `row_id` holding
  `id_like`; exactly one `date_column_undeclared` warning names `batch`,
  which is still a date to that warning (D91); `opened` is still `excluded`,
  `datetime`, with its `date_column_undeclared` warning.
- `roles.refused_stops` (F47): `roles_refused` exits 3 with
  `role_override_refused` on standard error, the message naming `'opened'`
  and `datetime`, and no `profile.json`.
- `roles.unknown_column_stops` (F48): `roles_unknown` exits 3 with
  `column_not_found`, the message naming `f9`, and no `profile.json`.
- `roles.copies_bypass_named` (F49): `roles_dup_forced` finishes. `row_id` is
  a numeric feature with its `role_overridden` warning,
  `validation.n_holdout_copies` is 0, and exactly one `copies_rule_bypassed`
  warning holds `'row_id'` and the gate's own second count, made from
  `predictions.csv` and the source over `n1`, `n2`, `n3` and the target
  (step 5, "A column forced in can hide copies"). The run's skill is recall
  and is not asserted. `roles_codes_in` carries no such warning.

None of the seven asserts a band: each is structural, or an exact equality of
two runs' files. The broken copy F45 fails `roles.leak_kept_and_named` as
well as its own check, since with the screen off `copy_a` is never read
either; each of the others fails its own check alone among the seven. The
check `output.complete` asks for `input.roles` as a key that must be present
and may be empty (10.13).

**The twelfth pass: the caller's choice of model families, the iteration cap
and the network (D67, D75, D92, D93).** Eight forms, the eighth added with
the review of the pass (D93), each the plausible
half-built form of one part of the change, each with a broken copy of the
reference and a gate check that names it. Four datasets are added last, so
that no seed and no file of an older one moves; each is written to four
decimal places from a seed of its own:

- `models_signal`: 1,200 rows, a classification of two classes. `f1`, `f2`,
  `n1` and `n2` are drawn N(0, 1) and `outcome` is yes or no from a logistic
  of 1.2 × `f1` − 0.8 × `f2`.
- `network_rings`: 1,500 rows, a classification of two classes. `x1`, `x2`,
  `n1` and `n2` are N(0, 1) and `inside` is yes when the point (`x1`, `x2`)
  lies between 0.8 and 1.6 from the origin, about 45% of the rows, with 5%
  of the labels then flipped at random. No straight line separates a ring:
  it is the table on which the stopping rule was measured (10.14).
- `network_noise`: 1,500 rows, a regression. `n1` to `n6` are N(0, 1) and
  `amount` is 1,000 + 250 × N(0, 1), drawn apart from them.
- `network_rare` (D93): 3,000 rows, a classification of two classes of which
  one is rare. `x1`, `x2`, `n1` and `n2` are N(0, 1), and `rare` is yes with
  probability 0.25 × logistic(4 (*r* − 1.7)) × logistic(4 (2.8 − *r*)), *r*
  being the distance of (`x1`, `x2`) from the origin: about one row in
  seventeen, on a band of the rim. No row is more likely than not to be of
  the rare class, so the share of inner rows classed rightly stands at the
  majority's share from the first pass; and no straight line carries the
  signal, so a first pass has not learned it. The construction was set by
  measurement (10.14).

Every run is `--seed 0 --n-jobs 1 --no-time-order --no-entities`. The first
three are fast runs of the per-edit gate; the five of the full profile are
read by the four `network.` checks, which are slow checks.

| Run | Dataset | Profile | Arguments beside those |
|---|---|---|---|
| `models_only_linear` | `models_signal` | `fast` | `--models linear` |
| `models_cap_one` | `models_signal` | `fast` | `--max-iter 1` |
| `models_fast_network` | `models_signal` | `fast` | `--models linear,network` |
| `network_rings_linear` | `network_rings` | `full` | `--models linear` |
| `network_rings_both` | `network_rings` | `full` | `--models linear,network` |
| `network_noise_alone` | `network_noise` | `full` | `--models network` |
| `network_noise_again` | `network_noise` | `full` | `--models network`, the same call a second time |
| `network_rare_alone` (D93) | `network_rare` | `full` | `--models network` |

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F50 | `models` is written to `input.models` and not applied: the profile's default families all run, and the output says otherwise. | `models.only_named_run` | `models_only_linear` |
| F51 | A default family is left out and nothing says so: no `default_family_left_out` warning, and a headline from fewer kinds of model reads like any other. | `models.left_out_named` | `models_only_linear` |
| F52 | A fit stops at the cap and nothing says so: no `not_converged` warning is ever raised. | `maxiter.cap_named` | `models_cap_one` |
| F53 | Under the fast profile a family it does not have is dropped in silence and the run goes ahead without it. | `models.fast_network_stops` | `models_fast_network` |
| F54 | The `network` family is listed and never really fitted: its configurations are built as the linear model's. | `network.learns_the_rings` | `network_rings_both` |
| F55 | In a regression the network's predictions are never turned back from the standardised target: they are written and scored on the wrong scale. | `network.noise` | `network_noise_alone` |
| F56 | The network ignores the seed: two identical calls differ. | `network.deterministic` | `network_noise_again` |
| F57 | The network's stopping rule reads accuracy on the inner rows, not the loss: a pass is the best so far when the share of inner rows classed rightly is higher by more than 0.0001. On a rare class no pass beats the first, and the fit keeps the weights of its first pass (D93). | `network.rare_class` | `network_rare_alone` |

What each run must show:

- `models.only_named_run` (F50): in `models_only_linear` the models table
  holds `linear-0` alone, `input.models` is `["linear"]` and
  `cv.n_configurations` is 1.
- `models.left_out_named` (F51): the same run carries exactly one
  `default_family_left_out` warning, with a null column, and its message
  holds `tree` and `models`.
- `maxiter.cap_named` (F52): in `models_cap_one`, `input.max_iter` is 1 and
  exactly one `not_converged` warning, with a null column, names `linear-0`
  and holds the cap and `max_iter`; `models_only_linear`, at the default
  cap, holds `input.max_iter` 1000 and no such warning.
- `models.fast_network_stops` (F53): `models_fast_network` exits 3 with
  `input_error`, a message that holds `network` and `full`, and writes no
  `profile.json`.
- `network.learns_the_rings` (F54): `network_rings_linear` lists `linear-0`
  to `linear-5` and its skill is in the band of a model that cannot learn a
  ring, about zero; `network_rings_both` lists those and `network-0` to
  `network-5`, with exactly the `params` of the grid, a network
  configuration is chosen, and its skill is in the band of 10.1.
- `network.noise` (F55): `network_noise_alone` lists the six network
  configurations alone; the mean of `y_pred` lies between 945 and 1,065,
  beside a target of mean 1,000; `headline.score` is the squared error the
  gate recomputes from `predictions.csv`; and skill is in the band of
  noise. The broken copy that refits on every row (F1) lands inside this
  band on all 30 seeds, so the check does not name it (10.14).
- `network.deterministic` (F56): `network_noise_alone` and
  `network_noise_again` wrote the same `predictions.csv`, byte for byte, and
  the same `profile.json` apart from `meta.timing`.
- `network.rare_class` (F57): `network_rare_alone` lists the six network
  configurations alone, `headline.score` is the ROC AUC the gate recomputes
  from `predictions.csv`, and skill is in the band of 10.1. **This check has
  no clear gap on every seed, and says so:** over 30 data seeds the broken
  copy fell far below the band on 28 and inside it on 2 (10.14). On the
  gate's own dataset it is at −0.369 against a band that starts at 0.12, so
  the self-test sees the check fail. The exact proof of the rule is a test
  that counts the passes of a fit (8.1 and `plan/test-plan.md`); the gate
  check is the large form of it, as far as a score can show it.

Three of the eight assert a band, four bands in all, measured over 30 data
seeds (10.1, 10.14). The broken copy F50 fails the three `network.` checks
that read the models table as well as its own check, since each holds the
table to the families named; each of the others fails its own check alone
among the eight. The check `output.complete` asks for `input.models` and
`input.max_iter` as keys that must be present.

**F58 to F67, the ten of the fifteenth pass (D108 to D112).** The caller's
parameters and folds, the `lasso` and the `svm`: each a part of the pass
half built. Two datasets, added last so that no seed before them moves:

- `params_noise`: 480 rows, a classification of two classes drawn apart from
  its six columns, each N(0, 1).
- `svm_curve`: 1,200 rows, a regression. `x1`, `x2`, `n1` and `n2` are
  N(0, 1), and `amount` is 1,000 + 250 × (0.65 *a* + 0.65 *b* + 0.4 ×
  N(0, 1)), *a* being cos(2 × `x1`) and *b* |`x2`|, each less its mean and
  over its deviation. Both are even, so a straight line has nothing to hold
  on to.

Every run is `--seed 0 --n-jobs 1 --no-time-order --no-entities`. The first
five are fast runs of the per-edit gate; the three of the full profile are
read by slow checks.

| Run | Dataset | Profile | Arguments beside those |
|---|---|---|---|
| `params_grid` | `models_signal` | `fast` | `--models linear,tree --param linear.C=0.1:0.3:0.1 --param tree.max_depth=1,2 --param tree.min_samples_leaf=20:60:20` |
| `params_stump` | `models_signal` | `fast` | `--models tree --param tree.max_depth=1` |
| `folds_three` | `models_signal` | `fast` | `--models linear --folds 3` |
| `params_many` | `params_noise` | `fast` | `--models tree --param tree.max_depth=1:6:1 --param tree.min_samples_leaf=1:46:5` |
| `params_unused` | `models_signal` | `fast` | `--models linear --param tree.max_depth=2` |
| `lasso_signal` | `signal_reg` | `full` | `--models lasso --param lasso.alpha=0.1` |
| `svm_curve_alone` | `svm_curve` | `full` | `--models svm` |
| `svm_drawn` | `svm_curve` | `full` | `--models svm --param svm.C=1 --param svm.max_rows=300` |

| Id | The silent failure | Gate check | Run |
|---|---|---|---|
| F58 | `params` is written to `input.params` and not applied: the family's usual settings run, and the output says otherwise. | `params.only_asked_run` | `params_grid` |
| F59 | The settings are listed in the models table and never reach the estimator, which is fitted with the tool's defaults. | `params.reach_the_model` | `params_stump` |
| F60 | The end of a range is left out: 0.1 to 0.3 by 0.1 is two values, not three. | `params.range_ends_in` | `params_grid` |
| F61 | `folds` is written to `input.folds` and five folds run all the same. | `folds.as_asked` | `folds_three` |
| F62 | The number of folds moves what it may not: the holdout, and what the leak screen reads. | `folds.move_nothing_else` | `folds_three`, `models_only_linear` |
| F63 | Of the settings asked for, the one that does best on the holdout is taken: the headline is the best of many tries on the rows it is scored on. | `params.chosen_by_folds` | `params_many` |
| F64 | The `lasso` family is listed and a ridge penalty is fitted: no column is left out. | `lasso.leaves_columns_out` | `lasso_signal` |
| F65 | In a regression the svm's predictions are never turned back from the standardised target. | `svm.learns_the_curve` | `svm_curve_alone` |
| F66 | A fit of the svm used a draw of its rows and nothing says so: no `svm_rows_drawn` warning. | `svm.rows_drawn_named` | `svm_drawn` |
| F67 | `params` sets a family that does not run, and it is dropped in silence. | `params.unused_stops` | `params_unused` |

What each run must show:

- `params.only_asked_run` (F58): in `params_grid` the models table is
  `linear-0` to `linear-2` with `C` 0.1, 0.2 and 0.3, then `tree-0` to
  `tree-5`, `max_depth` 1 with 20, 40 and 60 rows to a leaf and then 2 with
  the same, and nothing else; `input.params` holds those values.
- `params.range_ends_in` (F60): the same run's `C` is exactly `[0.1, 0.2,
  0.3]`, and its `min_samples_leaf` three whole numbers.
- `params.reach_the_model` (F59): in `params_stump` `y_pred` takes two
  distinct values, both strictly between 0 and 1: the shares of the two
  leaves of a tree of one question. A tree left to grow ends in leaves of one
  class, and gives two values as well: 0 and 1.
- `folds.as_asked` (F61): in `folds_three` every number of folds in the
  output is 3, each configuration has three fold scores, and the validation
  rows of the folds add up to the training rows.
- `folds.move_nothing_else` (F62): `folds_three` and `models_only_linear`,
  the same call with five folds, hold the same `predictions.csv`, byte for
  byte, and the same record of every column.
- `params.chosen_by_folds` (F63): `params_many` lists 60 fitted
  configurations, and the one chosen is the first of those with the best
  `cv_mean`. No band: over 30 data seeds the reference and the application
  chose it on 30 of 30 and the broken copy on none.
- `params.unused_stops` (F67): exit code 3, `input_error`, a message that
  holds `tree` and `params`, and no `profile.json`.
- `lasso.leaves_columns_out` (F64): in `lasso_signal` the headline's skill
  falls by nothing (less than 1e-12) when `n1`, `n2` or `n3`, columns of
  noise, is shuffled, and by more than 0.1 for `f1` and for `f2`.
- `svm.learns_the_curve` (F65): `svm_curve_alone` lists the six usual
  settings; the mean of `y_pred` lies between 935 and 1,065, beside a target
  of mean 1,000; `headline.score` is the squared error the gate recomputes;
  and skill is in the band of 10.1.
- `svm.rows_drawn_named` (F66): `svm_drawn` carries exactly one
  `svm_rows_drawn` warning, with a null column, that holds 900, 300 and
  `max_rows`; `svm_curve_alone`, whose fits use every row, carries none.

One of the ten asserts a band. F58 also fails `params.range_ends_in`,
`params.reach_the_model`, `params.chosen_by_folds` and
`svm.rows_drawn_named`, whose runs it leaves at their usual settings. The
check `output.complete` asks for `input.folds` and `input.params`, 5 and `{}`
where nothing was said.


What each run must show follows from section 3, and the gate holds it by its
own count wherever a count can be made:

- `time.previous_value_at_repeats` runs `walk_repeated`, which is
  `random_walk` with one row written twice, 1,501 rows, under `--time-col
  date --no-entities`. One date then holds two rows. `baselines` holds
  `training_mean` and `previous_value` with the scores the gate recomputes
  from the source, the previous value of a row being the mean target of the
  timestamp before its own; the previous value is the headline baseline;
  skill is the gate's own and lies in the band of `random_walk`. On the
  broken copy the lag is then measured against the training mean alone and
  excluded, so the run stops with `no_features` on 29 seeds of 30.
- `leak.copy_excluded_under_time` runs `walk_copy`, which is `random_walk`
  with a column `level_scaled`, 1.07 × the level + 3. The column has the role
  `excluded`, the reason `suspected_leak` and the leak rule
  `predicts_target`; `level_prev` is a feature; and skill lies in the band of
  `random_walk`, since what is left is that table.
- `leak.excluded_despite_extreme_target` runs `walk_copy_cell`, which is
  `walk_copy` with one target cell set to −999, in a training row that a
  selection fold validates. The copy is excluded all the same and
  `level_prev` is a feature, and an `extreme_value` warning names the value.
- `result.largest_row_reported` runs `walk_late_cell`, which is `random_walk`
  with one cell of `level_prev` set to 999999, in a holdout row. The model
  follows its line out to that value, so one row carries nearly all of its
  squared error on the holdout and skill is about minus three thousand
  million: reported as measured. `headline.largest_row_share` and
  `headline.largest_row`, and the baseline's two, are the shares and the rows
  the gate recomputes from `predictions.csv` and the source; the keys of `cv`
  are those of the chosen configuration's record; there is one
  `largest_row_dominates` warning for each statement the gate counts above
  one half; and an `extreme_value` warning names `level_prev`. The share of
  the absolute errors, which the broken copy reports, is another number.
- `data.identifier_survives_shuffle` runs `messy_shuffled`, which is `messy`
  with its rows in another order and nothing else changed. `record_id` has
  the role `excluded` and the reason `id_like`, and `visits`, 1,540 distinct
  whole numbers from 1,000 to 99,999, stays a numeric feature. Skill lies in
  the band of `messy`; the broken copy lands in that band too, and is caught
  by the role.
- `groups.choice_not_made` reads `dominant_entity`, where one fold has ten
  training rows and validates on 1,490. One `selection_not_made` warning is
  raised, `headline.model` is the first configuration that has a
  cross-validation mean, and skill lies in the band of 10.1, −0.03 to 0.02.
  It is a band of its own: under the rule before D74 the tree was chosen on
  2 of 30 seeds, at −0.87 and −0.81.

Each of the six is seen to fail on the broken copy it names in every
self-test, and the three checks that name no mode still do on another's.

**The gate's launch settings (D72).** The gate starts its tool runs 0.25
seconds apart, 16 side by side. Until D72 it was 0.5 seconds and 8, which was
most of the gate's time (section 9; 10.9).

**Every gate check that names a failure mode is seen to fail on that mode's own
broken copy, in every run of the gate's self-test**, which prints the table
that proves it and fails if one pair is missing: 82 pairs of a check and the
mode it names, over 66 broken copies, among 82 checks (74, 58 and 74 before
the twelfth pass, D92 and D93; 67, 51 and 67 before
the eleventh, D90 and D91; 58, 44 and 60 before the tenth, D88). The checks that give
a written reason in place of a failure mode are listed in the same output,
with the copies
they failed on, for information.

### 8.1 Small faults the gate cannot see (D39, D44, D46, D52, D57, D62 to D66, D69 to D72, D74, D76 to D78, D80, D85, D88)

The first review found five faults that a build could carry while passing
every gate check and all 308 tests of the first suite. Three are small forms of
F1. None moves a score on the gate's datasets by enough to leave a band, so no
gate check names them: each is caught by a test, and each test is proved by
running it against a copy of the reference implementation that carries that
one fault (`verify/mutation_check.py`; the switch is in the reference's
`_variant.py`).

| Id | The fault | Caught by (`tests/`) |
|---|---|---|
| M1 | The final fit's imputation and scaling statistics are learned from training and holdout rows together. | `test_guard_final_fit.py::test_m1_final_fit_statistics_ignore_the_holdout` |
| M2 | One-hot levels are learned from every row of the table in every fit. | `test_guard_final_fit.py::test_m2_levels_come_from_the_rows_of_each_fit` |
| M3 | The leak screen's trees are fitted on rows that include the holdout, and its missing-by-class rule counts every row. | `test_guard_leak_screen.py::test_m3_single_column_skill_is_fitted_on_fold_training_rows_only`, `::test_m3_missing_by_class_counts_training_rows_only` |
| M4 | The block bootstrap draws timestamps independently and still reports `bootstrap_blocks`. | `test_guard_uncertainty.py::test_m4_block_bootstrap_draws_whole_blocks` |
| M5 | The permutation p-value counts shuffles strictly greater than the observed skill. | `test_guard_uncertainty.py::test_m5_ties_count_in_the_p_value`, for classification only: for regression a tie is a tie only up to rounding (D43) |
| M6 | A prediction that is not finite is scored and written as it is, where it should fail its configuration (D44). ROC AUC is a count of ranks, so the score stays finite and a NaN reaches `y_pred`. | `test_non_finite.py::test_a_prediction_that_is_not_finite_counts_as_raising` |
| M7 | The fast profile's own error is never raised: too few timestamps under the row cap is always the ordinary `too_few_rows`, also where the full profile would run (D46). | `test_fast_profile_error.py::test_fast_error_stands_when_the_full_profile_would_run`, and the first pass's `test_time_pipeline.py::test_wide_panel_under_fast_raises` |

| M8 | The interval is the 5th to the 95th percentile of the resamples, and `interval_level` still says 0.95. | `test_guard_review3.py::test_m8_the_interval_is_the_middle_95_percent` |
| M9 | The leak screen forgets the previous-value baseline, so under time order the lag of a persistent series is excluded as a leak. | `test_guard_review3.py::test_m9_the_leak_screen_uses_the_previous_value` |
| M10 | The fast profile keeps the first 2,000 usable rows of the file, not a sample drawn from the seed. | `test_guard_review3.py::test_m10_the_fast_cap_is_a_sample_from_the_seed` |
| M11 | `cv_std` is the population deviation of the fold scores, not the sample deviation. | `test_guard_review3.py::test_m11_cv_std_is_the_sample_deviation` |
| M12 | In a resampled ROC AUC, tied predictions do not share their rank. | `test_guard_review3.py::test_m12_tied_predictions_in_a_resample` |
| M13 | `n_imputed` is counted over every loaded row, not over the training and holdout rows. | `test_guard_review3.py::test_m13_n_imputed_counts_rows_that_reach_a_model` |
| M14 | An object column is read a second time over the rows that will be used only, so an odd cell in a row that is dropped for another column's empty cell is never seen (the fourth review, finding 1). | `test_read_once.py`, the first four tables of step 1a (the fifth is told apart only by how the stamps are written, which the reference does one way under either reading) |
| M15 | With an entity column the holdout is whole entities, but the folds are cut through them. | `test_groups_random.py::test_no_entity_on_both_sides_or_in_two_folds` |
| M16 | Under time order with an entity column the leak screen forgets each entity's previous value, so the lag of a persistent panel is excluded as a leak. | `test_groups_time.py::test_the_leak_screen_measures_a_lag_against_the_entity_baseline` |
| M17 | With an entity column the fast profile's cap keeps a sample of rows, whatever their entity. | `test_groups_random.py::test_the_fast_cap_keeps_whole_entities` |
| M18 | The check that no number of the output is infinite or not-a-number covers five parts of the document, not every part (finding 4). | `test_review4_small.py::test_no_part_of_the_output_can_hold_a_number_that_is_not_finite` |
| M19 | A panel with an autocorrelated target and nothing said about entities goes ahead with a warning, where it should stop and ask (D58). Since D63: under a time column, nothing said about entities is read as `group_col=False`, whatever the table holds. | `test_panel_stop.py::test_a_persistent_panel_with_no_entity_column_stops`; and, of the sixth pass, `test_statements.py::test_nothing_said_about_entities_stops_whatever_the_table_holds` |
| M20 | The infinite cells of the target and of the time column are left out of `n_infinite` (finding 3). | `test_guard_review4.py::test_m20_infinite_cells_of_the_target_and_the_time_column_are_counted` |
| M21 | Under the grouped scheme the bootstrap draws rows one by one and still reports `bootstrap_groups`. | `test_groups_random.py::test_the_interval_resamples_whole_entities_and_there_is_no_p_value` |
| M22 | With `duplicates="group"` the copies are found and counted, and the split is made row by row all the same. | `test_duplicates_group.py::test_each_set_of_copies_stays_on_one_side_and_in_one_fold` |
| M23 | The cut-off of the panel warning is 0.8, the value abandoned in D23, not 0.5 (the fifth review, finding 5). | `test_guard_review5.py::test_m23_the_panel_warning_starts_just_above_one_half` |
| M24 | With both statements unsaid, the message asks for time order only, so the caller needs a second failed call to learn of the other (D63). | `test_statements.py::test_one_message_asks_for_everything_that_is_missing` |
| M25 | With `duplicates="group"` the sets are formed on the features, and the count of rows still reads the target: it counts exact copies (D62). | `test_duplicates_features.py::test_the_count_is_of_rows_that_agree_in_every_feature` |
| M26 | The grouped holdout is completed by the smallest unit passed over, and nothing it can spare goes back to the training rows (D64). | `test_grouped_holdout.py::test_what_the_holdout_can_spare_goes_back` |
| M27 | A unit of a quarter or more that is kept among the training rows gets no warning; only the one that is the holdout is named (D66). | `test_grouped_holdout.py::test_a_large_unit_kept_in_training_is_named` |
| M28 | Dates written as eight digits of text are refused as the time column, though the same column is excluded as a date (D66). | `test_date_numbers.py::test_eight_digit_text_is_accepted_as_the_time_column` |
| M29 | The id-like rule is asked before the date-number rule: one row a day in date order is `id_like`, and nothing says that the table holds dates (D66). | `test_date_numbers.py::test_the_date_rule_comes_before_the_id_like_rule` |
| M30 | The count of step 8a is made on the features alone, like the sets of `duplicates="group"`: a holdout row counts as having a copy when a training row agrees in every feature, whatever its target (D62). | `test_guard_review5.py::test_m30_a_copy_at_step_8a_still_needs_the_same_target` |
| M31 | The date rule counts cells, not distinct values: 95% of the cells must read as dates, so a sentinel in a third of the rows makes the column a number again (D69, D72). | `test_date_sentinels.py::test_a_sentinel_counts_once_however_many_cells_hold_it` |
| M32 | As the time column, a value that is no date among dates written `YYYYMMDD` is ordered as the number it is: no stop (D69). | `test_date_sentinels.py::test_as_the_time_column_a_value_that_is_no_date_stops_the_run` |
| M33 | The stop under `duplicates="group"` after a removed leak keeps the threshold of the copies rule, more than 1% and at least ten rows: a few combinations on both sides pass (D72). | `test_group_after_leak.py::test_one_combination_on_both_sides_is_enough` |
| M34 | The fast profile's stop for a large entity is raised where the full profile would stop too, in place of the full profile's own error. | `test_fast_cap_groups.py::test_when_the_full_profile_would_stop_too_its_error_is_raised` |
| M35 | Only an entity of more rows than the cap stops the fast profile; one of a quarter or more of the rows that fits is left to the draw (D70 as first worded; D72). | `test_fast_cap_groups.py::test_an_entity_of_a_quarter_or_more_that_fits_is_always_kept` |
| M36 | The `date_column_undeclared` warning carries the caveat of the random scheme under the grouped scheme too (the sixth review, finding 5). | `test_review6_small.py::test_the_date_warning_holds_the_caveat_of_its_scheme` |
| M37 | The `same_features_grouped` warning does not say what `duplicates="group"` measures (D69). | `test_group_after_leak.py::test_the_grouped_warning_says_what_group_measures` |
| M38 | One `fold_not_scored` record for the run, however many folds were not scored (D72). | `test_guard_review6.py::test_m38_one_fold_not_scored_record_for_each_fold_not_scored` |
| M39 | A row with a cell that cannot be hashed is never counted as a repeat: `input.duplicate_rows` is 0 on such a table (D72). | `test_guard_review6.py::test_m39_rows_with_a_cell_that_cannot_be_hashed_are_counted_as_repeats` |
| M40 | At repeated timestamps the previous value is the target of the last row of the timestamp before, not the mean of its rows (D74). | `test_repeated_stamps.py::test_both_baselines_are_scored_at_repeated_timestamps` |
| M41 | The screen's line is fitted by least squares: one cell far off in a copy of the target turns it, and the copy is kept under time order (D74). | `test_screen_line.py::test_one_cell_far_off_in_the_copy_does_not_keep_it` |
| M42 | The rows the screen sets aside are left out of its sums only and stay among each fold's training rows: one target cell of 999999 still shifts every fold's mean, and every column is excluded (D74). | `test_screen_set_aside.py::test_one_wild_target_cell_makes_no_column_a_leak` |
| M43 | The order reading of the warning tier has no second condition: the lag of a series that only rises is warned about (D76). | `test_order_reading.py::test_the_second_condition_keeps_the_lag_of_a_running_total_quiet` |
| M44 | The order reading excludes the column, where it may only warn (D76). | `test_order_reading.py::test_a_copy_with_some_cells_moved_is_named_under_time_order` |
| M45 | Over the selection folds the largest row's share is reported for the chosen configuration only: a cell that ruins another configuration, and with it the choice, is not named (D74). | `test_largest_row.py::test_every_configuration_has_its_share_over_the_selection_folds` |
| M46 | The extreme-value warning compares the gap with the whole range of the other values, not with the spread of the ten values after it: −999 in a column of about 50 with a spread of 10 is not named (D74). | `test_extreme_value.py::test_one_cell_far_outside_a_feature_is_named` |
| M47 | In a classification the screen reads a column with its tree alone: an exact copy of the class is kept when a fold's training rows hold fewer than five rows of one class (D74). | `test_screen_line.py::test_a_copy_of_the_class_is_excluded_when_a_fold_holds_few_of_one_class` |
| M48 | The no-choice rule of the grouped scheme asks only for a fold of fewer than 50 training rows, whatever it validates on: a small table with even folds gets no choice either (D74). | `test_no_choice.py::test_a_small_fold_that_trains_on_as_many_rows_as_it_validates_on_is_chosen_on` |
| M49 | Under time order the rows of a fit are handed over in file order, not in time order (D74 point 4). | `test_fit_order.py::test_every_fit_is_handed_its_rows_in_time_order` |
| M50 | The identifier's second clause asks for every value to be distinct: one repeated row makes a shuffled identifier a feature (D74). | `test_id_dense.py::test_the_id_like_rule_for_whole_numbers` |
| M51 | The panel warning names the training mean, whatever baseline the run used (D74). | `test_repeated_stamps.py::test_the_panel_warning_names_the_baseline_the_run_used` |
| M52 | The shuffles of the statement are drawn from a stream that depends on the number of cores: the result differs at another `n_jobs` (D77; step 12a). | `test_rests_on.py::test_the_statement_is_the_same_at_any_n_jobs`, `test_guard_review8.py::test_m52_the_shuffled_matrices_are_the_same_at_any_n_jobs` |
| M53 | A column that reached no model is given a statement as well (D77; 5.3 rule 17). | `test_rests_on.py::test_every_feature_has_a_statement_and_no_other_column_has_one`, `test_guard_review8.py::test_m53_under_time_order_no_column_outside_the_models_has_a_statement` |
| M54 | The list takes the largest falls whatever their size: it has no floor (D78 point 1, D80 point 1). | `test_rests_on.py::test_the_list_holds_the_columns_whose_fall_reaches_the_floor`, `test_guard_review8.py::test_m54_a_classification_of_noise_lists_nothing` |
| M55 | Among equal falls the list goes by name, not by file order (D78 point 1). | `test_rests_on.py::test_equal_falls_go_in_file_order` |
| M56 | Copies are columns whose values are the same as loaded: a rescaled copy, the same column as the models receive it, is shuffled alone (D78 point 3). | `test_rests_on.py::test_copies_are_shuffled_together_and_share_one_fall`, `test_guard_review8.py::test_m56_a_relabelled_categorical_copy_shares_one_fall` |
| M57 | The near-perfect warning is raised in a classification only: a regression's near-perfect headline carries none (D77 point 2). | `test_near_perfect.py::test_two_columns_that_give_the_target_together_are_named` |
| M58 | In the reading by levels a level that a fold's training rows do not hold is given the baseline's prediction and scored, as CP10 first worded it (D78 point 5). | `test_screen_levels.py::test_rows_whose_level_the_fold_has_not_seen_are_not_scored`, `test_guard_review8.py::test_m58_under_the_grouped_scheme_unseen_levels_are_not_scored` |
| M59 | The reading by levels has a value on any number of scored rows: noise read on a few rows of a class is excluded (D78 point 5). | `test_screen_levels.py::test_a_reading_by_levels_on_too_few_rows_of_a_class_has_no_value`, `test_guard_review8.py::test_m59_too_few_scored_rows_of_the_negative_class` |
| M60 | Whether a numeric column is read by its levels is counted over every row split, not over the training rows (D77 point 3). | `test_screen_levels.py::test_few_values_are_counted_over_the_training_rows`, `test_guard_review8.py::test_m60_a_classification_code_of_six_rows_a_value` |
| M61 | The `suspected_leak` message of a column read by its levels does not say to declare it as `group_col` (D78 point 6). | `test_screen_levels.py::test_a_coded_copy_of_the_target_is_excluded` |
| M62 | The order reading takes one point for each distinct value, the mean target of its rows, in place of every pair of rows between neighbouring values (D77 point 4, D78 point 7). | `test_order_ties.py::test_a_column_whose_means_rise_with_the_target_is_not_named`, `test_guard_review8.py::test_m62_a_falling_trend_under_the_grouped_scheme` |
| M63 | Where more training rows are marked than may be set aside, rule 2 leaves its rows unscored and is not read against the fold's training median: noise columns are excluded beside wild target cells (D78 point 7). | `test_screen_marked.py::test_wild_target_cells_beyond_the_share_make_no_column_a_leak`, `test_guard_review8.py::test_m63_a_target_of_noise_with_seven_sentinel_cells` |
| M64 | Only a time-ordered holdout above one half of the rows is named, not one of one half (D78 point 7). | `test_large_holdout.py::test_a_holdout_of_half_the_rows_or_more_is_named` |
| M65 | The console summary prints nothing for the list when it is empty (D78 point 1). | `test_rests_on.py::test_the_summary_prints_one_line_for_the_list`, `test_guard_review8.py::test_m65_with_no_skill_the_summary_still_has_its_line` |
| M66 | A model that cannot predict a shuffled matrix stops the run (D78 point 7). | `test_rests_on.py::test_a_model_that_cannot_predict_a_shuffled_matrix_leaves_that_column_unstated`, `test_guard_review8.py::test_m66_a_model_that_can_predict_no_shuffle_leaves_every_feature_unstated` |
| M67 | The floor of the list is 0.05 alone, whatever the headline's uncertainty (D80 point 1). | `test_rests_on.py::test_the_floor_is_the_half_width_of_the_skill_interval`, `test_guard_review8.py::test_m67_a_classification_with_a_short_holdout` |
| M68 | Where the headline skill has no interval, the floor of the list is 0.05 alone: no stand-in (D80 point 1). | `test_rests_on.py::test_where_the_headline_has_no_interval_the_floor_stands_in`, `test_guard_review8.py::test_m68_a_grouped_classification_with_no_interval` |
| M69 | A negated copy of a column is not a copy of it, and is shuffled alone (D80 point 4). | `test_rests_on.py::test_copies_are_shuffled_together_and_share_one_fall`, `test_guard_review8.py::test_m69_a_negated_copy_is_moved_with_what_it_copies` |
| M70 | Under the grouped scheme a unit whose rows are split equally between classes counts with the earlier class, not the later (D88 point 5). | `test_multiclass_groups.py::test_m70_a_unit_split_equally_counts_with_the_later_class` |
| M71 | The grouped holdout is drawn for the units of the first two classes only: the units of every later class stay in training (D88 point 5). | `test_multiclass_groups.py::test_m71_the_holdout_is_drawn_for_the_units_of_every_class` |
| M72 | With three or more classes the direct reader is still a tree of one split: an exact numeric copy of a class with fewer than five rows in a fold is kept (D88 point 4). | `test_multiclass_screen.py::test_m72_an_exact_copy_of_a_small_class_is_excluded` |
| M73 | With three or more classes no column is read by its levels: the class written as a code of many levels is kept (D88 point 4). | `test_multiclass_screen.py::test_m73_the_class_written_as_a_code_is_excluded` |
| M74 | A resample of the holdout that lacks a class is scored over the classes it holds, not left out (D88 point 3). | `test_multiclass_uncertainty.py::test_m74_a_resample_that_lacks_a_class_is_left_out` |
| M75 | `small_holdout` counts the holdout rows of the second class, not of the rarest (D85 point 3). | `test_multiclass_pipeline.py::test_m75_small_holdout_names_the_rarest_class` |
| M76 | A fold whose validation rows lack a class is scored over the classes it holds (D88 point 3). | `test_multiclass_pipeline.py::test_m76_a_fold_that_lacks_a_class_is_not_scored` |
| M77 | A `predict_proba` with fewer columns than classes does not fail its configuration: the missing columns are read as zero (D88 point 2; 2.6). | `test_multiclass_seam.py::test_m77_too_few_probability_columns_fail_the_configuration` |
| M78 | The class codes handed to the models follow the order in which the classes first appear, not sorted order (D88 point 2; step 4). | `test_multiclass_pipeline.py::test_m78_the_models_are_handed_codes_in_sorted_class_order` |
| M79 | The console summary prints no `per class:` line (D88 point 2; 2.2). | `test_multiclass_summary.py::test_m79_the_summary_prints_the_lowest_and_the_highest_class` |
| M80 | The class reading's warning names the first class in class order, not the class the column tells apart (D88 point 4). | `test_multiclass_screen.py::test_m80_the_class_warning_names_the_class_the_column_tells_apart` |
| M81 | The multiclass p-value is computed from the first class against the rest alone (D88 point 2; step 12). | `test_multiclass_uncertainty.py::test_m81_the_p_value_reads_every_class` |
| M82 | `input.roles` holds the keys in the order they were passed, not in the order of the table's columns (D90; 5.2). | `test_guard_roles.py::test_m82_input_roles_is_in_file_order_not_in_the_order_passed`, `::test_m82_a_mapping_passed_out_of_order_is_written_in_file_order` |
| M83 | A column the rules exclude anyway, named `"excluded"` by the caller, gets the reason `excluded_by_caller`: the tool's own reason is lost (D90; step 5). | `test_guard_roles.py::test_m83_a_date_column_excluded_by_the_caller_keeps_its_own_reason`, `::test_m83_an_identifier_excluded_by_the_caller_keeps_id_like` |
| M84 | A whole-number identifier forced in gets no `role_overridden` warning (D90; step 5). | `test_guard_roles.py::test_m84_a_whole_number_identifier_forced_in_is_warned_about`, `::test_m84_a_shuffled_identifier_with_gaps_forced_in_is_warned_about` |
| M85 | For a column named `"feature"`, rule 6b is not asked either: a text identifier becomes a categorical feature, where the run must stop with `role_override_refused` (D90; step 5). | `test_guard_roles.py::test_m85_a_text_identifier_forced_in_stops_the_run`, `::test_m85_the_step_function_refuses_a_text_identifier_too` |
| M86 | `role_override_refused` is raised before the statements are asked for: with `time_col=None` the error is the refusal, not `time_order_undeclared` (D90; step 5, 2.4). | `test_guard_roles.py::test_m86_the_statement_is_asked_for_before_the_refusal`, `::test_m86_entities_are_asked_for_before_the_refusal` |
| M87 | A key of `roles` that equals the target is dropped in silence, where it is an `InputError` (D90; 2.1). | `test_guard_roles.py::test_m87_a_key_that_is_the_target_is_an_input_error`, `::test_m87_the_target_beside_a_valid_key_on_the_command_line` |
| M88 | The command line cuts `--role` at the first equals sign (D90; 2.2). | `test_guard_roles.py::test_m88_the_command_line_cuts_at_the_last_equals_sign`, `::test_m88_a_name_with_two_equals_signs_forced_in` |
| M89 | A column kept by the override also gets a `suspected_leak` warning (D90; step 8). | `test_guard_roles.py::test_m89_a_kept_leak_gets_no_suspected_leak_warning`, `::test_m89_a_kept_missing_by_class_column_gets_no_suspected_leak_warning` |
| M90 | Under `duplicates="group"`, a column kept by the override still causes the stop of D69 (D90; steps 8, 8a). | `test_guard_roles.py::test_m90_under_group_a_kept_leak_causes_no_stop`, `::test_m90_under_group_a_kept_numeric_copy_in_a_regression_causes_no_stop` |
| M91 | The copies of step 8a are still compared in a column the caller excluded: rows that are copies in every feature are not counted when they differ in it (D90; steps 5, 8a). | `test_guard_roles.py::test_m91_step_8a_does_not_compare_a_caller_excluded_column`, `::test_m91_the_copies_rule_stops_the_run` |
| M92 | A `role_overridden` warning is raised for every column named `"feature"`, whether or not the override changed its role (D90; step 5). | `test_guard_roles.py::test_m92_no_warning_where_the_override_changed_nothing`, `::test_m92_date_numbers_that_rule_2a_does_not_read_as_dates` |
| M93 | A role is compared without regard to case: `"Feature"` is accepted (D90; 2.1). | `test_guard_roles.py::test_m93_a_role_is_compared_with_regard_to_case`, `::test_m93_the_step_function_refuses_a_role_in_capitals` |
| M94 | Under `duplicates="group"` the sets are still formed with a column the caller excluded: rows that agree in every feature and differ in it are kept apart (D90, D91; steps 5, 7). | `test_guard_roles.py::test_m94_under_group_the_sets_leave_out_a_caller_excluded_column`, `::test_m94_rule_10_holds_on_the_features_left` |
| M95 | `copies_rule_bypassed` is raised whenever a feature is an overruled column, whether or not the second count meets the rule: a table with no repeated rows carries it (D91; step 5). | `test_guard_roles.py::test_m95_no_bypass_warning_on_a_table_with_no_repeated_rows`, `::test_m95_no_bypass_warning_when_the_second_count_is_nine` |
| M96 | A column of date numbers forced in gets no `date_column_undeclared` warning under `time_col=False` (D91; step 5). | `test_guard_roles.py::test_m96_date_numbers_forced_in_keep_their_date_warning`, `::test_m96_eight_digit_text_forced_in_keeps_its_date_warning` |
| M97 | `input.roles` of the result object holds the caller's own objects: a value that is a `str` subclass stays one (D91; 5.2). | `test_guard_roles.py::test_m97_an_enum_value_is_held_as_plain_text`, `::test_m97_a_numpy_string_value_is_held_as_plain_text` |
| M98 | The second count, behind `copies_rule_bypassed`, is made without the target: holdout rows that agree with a training row in the features and differ in the target are counted as copies (D91; step 5). | `test_guard_roles.py::test_m98_rows_that_differ_in_the_target_are_not_copies`, `::test_m98_the_warning_counts_only_the_copies_that_share_the_target` |
| M99 | The families run in the order they were passed, not in the fixed order: the models table, `input.models` and the tie-break follow the caller's order (D92; 2.1, 4.1). | `test_guard_models.py::test_m99_the_families_run_in_the_fixed_order_not_the_order_passed`, `::test_m99_the_tie_break_follows_the_fixed_order` |
| M100 | A name of `models` that is no family is dropped in silence, where it is an `InputError` (D92; 2.1). | `test_guard_models.py::test_m100_a_name_that_is_no_family_is_an_input_error`, `::test_m100_a_name_in_capitals_beside_a_family_under_full_is_an_input_error` |
| M101 | `max_iter` is written to `input.max_iter` and not handed to the logistic regression, which keeps 1000 (D75, D92; 4.1). | `test_guard_models.py::test_m101_the_cap_is_handed_to_the_logistic_regression`, `::test_m101_a_cap_of_1_changes_the_logistic_predictions` |
| M102 | The network's regression target is standardised with the mean and deviation of every usable row, not of the rows of each fit: the holdout's targets reach a fitted step (D92; 4.1). | `test_guard_models.py::test_m102_every_network_fit_standardises_on_its_own_rows`, `::test_m102_the_final_fit_is_handed_the_training_target_on_its_own_statistics` |
| M103 | `not_converged` names every configuration of a family that has a cap, whether or not its fits reached it (D92; 2.5). | `test_guard_models.py::test_m103_only_the_configurations_that_reached_the_cap_are_named`, `::test_m103_no_warning_where_no_fit_reached_the_cap` |
| M104 | scikit-learn's `ConvergenceWarning` still reaches the caller's Python `warnings` (D92; 2.5). | `test_guard_models.py::test_m104_no_convergence_warning_reaches_the_caller`, `::test_m104_a_caller_who_turns_the_warning_into_an_error_gets_the_same_run` |
| M105 | `default_family_left_out` is raised whenever `models` is passed, also when every default family is named (D92; 2.5). | `test_guard_models.py::test_m105_no_warning_when_every_default_family_is_named`, `::test_m105_no_warning_for_a_superset_under_full` |
| M106 | A bare text is read as a list: `models="linear"` is accepted (D92; 2.1). | `test_guard_models.py::test_m106_a_bare_text_is_refused`, `::test_m106_a_bare_text_is_refused_before_loading` |
| M107 | `max_iter=True` is accepted as 1 (D92; 2.1). | `test_guard_models.py::test_m107_true_is_not_a_cap`, `::test_m107_true_is_refused_before_loading` |
| M108 | Under the seam the caller's `models` still decides: the seam's families are replaced by the built-in ones it names (D92; 2.6). | `test_guard_models.py::test_m108_under_the_seam_its_families_run_whatever_models_holds`, `::test_m108_a_seam_family_named_like_a_built_in_one_does_not_filter_the_others` |
| M109 | The network keeps the weights of its last pass, not of the pass with the lowest inner loss (D93; 4.1). | `test_guard_models.py::test_m109_the_scored_predictions_are_those_of_the_best_pass`, `::test_m109_every_fit_scores_with_the_weights_of_its_best_pass` |
| M110 | The inner tenth is not held out: every row of the fit is handed to each pass, and the tenth is scored after it was trained on (D93; 4.1). | `test_guard_models.py::test_m110_every_pass_is_handed_nine_tenths_of_the_fit`, `::test_m110_the_inner_rows_are_never_trained_on` |
| M111 | In a classification the inner tenth is drawn without regard to class: no `stratify` (D93; 4.1). | `test_guard_models.py::test_m111_the_inner_tenth_is_stratified`, `::test_m111_three_classes_keep_their_counts_in_the_inner_tenth` |
| M112 | `not_converged` is never raised for the network: only scikit-learn's own warning is read, and the loop raises none (D93; 2.5). | `test_guard_models.py::test_m112_the_network_reaching_the_cap_is_named`, `::test_m112_a_regression_network_at_a_cap_of_3_is_named` |
| M113 | Linear algebra is given no limit on its threads (D17, D99). | `test_profile_threads.py::test_the_first_call_of_a_process_is_held_like_the_next`, two tasks |

| M114 | A family's settings are laid out in the order the caller's mapping has its parameters, not in the fixed order: the table, `input.params` and the tie-break follow the caller's order (D108; 2.8). | `test_params_argument.py::test_f58_every_combination_runs_and_nothing_else`, `::test_input_params_is_in_the_fixed_order_and_in_the_file` |
| M115 | A parameter the family does not have is dropped in silence, where it is an `InputError` (D110; 2.8). | `test_params_argument.py::test_a_parameter_the_family_does_not_have_is_named_with_those_it_has`, `test_params_cli.py::test_what_no_family_takes_is_the_functions_own_error` |
| M116 | A value is handed to the estimator as it was given, whatever it is: a value the parameter does not take fails its configurations in place of stopping the call (D110; 2.8). | `test_params_argument.py::test_a_value_the_parameter_does_not_take_is_refused_before_anything_is_loaded`, `::test_one_wrong_value_among_right_ones_is_refused` |
| M117 | `folds` takes 1 and `True`, and runs two folds (D111; 2.1). | `test_folds.py::test_another_number_of_folds_is_refused_before_anything_is_loaded`, `test_params_cli.py::test_what_no_family_takes_is_the_functions_own_error` |
| M118 | The leak screen reads the caller's folds, not its own five: a column's verdict depends on their number (D111; steps 7 and 8). | `test_folds.py::test_f62_the_leak_screen_reads_its_own_five_folds`, under each scheme |
| M119 | A parameter the family has only in the other task is dropped in silence once the task is decided (D110; 2.8). | `test_params_argument.py::test_a_parameter_of_the_other_task_stops_the_run_once_the_task_is_known`, `::test_a_declared_task_refuses_before_anything_is_loaded` |
| M120 | The lasso reads the target of a regression as it is: what `alpha` means depends on the unit the target is written in (D109; 4.1.2). | `test_lasso.py::test_m120_what_alpha_means_does_not_depend_on_the_targets_unit`, `::test_the_scored_predictions_are_those_of_scikit_learns_own_fit` |
| M121 | The svm's target is standardised with the mean and deviation of every usable row, not of the rows of each fit: the holdout's targets reach a fitted step (D109; 4.1.3). | `test_svm.py::test_m121_the_target_is_put_on_the_spread_of_the_rows_of_each_fit`, `::test_f65_the_scored_predictions_are_those_of_scikit_learns_own_fit` |
| M122 | The svm's draw of its rows takes no notice of the class: a rare class can be all but left out of a fit (D109; 4.1.3). | `test_svm.py::test_f66_a_fit_of_more_than_max_rows_uses_so_many_drawn_and_the_run_says_so`, two shares |
| M123 | The svm keeps the first `max_rows` rows of a fit, not a draw (D109; 4.1.3). | `test_svm.py::test_m122_m123_the_draw_is_random_from_the_seed_and_a_regressions_too`, and the test above |
| M124 | Two classes' svm scores go through a logistic: where they are large it runs into 0 and 1, and rows the machine tells apart become ties (D109; 4.1.3). | `test_svm.py::test_m124_rows_the_machine_tells_apart_are_never_tied`, `::test_f65_the_scored_predictions_are_those_of_scikit_learns_own_fit` |
| M125 | A value given twice for one parameter runs twice (D108; 2.8). | `test_params_argument.py::test_the_ways_to_give_values_and_each_runs_once` |
| M126 | Of more than a thousand settings the first thousand run, in silence (D110; 2.8). | `test_params_argument.py::test_at_most_two_hundred_values_and_a_thousand_settings` |
| M127 | The lasso keeps an iteration cap of 1,000, whatever `max_iter` is (D109; 2.1). | `test_lasso.py::test_m127_the_runs_cap_is_its_cap_and_a_fit_that_stops_at_it_is_named`, both tasks |
| M128 | `input.params` holds what the caller passed, a range as it was written, and not the values that ran (D110; 5.2). | `test_params_argument.py::test_f60_a_range_holds_its_ends_and_exact_decimals`, `::test_input_params_is_in_the_fixed_order_and_in_the_file` |
| M129 | On the command line a parameter given twice keeps the last of the two, where it is refused (D110; 2.2). | `test_params_cli.py::test_m129_a_parameter_given_twice_is_refused` |
| M130 | A line with no penalty (`linear.alpha` 0) is fitted by `Ridge`: where a category's columns add up to the constant its weights are not determined, and can be 1e14 (4.1). | `test_params_reach.py::test_m130_a_line_with_no_penalty_is_the_least_squares_of_the_smallest_weights` |

M114 to M130 were added with the fifteenth pass (D108 to D112): settings laid
out, counted or recorded wrongly (M114, M125, M126, M128); an argument that is
not refused (M115, M116, M117, M119, M129); the folds in a place they may not
reach (M118); each step of the two new families done wrongly (M120 to
M124, M127); and a value that is taken and must not be handed on as it is
(M130). They have no file of guards of their own: each fails tests of the
pass's files, named beside it, and so does each of F58 to F67
(`plan/test-plan.md`).

M99 to M108 were added with the twelfth pass (D92), each the plausible
half-built form of one part of it: an order that follows the caller (M99);
an argument that is not refused (M100, M106, M107); a cap that is recorded
and not handed on (M101); statistics taken from rows a fit must not see
(M102); a warning raised too often (M103, M105) or left where it was
(M104); and a seam that no longer decides which families run (M108). M109
to M112 were added with the review of the pass (D93), each one step of the
network's loop done wrongly: the pass kept, the rows held out, how they are
drawn, and the count that names a fit at the cap. Each
has two guard tests in `tests/test_guard_models.py`, and the gate forms F50
to F57 each fail a test named for them in the pass's other files
(`plan/test-plan.md`).

M82 to M93 were added with the eleventh pass (D90), and M94 to M98 with its
review (D91): the sets of `"group"` still formed with a column the caller
excluded (M94); the bypass warning raised too often (M95) or on a count
that forgets the target (M98), beside the gate form F49, the warning never
raised, which fails
`test_roles_copies.py::test_f49_a_column_forced_in_lets_the_run_finish_and_the_bypass_is_named`;
the date warning silenced (M96); and a record that is not plain text (M97).
Of M82 to M93: each is the plausible
half-built form of one part of the override: a record that follows the
caller's order (M82) or forgets what the tool saw (M83); a warning missing
(M84) or raised too often (M92); a refusal that is not made (M85), is made
too early (M86), or an argument that is not refused (M87, M93); the command
line's cut (M88); and three places where a role is honoured in the record
and not in the step that reads it (M89, M90, M91). Each has two guard tests,
by two routes. The first six gate forms each fail tests of the pass's own
files too: F43 `test_roles_step5.py::test_f43_a_column_the_caller_excluded_reaches_no_model`,
F44 `test_roles_screen.py::test_f44_a_kept_leak_keeps_the_screens_verdict`,
F45 `test_roles_screen.py::test_f45_the_screen_reads_the_other_columns`,
F46 `test_roles_step5.py::test_f46_codes_forced_in_are_numeric_features`,
F47 `test_roles_step5.py::test_f47_a_date_column_in_text_forced_in_stops`,
F48 `test_roles_argument.py::test_f48_a_key_that_is_no_column_stops_and_writes_nothing`.

M40 to M51 were added with the eighth pass (D73, D74, D76). Each is the
plausible half-built form of one new rule: the right timestamp and the wrong
value from it (M40); a line that is not robust (M41); rows left out of the
sums and still fitted on (M42); a reading with one of its two conditions
(M43), or with more force than it was given (M44, M48); a statement made for
one configuration only (M45); the right idea on the wrong scale (M46); a
second reader for one task and not the other (M47); the old order left in
place (M49); the new clause as strict as the old one (M50); and a text that
is not true of the run (M51). The six gate forms of this pass each fail tests
of the same files: F23 `test_repeated_stamps.py`, F24 `test_screen_line.py`,
F25 `test_screen_set_aside.py`, F26 `test_largest_row.py`, F27
`test_id_dense.py`, F28 `test_no_choice.py`. The tests of this pass are
written by its tests stage, and the mutation check then proves each row of
the table: until it has, the names for M48 to M50 are those the plan gives.

M52 to M69 were added with the ninth pass (D77, D78, D80). Each is the
plausible half-built form of one new rule: a stream that is not the
statement's own (M52); a statement for a column that never reached a model
(M53); a list with no floor (M54), the wrong order among ties (M55), the
floor as first proposed (M67) or with no stand-in (M68); copies found by
their values (M56) or not up to sign (M69); the warning for one task only
(M57); an unseen level scored as CP10 first worded it (M58), a reading on too
few rows (M59), "few" counted over the wrong rows (M60) and a message that
leaves out its advice (M61); the order reading by the form measured and not
adopted (M62); rule 2 with half of its repair (M63); the cut-off on the wrong
side (M64); a summary that says nothing of an empty list (M65); and a run
that stops where it must go on (M66). The seven gate forms of this pass each
fail tests of the same files: F29 and F31 `test_rests_on.py`, F30
`test_near_perfect.py`, F32 `test_screen_levels.py`, F33 `test_order_ties.py`,
F34 `test_screen_marked.py`, F35 `test_large_holdout.py`. The tests of this
pass are written by its tests stage, and the mutation check then proves each
row of the table, the names being those the plan gives (each was proved on a
prototype of the test in the harness session).

M70 to M81 were added with the tenth pass (D85, D88). Each is the plausible
half-built form of one rule written for two classes and extended to more: a
tie rule left as the binary one read it (M70); a loop over the first two
classes (M71, M75, M81); a reader left at its binary form (M72) or left out
(M73); a resample or a fold scored over the classes it holds (M74, M76); a
shape not checked (M77); the classes in the order they come (M78); a line of
the summary left out (M79); and a warning that names the wrong class (M80).
The seven gate forms of this pass must each fail tests of the new files
(`tests/test_multiclass_*.py`); which ones, as the mutation check finds them:

- F36: eleven tests, among them the recomputation of
  `test_multiclass_output.py` and `test_guard_review9.py`'s test of the
  unweighted mean;
- F37: ten, among them `test_guard_review9.py`'s test of the class order of
  the columns;
- F38: five, in `test_multiclass_pipeline.py` and `test_guard_review9.py`;
- F39: three, the class warning's tests in `test_multiclass_screen.py` and
  `test_guard_review9.py`;
- F40: two, the test of rule 1 in `test_multiclass_screen.py` and its second
  route in `test_guard_review9.py`;
- F41: eight, among them the `class_missing` tests of
  `test_multiclass_pipeline.py`;
- F42: thirty-nine, every test that reads the `p_i` columns.

(`docs/measurements/CP11/reports/mutation_new_variants.txt` has each list,
and the tests each of M70 to M81 fails.)

A fault that one test holds has a
second, by another route, in `test_guard_review9.py`. The tests of this pass
are written by its tests stage, and the mutation check then proves each row of
the table, the names being those the contract of the pass fixed in advance.


M31 to M39 were added with the seventh pass (D69 to D72). M31 to M37 are the
plausible half-built form of one new rule each: the right idea on the wrong
count (M31), a date in one role and not in the other (M32), the old threshold
left in place (M33), advice that is not true (M34), the decision as it was
first worded (M35), and a text as built (M36, M37). M38 and M39 are guards:
the application already writes one record for each fold and already counts
such rows, the reference did neither, and no test held either reading until
D72 pinned the application's. The three gate forms of this pass are caught by
`test_group_after_leak.py::test_a_copy_of_the_target_under_group_stops_the_run`
(F12b), `test_date_sentinels.py::test_a_column_of_dates_with_a_value_that_is_no_date_is_still_a_date_column`
(F14b) and `test_fast_cap_groups.py::test_an_entity_larger_than_the_cap_stops_the_fast_profile`
(F15); F16 to F22 by tests that existed already (13, 3, 13, 25, 4, 12 and 1
of them).

**A second test for the thin spots (D71; `docs/BACKLOG.md`).** Eleven
variants were each held by one test: M1, M5, M6, M8, M10, M11, M12, M17, M21,
M23 and M28. Each now has a second, by another route, in
`test_guard_review6.py`, all green against the application as it stood. M13
needs none: the perturbation battery fails 25 of its runs on it, the gate's
`messy` as it is and 24 of its pairs (8.2; `docs/measurements/CP8/battery/`).
`test_guard_review6.py` also holds one guard with no variant behind it: a
date beyond the nanosecond range in one cell of an ordinary time column is
`time_column_invalid`. The reference ended the process there until this pass
(section 9), which no copy of it can be made to do on purpose, so the test
guards the application alone.

M6 and M7 were added with the third pass (D44, D46), for two guards that pass
against the application as it stood and must go on passing. The forms F6b,
F6c, F6d, F7b, F7c, F7d, F8b, F12b and F14b above, and F9 to F28, are run
through the suite in the same way, and each must fail at least one test: 132
variants in all, the 51 of the gate and M1 to M81 (113, the 44 and M1 to M69,
before the tenth pass; D88).

M23 to M30 were added with the sixth pass (D62 to D66). M23 and M30 are
guards: the application as it stood already has the cut-off at 0.5 and already
counts a copy with its target, and no test held either. M23's guard holds the
cut-off from both sides, with one panel on which the two usual estimators of
the autocorrelation give about 0.55 and one on which they give about 0.45
(step 11). The others are the plausible half-built form of one new rule:
asked for and not in full (M24), the set right and the count left as it was
(M25), the draw right and the return forgotten (M26), one of two warnings
(M27), a date in one role and not in the other (M28), and two rules in the
wrong order (M29).

M14 to M22 were added with the fifth pass (D57, D58). M20 is a guard: the
application already counts those cells, and the reference did not. The others
are faults in behaviour the application does not have yet, each the plausible
half-built form of one new rule: said and not done (M15, M17, M21, M22), done
for the baseline and forgotten in the screen (M16), or the old behaviour left
in place (M14, M18, M19). M21 is caught by effect, as M4 is: with 40 holdout
entities of ten rows that are each wholly right or wholly wrong, the interval
on ROC AUC is 0.25 to 0.35 wide when whole entities are resampled and 0.08 to
0.10 wide when single rows are (the reference, 20 seeds), and the test asks
for one wider than 0.18.

M8 to M13 were added with the fourth pass (D52). The third review planted
each of these six faults in a copy of the application and found that all 411
tests still passed; the gate caught two of them (M12 and M13) and nothing
caught the other four. The application has none of them. Each now has a guard
that passes today and fails on its variant:

- **M8.** The percentiles are pinned (step 12) and how the resamples are drawn
  is not, so no single run can tell 2.5 and 97.5 from 5 and 95. The guard runs
  the same fixed predictions, supplied through the seam, under 60 seeds, and
  compares the mean of each end of the interval with the 2.5th and 97.5th
  percentiles of a bootstrap of its own with many more resamples, in units of
  that bootstrap's standard deviation. Measured on the reference: +0.03 at the
  lower end and −0.04 at the upper; with the fault, +0.26 and −0.35. The
  guard allows 0.18.
- **M10.** Which 2,000 rows are kept is not pinned either, only that they are
  a sample from the seed. The guard asks for what no head of the file can
  give: a holdout row beyond position 2,000, and a different sample from a
  different seed.
- **M9, M11, M12, M13** are exact: a lagged column that must stay a feature
  with no `suspected_leak`; `cv_std` against the sample deviation of
  `fold_scores` by hand; a constant prediction, whose every resample scores
  exactly 0.5, so that the interval is 0.5 to 0.5; and `n_imputed` on a table
  whose missing cells sit partly in rows with no target.

The gate goes on catching the large forms; the fake goes on catching, exactly,
a model or a seam-supplied step that is handed a row it must not see.

### 8.2 The judge's other tools (D56, D71, D72, D73, D74, D76, D77, D78, D80, D81, D85, D88, D90, D92)

The last four reviews each found a fault by changing one cell or adding one
column to a table on which the gate already proved the right conclusion, or
by trying a table nobody had written a test for. Two tools make that method
permanent. **Neither is part of the gate,** so neither runs on each edit and
neither is multiplied by the self-test; each is a script of the judge with a
command of its own, the gate's exit codes (0, 1, and 3 for a fault of the
tool or the machine), and its files under `verify/artifacts/`. Neither is
application code, and the application never mentions either.

**The perturbation battery, `verify/battery.py <package folder>` (D71).** For
every fast command-line run of the gate, whose right conclusion is known, it
applies each of a fixed list of small changes to the table and asserts that
the conclusion still holds, judged by the gate's own arithmetic:

- the changes: one cell of a date, time, number or target column set to a
  sentinel (`99991231`, `0`, `20240230`; `9999-12-31`, `1900-01-01`; −999,
  999999, 1e308; the largest double), two such cells, and one placed in the
  latest row or in an early one; a column added that copies the target:
  two-valued, distinct in every row, exact, rescaled, negated, with five
  cells that differ, with one cell of 999999, beside a sentinel in the
  target, with 2% of its cells altered, as a curve of the target, and with
  noise of 1% and of 5% of the target's spread; a constant, an identifier
  (whole numbers, with gaps, in steps of 7, as text), a second date and a
  noise column added; the rows shuffled, alone and with a row repeated, with
  rows deleted, and with the identifier written as floats; the table sorted
  by a whole-number measure; one row repeated, 1% and 10% of the rows
  repeated, a row repeated with another target, a timestamp shared by two
  rows, a gap of 2; entities merged into one large one; a blank line added;
  one cell emptied in a feature, the entity column, the time column and the
  target; a feature, the target and a role column renamed; the target moved
  to the first column; the two classes respelt, in the same order and
  flipped; white space round cells; whole numbers written as floats; and
  each other value of `--duplicates` where the run is about repeated rows.
  Since the ninth pass (D77 point 8) also: a column of noise rounded to one
  decimal place, and one of whole numbers from 1 to 40; the target as a
  code, as text and as numbers (a regression's target cut into bands with
  labels in random order; for a classification a code of 40 levels each of
  which holds one class); two columns that give the target only together; a
  copy of the target with five cells moved by 1, 20 and 1,000 times the
  target's spread, by a factor of 1.5, and to another row's value; an
  existing numeric feature put into 40 and into 10 bands; and a numeric
  feature written twice. Until then every numeric column of the gate and the
  battery was continuous, every altered-cell pair used one size of change,
  and no pair added two columns at once. Since the tenth pass (D85 point 3,
  D88): the five runs of the pass are among the runs, with their conclusions
  (the bands of `signal_multi` and `noise_multi`, the stops of `rare_class`
  and `late_class`, the roles of `leak_multi` and its class warning); the
  battery reads `predictions.csv` in its multiclass form and recomputes the
  headline from it; the changes that need exactly two classes (the two
  classes respelt, in the same order and flipped, among them) leave a target
  of three or more classes out, with a stated reason; and one change is new,
  `target_respelt_multi`, which respells the classes of a multiclass target
  so that their sorted order changes, and claims the run's band and the same
  set of classes. Nothing is added to the stated limits or to the open list;
- what must hold, for each pair of a run and a change, is one of: the same
  stop with the same code; headline, rows, chosen configuration and
  predictions equal to the unperturbed run of the same build, where the
  change cannot move a number (a column that reaches no model, a name); the
  run's band; or a structural count made by the judge. A pair that makes no
  sense is left out, and the tool lists it with the reason;
- **the claim for one extreme cell (D74 point 3):** skill is inside the run's
  band; or the result names the row or the value, and the same call on the
  table without the named rows is inside the band. A row is named by a
  largest-row share above 0.5 in `headline`, `cv` or a record of `models`; a
  value by an `extreme_value` warning, which names every row that holds it.
  The judge makes the second call itself;
- **under time order, what must at least be warned about (D74 point 2, D76
  points 1 and 2):** a copy of the target with 2% of its cells altered, a
  curve of the target, and a copy with noise of 1% of the target's spread
  are each excluded as a suspected leak or named by a `strong_single_column`
  warning. A copy with noise of 5% is asserted in the same way, fails, and
  is a stated limit;
- **a carrier of the target (D77 point 9, D78 point 2, D80 point 2, D81).** A
  pair that plants one (a coded copy, two columns that give the target only
  together, a copy with cells changed, and the copies above) holds when a
  planted column ends in one of four outcomes: it is excluded as a suspected
  leak; a `strong_single_column` warning names it; the headline skill is 0.98
  or more and the `near_perfect_headline` warning names it; or
  `headline.rests_on` names it. Of two planted columns, either one named
  counts. Where none of the four holds, the pair holds when its headline
  skill is **no more than the unperturbed run's `headline.rests_on_floor`
  above the unperturbed run's headline skill** (D81): `within` that floor of
  it, either way, or `lowered` by more. The yardstick is the unperturbed
  run's, so a carrier cannot excuse itself by widening the interval it is
  measured against, and only a rise fails, since the claim is there to catch
  an inflated headline. The tool prints the count of each of the six
  outcomes, and of the pairs that end in none. A pair whose headline skill
  has no value is a stated limit (D36, below);
- a column of noise with repeated values: no new warning, and the run's
  conclusion; a feature put into bands: the conclusion holds; a feature
  written twice: the two share one fall (step 12a);
- on every run that finishes, the reconciliation rules of 5.3, the statement
  of step 12a among them (rules 17 to 21) and, with three or more classes,
  the class scores and the headline recomputed from the `p_i` columns (rules
  22 and 23), and the largest row's share of the squared error as the judge
  counts it from `predictions.csv`.

**The generated-table test, `verify/generated_tables.py <package folder>`
(D56).** A generator makes table number *i* from a seed alone: the kinds of
column of step 5, missing values, sizes from under 100 rows to past the fast
cap, both tasks, the four combinations of the two statements and a statement
left unsaid, each value of `duplicates`, gaps, entities of every shape, both
profiles, a DataFrame or a CSV file. Each table is run through the package
and through the reference with the same arguments, and the two outcomes must
agree: the same named error, or the same output apart from what section 11
leaves open. Everything the table and the arguments alone decide is compared
exactly; under time order, where the rows of every fit and their order are
determined (D74 point 4), so are the folds, the baselines, the scores, the
chosen configuration and the predictions, within 1e-9, for every family,
forests among them; what depends on which rows a random or grouped split
took is held to the pinned properties on each side alone (5.3). Since the
eighth pass those properties include: an exact copy of the target is
excluded by the leak screen under every scheme, where its single-column
skill has a value (D36); the largest row's share on the holdout recomputed
from `predictions.csv`, its null pattern, and one `largest_row_dominates`
record for each statement above one half; `selection_not_made` exactly when
step 9 says, and then the first fitted configuration chosen; both baselines
under time order with no entity column, recomputed from the source; and the
generator's whole-number identifier `id_like` by rule 8b. Since the ninth
pass the properties include the statement of step 12a, on each side alone
(5.3, rules 17 to 21), and an exact copy of a feature sharing its fall: the
shuffled numbers themselves are not compared between the sides, since which
permutations are drawn is open (11). **Agreement proves neither side right;
a disagreement is a finding.** The default is 1,000 tables from seed
20261122 and 200 tables of the ninth pass's series: tables numbered from
1,000,000 up are the same recipe with columns of that pass's kinds drawn
from a stream of their own (noise with repeated values, the target as a code,
two columns that give the target only together, an exact copy of a feature,
a feature put into 10 or 40 bands), so that no table below 1,000,000 moves.

**Since the tenth pass (D85, D88)** the generated tables run targets of three
or more classes on both sides. The existing tables of a three-class target
(`three_classes`) now run:
under `task="auto"` a target that is not numeric is a classification by the
rule, and declared regression on it still ends in `task_unsupported`; a
numeric target of 3 to 20 values under `auto` still ends in `task_ambiguous`,
and under declared classification it now runs or stops at the class floor.
The lists of broken rules and of what is compared exactly, the errors of the
split (which gain `class_missing`), the header of `predictions.csv` and the
recomputed headline follow the multiclass form. A series of the tenth pass,
numbered from 2,000,000 (`--tenth N`, 100 by default), replaces the target of
the base recipe by one of 3 to 6 classes with signal, as text, as whole
numbers declared a classification, and as a category, drawn from streams of
its own, so that no table below 2,000,000 moves.

**Since the eleventh pass (D90)** both tools know the caller's override.

*The battery.* A gate run's `--role` arguments are carried by every change:
a change that renames a column gives its role to the new name. Six of the
pass's runs join with their conclusions, none a band: `roles_excluded` (`f1`
is `excluded_by_caller`, and `input.roles` says so), `roles_leak_kept`
(`copy_a` a feature with `leak_rule` `predicts_target` and exactly one
`leak_screen_overridden` warning, `copy_b` excluded as a suspected leak),
`roles_codes_in` (`batch` and `row_id` numeric features with one
`role_overridden` each, `batch` with its `date_column_undeclared` warning,
whose message does not hold the word `excluded`, and `opened` still
`datetime`), the two stops `roles_refused` and `roles_unknown`, and
`roles_dup_forced`, which finishes with its `copies_rule_bypassed` warning
naming `'row_id'` (D91). On that last run the four changes that add a
feature drawn afresh in every row are left out, with the reason stated:
the two writings of a row then differ in a column that is not overruled,
neither count meets the rule and no warning is due, which is the limit of
D60, stated already on `dup_noise`. `roles_dropped` is left out, with the
reason stated in the tool: what it shows is that it equals `roles_excluded`,
a comparison of two runs that no change to one table bears on. On every
finished run of every pair the battery also holds the bypass warning to its
own two counts (D91): none under a time column, none unless some feature is
overruled and some is not, and otherwise exactly one, with the second count
and the columns' names in its message, when the conditions of step 5 hold,
and none when they do not. Three changes are new, and are tried on every
run:

- `noise_forced_out` adds a column of fresh noise and names it `"excluded"`
  in `roles`: the column is `excluded`, `excluded_by_caller`, and the run
  claims what `constant_added` claims, the same headline, row counts, chosen
  configuration and predictions as the unperturbed run, or the same stop;
- `feature_named_feature` names `"feature"` the first column that the
  unperturbed run has as a feature with a null `leak_rule`: `profile.json`
  is that of the unperturbed run apart from `input.roles`, `input.source`
  and `meta.timing`, `predictions.csv` is its bytes, and no
  `role_overridden` or `leak_screen_overridden` warning names the column;
- `identifier_forced_in` (D91) adds a column that counts 1 to *n* in file
  order and names it `"feature"`: the column is a numeric feature with
  exactly one `role_overridden` warning holding `id_like`, and the run
  claims what `noise_added` claims (its band or its structural conclusion,
  or the same stop). Where the unperturbed run stops for copies, on
  `dup_noise` and on `few_valued_leak`, the pair finishes with exactly one
  `copies_rule_bypassed` warning naming the added column, and is **a stated
  limit (D91)**: the gate's conclusion for such a table, that recall is not
  scored, fails there by the owner's ruling, and only that claim may fail;
  the warning and the feature must still be as stated, or the pair fails
  the tool.

So the battery holds, on every table it knows, that naming a column does
nothing where there is nothing to overrule, and that a column the caller
excluded is to the run a column that is not there, and that an identifier
forced in hides copies only with the warning beside it. It grows from 1,725
tool runs to 2,098 (48 runs and 2,050 pairs; 2,126 left out with a reason).
The stated limits grow from seven pairs to nine, the two of D91; nothing is
added to the open list.

*The generated tables.* A series of the eleventh pass, numbered from
3,000,000 (`--eleventh N`, 100 by default), so that no table below
3,000,000 moves: the base recipe, with columns added from streams of their
own (dates written `YYYYMMDD` as whole numbers, floats or text, with and
without a sentinel; a whole-number identifier in file order, shuffled, with
gaps or with repeats; a text identifier; a constant; dates as ISO text;
numbers with separators; free text; an empty column; noise; an exact copy of
the target), and a `roles` of one to three keys drawn from the seed, each
aimed at one branch of the override: a feature forced out; a column the
rules exclude anyway named `"excluded"`; a column forced in against rule 2a
or 8b; a text identifier; another refusal; a leak kept; a feature named
`"feature"`; a key that is no column; the target, the time column or the
entity column as a key. A key that stops the run is drawn alone, so that it
does not hide the others. For D91, about two in five of the series' tables
without a time column have every row written twice beside one column that
tells the two writings apart, an identifier that counts in file order or a
date number drawn for each row, forced in, with `duplicates` drawn from
`error`, `keep` and `group`; and one column kind is a float identifier that
holds an infinite and a too-large cell (the reference warned about it
wrongly until this pass: `docs/BACKLOG.md`). Both sides get the same arguments. `input.roles`
is compared exactly, key order included; `role_overridden` is decided by the
table alone and is compared exactly; whether a kept column carries a
`leak_rule` outside time order depends on which rows the split took, and is
listed, not compared. Each side is also held, alone, to the reconciliation
of 5.3, rules 24 and 25, to one `date_column_undeclared` warning on a
date-number column forced in under `time_col=False`, to the judge's own
count of step 8a over every feature, and to the bypass warning being there
exactly when the judge's two counts say the conditions of step 5 hold
(wherever there is no time column and every usable row is split; under the
fast profile's cap, only that there is at most one). The default was 1,400 tables: the 1,000, 200 of the
ninth pass's series, 100 of the tenth's and 100 of the eleventh's.

**Since the twelfth pass (D92)** both tools know the model list and the cap.

*The battery.* A gate run's `--models` and `--max-iter` are carried by every
change, as `--role` is. The three fast runs of the pass join it with their
conclusions: `models_only_linear` (`linear-0` alone, `input.models`
`["linear"]`, one `default_family_left_out` naming `tree`, no
`not_converged`), `models_cap_one` (`input.max_iter` 1, one `not_converged`
naming `linear-0` alone) and `models_fast_network` (the stop). The five
full-profile network runs are left out, with the reason: the battery takes
the fast runs of the gate. Three changes are new, tried on every run where
they apply:

- `default_set_named` passes `--models tree,linear`, the fast profile's
  default set in another order. Claim: the same files as the unperturbed
  run, `predictions.csv` byte for byte and `profile.json` apart from
  `meta.timing` and the table's path, and no `default_family_left_out`;
  where the run stops, the same stop.
- `cap_stated` passes `--max-iter 1000`. The same claim.
- `one_family_left_out` passes `--models linear`. Where the unperturbed run
  stops, the same stop. Otherwise the run finishes, or stops with
  `all_models_failed` or `non_finite_score`; the models table holds
  `linear-0` alone; exactly one `default_family_left_out` names `tree`; and
  what no model decides has not moved: `input` but for `models`, `task`,
  `rows`, `validation`, `baselines`, every column's role, kind, reason,
  leak rule and counts, the baseline of the headline, the holdout rows and
  `y_true` of `predictions.csv`, and every warning but those a model's
  numbers decide. **It claims nothing about skill:** no band was measured
  for the linear model alone.

Each is left out, with the reason, on a run that already passes that
argument. On every finished run of every pair the battery also holds the
rules 26 and 27 of 5.3 by its own reading of the output. That takes the
battery from 2,098 tool runs to 2,354 (51 runs and 2,303 pairs; 2,287 left
out with a reason). The stated limits stay at nine pairs, and nothing is
open.

*The generated tables.* A series of the twelfth pass, numbered from
4,000,000 (`--twelfth N`, 100 by default), so that no table below 4,000,000
moves: the eleventh series' recipe for the table and its `roles`, about a
quarter of the tables with a target of 3 to 6 classes, and a `models` and a
`max_iter` drawn from a stream of their own and aimed at each branch: neither
argument; a valid `models` (a subset of the profile's families in a shuffled
order, sometimes with a repeated name, as a list, a tuple, a set or a
frozenset, the network among them under the full profile more often than
not); an invalid one (empty, a bare text, an unknown name, a wrong case, an
item that is not text, `forest`, `boosting` or `network` under the fast
profile); a valid `max_iter` (1, 2, 5, 50, 1000, a numpy integer); an
invalid one (0, −3, `True`, 2.0, `"10"`); and both together. The full
profile is drawn only on tables of at most 400 rows, so that the network
stays quick. Compared exactly: `input.models`, `input.max_iter`, the models
table in order, and `default_family_left_out`. **`not_converged` is compared
exactly under time order,** where the rows of every fit are the same on both
sides: its count and the set of configurations it names. Under a random or
grouped split a difference in either is listed and not compared, since each
side fitted on the rows its own split took (11, "which rows land where").
On each side alone the tool holds that an invalid call is an `input_error`
and never a result, that the table is the call's families in the fixed
order, and the two warnings' rules. The default was then 1,500 tables: the
1,000, 200 of the ninth pass's series and 100 each of the tenth's, the
eleventh's and the twelfth's.

**The fifteenth pass in both tools (D112).** *The battery.* A run's `--param`
and `--folds` are carried by every change. The five fast runs of the pass
join with their conclusions, structural, no band; its three full-profile runs
are left out, with the reason. Two changes are new, tried on every run where
they apply, and change the call only: `usual_setting_stated` gives the fast
profile's one linear setting by `--param` and the usual five folds by
`--folds`, claiming the files of the unperturbed run but for `input.params`;
and `three_folds` passes `--folds 3`, claiming the same stop on a run that
stops, and on one that finishes that nothing a number of folds does not
decide has moved: `input` but for `folds`, `task`, `rows`, `validation` but
for its folds, `baselines`, every column's record but the three keys the
model decides, the baseline of the headline, the holdout rows and `y_true`,
and every warning but those of the folds and the models. **It claims nothing
about skill:** the choice between two models may fall the other way. On every
finished run of every pair the battery holds rules 28 and 29 of 5.3 by its
own reading. That is 2,644 tool runs (56 runs and 2,588 pairs; 2,564 left out
with a reason). The stated limits stay at nine pairs, and nothing is open.

*The generated tables.* A series numbered from 5,000,000 (`--fifteenth N`, 200
by default), so that no table below moves: the twelfth series' recipe for the
table, with one to three of the seven families, the lasso and the svm more
often than the others, and `params` and `folds` drawn from a stream of their
own and aimed at each branch, right and wrong. Compared exactly:
`input.folds`, `input.params` and the order of its keys, and with them all
that the older series compare: under time order every fold score and every
prediction of every family. Held on each side alone: a wrong `params` or
`folds` is an `input_error`; rules 28, 29 and 30. The default is 1,700
tables. **On 2,200 tables of two seeds the series found three things, two of
them older than the pass.** (1) Under the fast profile, with an entity larger
than the cap and `duplicates="group"`, the reference asked whether the full
profile would stop with the entities alone, and not joined by the rows that
agree as the full profile joins them (step 7), and so sent the caller to a
profile that stops too: the application was right by step 6 and 2.4, and the
reference is corrected. (2) Where the caller had excluded every column and
passed `duplicates="group"`, the application said `no_features` and the
reference `too_few_groups`, all rows agreeing in every one of no columns:
the spec was silent, 2.4 now says the first, and the reference follows. (3)
With `linear.alpha` 0 and a category in the table the two builds gave
different numbers, and neither could be trusted: 4.1 says what a line with no
penalty is (M130). With those put right, every table agrees (10.15).

**Three outcome classes, and a fixed list for two of them (D73).** Each tool
reports every pair, or table, in one of three outcome classes (not to be
confused with the classes of a target) and prints the count of each:

- **holds** (the battery) or **agrees** (the generated tables);
- **stated limit:** a known failure that a decision has accepted, with that
  decision's number;
- **open:** a known failure that is not accepted and is owned by a pass.
  **Nothing is open since the eighth pass (D73, D74):** both lists of this
  outcome are empty. The outcome is kept, and its count, 0, is still printed.

The lists are fixed in the judge, by run and change, or by finding, and
change only by a decision. **A failure that is on no list fails the tool.**
**A pair that asserts an outcome known to be wrong is never counted as
holding (D76 point 6):** each stated limit is asserted as this spec intends
the run to come out, fails, and is counted as a stated limit. A listed pair
that holds is counted as holding and named, so that a build which mends one
shows.

| Tool | Stated limits | Open |
|---|---|---|
| battery | the four kinds of D76 point 6, six pairs, and one pair of D36 (D80 point 2, D81), and nothing else. `dup_noise:noise_added` (D60: a copy of a row that differs by an added column is not a copy). `int_stamps:missing_cell_date` (D55: a whole-number time column of a CSV with an empty cell loads as floats, already rounded). `messy:sorted_by_measure` (D31: a distinct whole-number measure in a table sorted by it is called id-like). `copy_noise_5pct` on `random_walk`, `int_stamps` and `panel` (D76 point 2: under time order a copy of the target with noise above 1% of the target's spread). `flat_tail:two_columns_together` (D36: the headline skill has no value, so nothing can be said of what a carrier does to it, and no fall is computed) | none |
| generated tables | none | none |

**What became of the open list of D73.** The first run listed 28 pairs of
the battery and two findings of the generated tables as open, and owned by
pass 8. Each now holds, by a rule of this spec: one repeated row under time
order, by the previous value at repeated timestamps (step 11); an exact
rescaled copy of a regression target, by the second readers of the leak
screen (step 8); one extreme cell, by the rows the screen sets aside and
leaves unscored (step 8) and by the two statements of step 11, under the
claim above; the identifier that became a feature, by the second clause of
rule 8b (step 5); the folds beside a dominant entity, by the no-choice rule
(step 9); forests under time order, by the pinned order of the rows of a fit
(step 9). 10.10 has the numbers.

**Who runs them, and when (D72).** A builder runs either by its command when
a task says so, and one pair or one table again with `--only`. The loop runs
both once a pass's last task is reached: `tests/test_judge_tools.py` runs
each script on the application, so from then on both are part of the full
suite. For the eighth pass that test is loosened under D59 to accept exactly
the failures the plan of the pass lists, which the application as built by
the seventh pass must show, and a strict test that asserts exit code 0 for
both tools is owned by the pass's last task (D74 point 7). **Each pass keeps
that form (D78 point 8):** for the ninth pass the two older files,
`tests/test_judge_tools.py` and `tests/test_judge_tools_pass8.py`, accept
exactly the failures the ninth pass's plan lists, which the application as
built by the eighth pass shows, and the strict test is
`tests/test_judge_tools_pass9.py`, owned by the pass's last task. One test
that is strict for good was rejected: every such file is in the loop's
ratchet, and a strict one fails mid-build and reopens every finished task.
For the tenth pass the strict test is `tests/test_judge_tools_pass10.py`,
owned by the pass's last task. The tenth pass was built in one session, with
the application finished before its tests were, so no list of failures was
written for it: the older files are unchanged and still read the ninth
pass's lists (D88). For the eleventh pass it is
`tests/test_judge_tools_pass11.py`, owned by T89; that pass was built in one
session as well (D90), and for the twelfth
`tests/test_judge_tools_pass12.py`, owned by T94 (D92). All six files ask
for the same run of each tool.
The mutation check leaves all of those files out: its
throwaway projects have no `verify/`, and the tools judge the application
against the reference, not a variant of the reference. The lead runs both by
hand before a review, with the mutation check, and the generated tables at
ten times their default size. **No review is run while either lists
something as open (D73).** Since the eighth pass neither does.

---

## 9. Facts from Phase 0, and the traps found

Measured on this machine on 2026-11-15. A claim here came from a command, not
from what is usually true.

**Stack**, of the owner's machine, where every number of this section was
measured unless it says otherwise. Python 3.12.13 at
`E:\CODE\ml-professor\mlprof_env\Scripts\python.exe`.
pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0,
threadpoolctl 3.8.0, pytest 9.2.0. Threadripper PRO 5975WX, 32 cores, 64
threads, 192 GB. Default pools: OpenMP 64 threads, OpenBLAS 24.

**How `read_csv` loads the shapes that matter.**

| Shape | Loads as | Trap |
|---|---|---|
| target of 0 and 1 | `int64`, two distinct | none |
| the same with blank cells | `float64`: 0.0, 1.0, NaN | still two distinct; a rule by type would call it regression (F5) |
| a whole-number target of 3 to 20 values, with or without blank cells | `int64`, or `float64` with NaN | numeric either way: under `task="auto"` `task_ambiguous`, whatever its type, and the caller declares it (step 4; D88 point 1) |
| integer column with blanks | `float64` | "non-float" tests miss it; judge whole numbers by value |
| numeric with `n/a`, `1,200`, `abc` | text; `n/a` already missing | 37 of 39 parse; the tool never sees `n/a` as text |
| numeric with only `NA`, `null`, `None` | `float64` with NaN | counted as missing, never as coerced |
| ISO dates; day/month/year dates | text | a CSV never yields a datetime type |
| integer ids | `int64`, all distinct | |
| text ids with leading zeros | `int64`, zeros lost | invisible to the tool: limitation 7 |
| constant; entirely blank | `int64`, one distinct; `float64`, all missing | |
| `True` / `False` | `bool` | pandas counts `bool` as numeric |
| `inf` | float infinity | reachable from a CSV |
| duplicate header names | renamed `a`, `a.1` | silent: read the header line yourself |
| blank header | `Unnamed: 3` | |
| a header cell of only spaces | kept as the name `' '`; a second one is renamed `' .1'` | silent, like any duplicate name: such a cell is a name, not a blank (D42) |
| a text cell written ` red` or `red ` | text, with its spaces | pandas keeps them, so `red` and `red ` are two values until the tool strips them (D42) |
| blank lines | skipped | rows are not lines minus one |
| every data row one field longer than the header | the first field of each row becomes the index and the names go to the fields after it. The index is a `RangeIndex` when that field is evenly spaced whole numbers (1, 2, 3; 1, 4, 7; 3, 2, 1) and an `Index` otherwise (1, 4, 9; text; 0.5, 1.0, 1.5; a single row) | silent, with no error and no warning. **The index cannot be used to detect it:** a `RangeIndex` is what a well-formed file gives, and row numbers from 0 give the default index exactly. A leading row number is lost; a trailing extra field puts every name over its neighbour's values |
| a row longer than the first data row | `ParserError` | the first data row is the only long row pandas reads silently; a line of only spaces or tabs before it is skipped like a blank line |
| lines before the header (measured 2026-11-17) | an empty line and a line of only spaces and tabs are skipped. A line of a form feed, a vertical tab, a no-break space, an em space, two quotes or a quoted space is read as a header of one column; a line of only commas as a header of blank names | Python's `str.strip()` calls all of the first four white space, and pandas only spaces and tabs: a loader that strips with the default would take a different line for the header than pandas does |
| a byte that is not valid UTF-8 | `UnicodeDecodeError` from `read_csv`, when it reaches the byte | a loader that reads the header line itself meets a bad byte in the first few kilobytes before pandas does, outside any handler written around `read_csv` |
| a line of a form feed, a no-break space, a vertical tab, an em space, two quotes or a quoted space, before a header of **two** columns (measured 2026-11-20) | a header of one column; the real header and every row after it give their first field to an `Index` and keep one column | with two columns the leading field becomes a plain index, where three give a `MultiIndex`; both implementations stop with `input_error` on all six, as before a header of three (D46) |
| a text cell that holds only spaces or tabs | text, as written (`'  '`), never missing | in the target it looks like a blank and is a missing target (D48); in a feature it is the level of empty text (D42) |
| a text cell written `yes ` | text, with its space | in the target, as in a feature, the white space is not part of the value (D46) |

**Other traps.**

- Text columns have the type `str`, not `object`. `dtype == object` tests are
  wrong on this stack. Copy-on-write is always on: arrays taken from a frame
  can be read-only.
- With the default `low_memory=True`, a numeric column with one text cell in a
  100,000 × 100 file loads as `object` holding both floats and strings, with a
  `DtypeWarning`; in a small file it loads as `str`. `low_memory=False` gives
  `str` at every size. Hence D22.
- pandas' lenient date parser reads `01/12/2023` as 12 January when every value
  is ambiguous, and accepts `1,200`, `May`, `09:30`, `2024Q1` and `1/2` as
  dates. Integers passed to it become nanoseconds since 1970. Hence D18 and
  the fixed list of 4.5.
- `Int64`, `category` and datetime types do not survive a CSV round trip.
- **A squared error overflows long before a value does** (measured 2026-11-20).
  The largest double is about 1.8e308, so the square of anything above about
  1.34e154 is infinite, and what is computed from it is not-a-number. One
  target cell of 1.7976931348623157e308 among values near 20, or the target
  times 1e160, gave the application a null score, a null baseline and a null
  skill with a p-value of 1/201 and no warning; the reference stopped with a
  raw `ValueError` from `json.dumps`. `numpy.mean` and `numpy.std` also
  overflow on the way to an answer that can be held: `numpy.std` of five
  values near 1e160 is infinite. Hence D44.
- **scikit-learn's trees and forests read their input as 32-bit floats** and
  raise `ValueError: Input X contains infinity or a value too large for
  dtype('float32')` on a finite value above 3.4028234663852886e+38 (measured
  2026-11-20). The leak screen's tree reads a column as it is, so such a cell
  in any row a tree is fitted on stopped both implementations with that raw
  error: the application on a single cell of 1e39, the reference on a column
  of them. Where the cell fell only in the holdout the run finished, with a
  linear model's prediction for that row, and a squared error, to match.
  Hence D48.
- **A seed of 2³² or more is refused by scikit-learn** with a raw
  `InvalidParameterError` (measured 2026-11-20: from the leak screen's tree in
  the application, from `train_test_split` in the reference), which the
  command line turned into a traceback and exit 1. Hence D45.
- A complex-number column counts as numeric to `pandas.api.types.is_numeric_dtype`,
  and turning it into floats drops the imaginary part with a warning nobody
  sees. Both implementations ran a regression on such a target (measured
  2026-11-20). Hence D48. The reference went on ordering a complex time column
  that way until the fourth pass; the application refused it.
- **Whole numbers and 64-bit floats** (measured 2026-11-20 for the fourth
  pass, `docs/measurements/CP5/facts.py`). A 64-bit float holds every whole
  number up to 2⁵³ and only some above: 200 consecutive `int64` values from
  2⁵³ + 1 are 101 distinct floats; 1,500 nanosecond stamps 100 apart at
  1.7 × 10¹⁸ are 587, the spacing of floats there being 256; 50 distinct
  `uint64` values near 2⁶³, 7 apart, are one float. `numpy.unique` and a sort
  on the integers keep every one. `numpy.diff` of the two ends of the `int64`
  range overflows without a word, so a "consecutive" test must not subtract
  in 64 bits. Hence D50.
- **How `read_csv` loads whole numbers** (same measurement): up to the largest
  `int64`, as `int64`; above it and up to the largest `uint64`, with no
  negative value, as `uint64`; beyond that in either direction, as an `object`
  column of Python integers, exact (with an empty cell: Python integers and
  NaN). A value above the `int64` range and within the `uint64` range, beside
  a negative one, loads as text. A whole-number column with an empty cell
  loads as `float64`, so 2⁵³ + 1 arrives as 2⁵³.
  `numpy.isinf` raises `TypeError` on a Python integer beyond 64 bits, which
  is where the application stopped on such a column in every role.
- **Objects that are numbers** (same measurement): for an `object` column of
  integers, `pandas.api.types.is_numeric_dtype` is false and `is_string_dtype`
  is true, so a test by type calls it neither a number column nor, correctly,
  text. `pandas.isna(Decimal("NaN"))` is true; on `Decimal("sNaN")` it raises
  `decimal.InvalidOperation`, and so does `Series.isna()`. `float()` of a
  `Decimal` beyond the largest double is infinite; `float()` of a Python
  integer that large raises `OverflowError`. Hence D51 and step 1a.
- **Dates beyond the nanosecond range** (same measurement): pandas 3 parses
  `9999-12-31` and keeps it in a coarser unit, and turning that column into
  nanoseconds raises `OverflowError`. pandas parses a fraction of ten digits
  by cutting it to nine. It writes a microsecond timestamp to CSV with six
  digits. Hence the fraction rule of step 3 (D52).
- **A date beyond the nanosecond range among ordinary dates can end the
  process** (measured 2026-11-22, pandas 3.1.1 on Windows; found by the
  perturbation battery). An ISO 8601 text column of 1,500 rows with one cell
  of `9999-12-31` parses to a column in microseconds, and
  `Series.to_numpy("datetime64[ns]")` on it did not raise: the interpreter
  ended with an access violation (exit code 3221225477, nothing on standard
  error). The same column of 400 rows raised as it should. The reference did
  exactly that until this pass; the application converted another way and
  raised `time_column_invalid`. So the range is asked before the conversion,
  by comparing the column with `pandas.Timestamp.min` and `.max`, and never
  left to it. An `except` round the conversion cannot catch a process that is
  gone.
- **`DataFrame.duplicated()` raises `TypeError` on a column of lists** (same
  date). The reference caught it and reported no repeated row; the
  application compared such cells by their text and counted 188 on a
  generated table. D72 pins the application's reading (5.2).
- **scikit-learn's trees see no split in a column whose values lie within
  about 1e-7 of each other** (measured 2026-11-23 for the eighth pass,
  `docs/measurements/CP9/`). A tree fitted on a copy of the target scaled by
  1e-9 treats the column as constant and predicts one value for every row:
  read by the tree alone, such a copy measured no skill and was excluded on
  0 of 30 tables under every scheme. Hence the line of step 8 (D74), with
  which it is excluded on 30 of 30.
- **A tree cannot predict beyond the targets it was fitted on, and a leaf of
  five rows cannot hold fewer than five** (same measurement). Under time
  order a fold's validation rows lie after its training rows, so the
  screen's tree could not follow an exact copy of a trending target past the
  last level it had seen, and the copy stayed a feature on 30 of 30 tables.
  And a tree with `min_samples_leaf=5`, fitted on a fold whose training rows
  hold fewer than five rows of one class, cannot put those rows in a leaf of
  their own, so it could not follow an exact copy of such a class. Hence the
  two second readers of step 8.
- **A forest draws its rows by position** (found on 2026-11-22 by the
  generated-table test). With one `random_state`, a forest fitted on the
  same rows in another order is another forest. The application handed a fit
  its rows in file order and the reference in time order, and on 6 of 755
  generated tables under time order the chosen configuration or the headline
  differed; the linear model, the tree and boosting agreed to 1e-9 on all
  755. Hence the pinned order of step 9 (D74 point 4).
- **A mean is no defence against one row** (measured for the eighth pass).
  One target cell of 999999 among the training rows gave a skill of 1.0000
  on noise with no warning (D74). In the leak screen it shifts every fold's
  training mean so far that every column measures as a leak, unless the row
  is out of the folds' training rows as well as out of the sums. Hence the
  medians of the rows set aside (step 8) and the statements of step 11.

**Run time (D16, D25).** Measured once; no check enforces the budget (D31). A
full run on 100,000 rows × 100 columns with the grids of
4.1 and all cores (`n_jobs=-1`, 64 threads): classification 178.6 seconds,
regression 205.6 seconds, against a budget of 600. The forest takes most of it
(105 and 138 seconds), then boosting (36), then the leak screen (27 to 29,
single-threaded in the reference). On one thread the same run would take about
an hour (classification) and several hours (regression): `n_jobs=-1` is the
default for that reason. A fast run on about 1,500 rows takes about 3 seconds
as a new process, most of it importing the libraries. Those runs had two
classes.

**Run time by the number of classes (D85 point 4, D88 point 6).** One fit and
one `predict_proba` of each family's default configuration of 4.1 (`C=1.0`;
the tree; 100 trees, `min_samples_leaf=1`, `max_features="sqrt"`; boosting
with 31 leaves, a rate of 0.1 and 100 iterations), on one thread, on 20
numeric columns and classes cut from a noisy linear score into bands of equal
size (`docs/measurements/CP11/`, `time_by_classes.py`), in seconds:

| Rows | Classes | linear | tree | forest | boosting |
|---|---|---|---|---|---|
| 2,000 | 2 | 0.01 | 0.05 | 0.69 | 0.29 |
| 2,000 | 3 | 0.00 | 0.02 | 0.62 | 0.92 |
| 2,000 | 5 | 0.01 | 0.05 | 0.82 | 1.34 |
| 2,000 | 10 | 0.02 | 0.06 | 0.81 | 3.26 |
| 2,000 | 20 | 0.02 | 0.04 | 1.13 | 4.08 |
| 2,000 | 50 | 0.05 | 0.05 | 0.98 | 7.01 |
| 5,000 | 2 | 0.00 | 0.08 | 1.20 | 0.23 |
| 5,000 | 3 | 0.01 | 0.07 | 1.15 | 0.64 |
| 5,000 | 5 | 0.01 | 0.07 | 1.26 | 1.09 |
| 5,000 | 10 | 0.02 | 0.08 | 1.43 | 2.33 |
| 5,000 | 20 | 0.03 | 0.09 | 1.72 | 4.96 |
| 5,000 | 50 | 0.07 | 0.14 | 2.80 | 13.16 |

Boosting fits one tree for each class in each iteration once there are three
classes or more, so its time grows with the classes: on 5,000 rows 0.2
seconds with two classes, 1.1 with five, 5.0 with twenty and 13.2 with fifty.
The linear model and the tree stay under a fifth of a second; the forest
grows by 1.4 times from 2 to 50 classes on 2,000 rows and by 2.3 times on
5,000. The fast profile, which
has no boosting, is hardly moved. No cap on the number of classes follows
from it (D88 point 6): the class floor bounds it at a tenth of the rows, and
the full profile's time with many classes is a stated limit (section 11). A
full run on 100,000 rows by 100 columns with many classes was not measured:
the session of the tenth pass had two cores. On 2,000 rows by 10
columns at `n_jobs=1` the full profile took 12 seconds with two classes, 23
with three, 35 with five and 59 with ten (one run each, `f_timing.py`); the
fast profile stayed under a second.

**Threads and reproducibility (D17).** Measured with the reference
implementation, full profile, 8,000 rows × 21 columns, three tasks including a
target spanning eight orders of magnitude: `profile.json` and `predictions.csv`
are identical at `n_jobs` 1, 2, 4, 16 and 64. Two things make that true, and
each was measured without it:

- A fitted forest predicting on 16 threads gave 60 different bit patterns in 60
  repeats (the trees' votes are summed in the order the threads finish). On one
  thread it is stable. Hence "forests predict on one thread".
- Logistic regression and ridge give different bits at different BLAS thread
  counts on 20,000 × 100. Hence "linear algebra on one thread always". On the
  small tables of the gate this does not show, so it is the tests, through the
  seam, that prove the limit is in force (2.6).
- Histogram gradient boosting gave identical bits at every thread count tried.
- `n_jobs` alone does not limit boosting's OpenMP threads; `threadpoolctl` does.

**The interpreter's base (D32)** is `C:\Users\uahma\anaconda3\envs\py312`, a
local path: `mlprof_env\pyvenv.cfg` has it as `home`, and `sys.base_prefix`
reports it (confirmed 2026-11-16). If the interpreter does not start, that is
a harness error and never a code fault.

- **As it was on 2026-11-15.** The base was on `A:`, a drive mapped to the same
  folder through a loopback network share (`\\localhost\C$\...`), and
  interpreters started at the same instant blocked each other: two, four or
  eight tool processes started together all waited exactly 35 or 70 seconds
  and then finished together. Rounds of eight starts that blocked, by the
  spacing between starts: none, 6 of 6; 0.1 seconds, 2 of 2; 0.2 seconds, 3 of
  30; 0.3 seconds, 0 of 30; 0.5 seconds, 0 of 30. 35 seconds is the share's
  lock-break timeout. Earlier the same day 17 simultaneous starts did not
  block, so the behaviour came and went.
- **Measured again on 2026-11-16, with the local path.** Eight tool processes
  (the reference implementation, fast profile, on `signal_clf`) started at the
  same instant, within 0.2 to 1.2 milliseconds of each other, for 30 rounds,
  twice: **0 of 30 rounds blocked, both times.** Each process took 2.9 to 3.2
  seconds, except in the very first round, where all eight took 10.9 seconds.
  That is taken to be the first load of the libraries from disk: it is far
  from 35 seconds, and it did not recur in the second set of 30.
- Until D72 the gate went on starting its runs 0.5 seconds apart, 8 side by
  side, and that spacing had become most of its time: 17.3 seconds on each
  edit and 22.6 in full, for 38 runs. **Since D72 it starts them 0.25 seconds
  apart, 16 side by side.** Measured on 2026-11-22 on the reference, three
  gate runs for each setting, every verdict the same (10.9): 10.5 seconds on
  each edit and 13.1 in full as the gate stood, 12.9 and 17.6 with the four
  runs of the seventh pass, which at the old settings would take 20.9 seconds
  on each edit, over the budget of 20. It still gives a run that did not
  finish one more go. Starting Python processes in parallel is not known to stall on this
  machine; running them one after another remains the simpler habit for a
  test helper.
- `pyvenv.cfg` still names the share in its `executable` and `command` lines.
  They record how the environment was made; the measurement above was taken
  with them in place.

---

## 10. Measured values

Set by the harness stage by measurement, for the owner's approval. Bands belong
to the gate (`verify/smoke_test.py`, where each is written beside its
measurements). Cut-offs belong to this spec: those measured on 2026-11-15 were
approved as D23; of the two added on 2026-11-16, the warning cut-off was
approved as D33 and the separator rule was settled by D34. Both are marked in
10.2.

The scripts, the seeds and a per-seed table behind everything measured on
2026-11-16 are in `docs/measurements/CP1/` (D35), with a README that says how
to run each measurement again. The seeds of 2026-11-15 were not recorded and
are not recoverable.

### 10.1 Bands asserted by the gate

Method: the reference implementation (`verify/reference/`) and each broken copy
a check must catch were run over 30 data seeds, fast profile unless stated. A
band is the reference's mean plus or minus about 4.5 standard deviations,
rounded outwards, so that a correct implementation whose random split differs
from the reference's still lands inside. All bands are on `headline.skill`.

| Check | Dataset | Reference: range (mean, sd) | Band | Broken copy it must catch | Gap |
|---|---|---|---|---|---|
| `model.signal_clf` | `signal_clf` | 0.651 to 0.807 (0.727, 0.040) | 0.54 to 0.91 | none | |
| `leak.excluded` | `leak` | 0.645 to 0.791 (0.739, 0.035) | 0.54 to 0.91 (reused) | F2: 1.0000 on all 30 | 0.09 |
| `model.signal_reg` | `signal_reg` | 0.811 to 0.878 (0.844, 0.018) | 0.76 to 0.93 | none | |
| `leak.regression` | `leak_reg` | 0.810 to 0.882 (0.847, 0.016) | 0.76 to 0.93 (reused) | F2: 0.9994 to 0.9996 | 0.07 |
| `data.columns_accounted` | `messy` | 0.630 to 0.824 (0.731, 0.039) | 0.55 to 0.91 | none | |
| `model.noise_clf` | `noise_clf` | −0.099 to +0.141 (+0.010, 0.058) | −0.27 to 0.27 | F1: 0.389 to 0.559 with the linear model chosen, 1.0000 with the tree | 0.12 |
| `model.noise_reg` | `noise_reg` | −0.502 to −0.253 (−0.357, 0.062) | −0.65 to −0.05 | F1: +0.126 to +0.271 | 0.18 |
| `model.metric_clf` | `imbalanced` | −0.185 to +0.182 (−0.001, 0.092) | −0.42 to 0.42 | F4, by the metric's name and the margin below | |
| `model.selection_full` | `noise_small`, full profile | −0.223 to +0.189 (−0.008, 0.102) | −0.47 to 0.47 | F3 lands inside the band (−0.233 to +0.218) and is caught by the exact comparison | |
| `time.no_skill_on_blocks` | `time_blocks` | −0.167 to +0.270 (+0.012, 0.104) | −0.48 to 0.48 | F7: 0.994 to 1.000 | 0.51 |
| `time.persistence_baseline` | `random_walk` | −0.118 to +0.009 (−0.008, 0.024) | −0.30 to 0.05 | F8: 0.881 to 1.000 | 0.83 |
| `groups.no_skill_on_entities` | `entities`, `--group-col customer` | −0.260 to +0.168 (−0.027, 0.119) | −0.57 to 0.52 | F10: 0.760 to 0.882 | 0.24 |
| `time.panel_previous_value` | `panel`, `--time-col date --group-col series` | −0.023 to +0.006 (−0.003, 0.007) | −0.04 to 0.03 | F8b: 0.995 to 0.999 | 0.96 |
| `duplicates.group_no_skill` | `few_valued`, `--duplicates group` | −0.121 to +0.084 (−0.000, 0.044) | −0.20 to 0.20 | F12: −1.000 to −0.648 | 0.45 |
| `groups.choice_not_made` | `dominant_entity`, `--group-col customer` | −0.012 to +0.003 (−0.004, 0.004) | −0.03 to 0.02 | F28: the same as the reference on 28 of 30 seeds, and −0.872 and −0.806 on the two where the tree is chosen, so the check also requires the warning (10.10) | |
| `time.previous_value_at_repeats` | `walk_repeated`, `--time-col date --no-entities` | −0.037 to +0.008 (−0.003, 0.010) | −0.30 to 0.05 (reused from `random_walk`) | F23: `no_features` on 29 seeds of 30, and 0.978 on the other; the reference as it stood, 0.961 to 1.000 | 0.93 |
| `leak.copy_excluded_under_time` | `walk_copy`, the same statements | −0.194 to +0.007 (−0.014, 0.039) | −0.30 to 0.05 (reused) | F24: 0.890 to 0.999 | 0.84 |
| `data.identifier_survives_shuffle` | `messy_shuffled`, `--no-time-order --no-entities` | 0.660 to 0.820 (0.739, 0.040) | 0.55 to 0.91 (reused from `messy`) | F27 lands inside the band (0.660 to 0.820) and is caught by the role of `record_id` | |
| `multi.signal` | `signal_multi`, `--no-time-order --no-entities` (D88) | 0.626 to 0.780 (0.718, 0.038); the application 0.642 to 0.794 (0.723, 0.041) | 0.54 to 0.89 | F37: −0.077 to +0.053, and `west` has the highest class score on none of the 30 seeds (on all 30 for the reference and the application); the check also requires `west` to have the highest class score | 0.49 |
| `multi.noise` | `noise_multi`, `--no-time-order --no-entities` (D88) | −0.061 to +0.063 (−0.005, 0.033); the application −0.110 to +0.071 (+0.001, 0.041) | −0.16 to 0.15 | F1: +0.553 to +1.000 (1.000 on the 17 seeds where the tree is chosen) | 0.40 |
| `network.learns_the_rings` | `network_rings`, full profile, `--models linear` (D92) | −0.164 to +0.100 (−0.002, 0.063), a linear configuration chosen on all 30; the application −0.081 to +0.126 (+0.011, 0.054) | −0.29 to 0.29 | none: the band of a model that cannot learn the ring | |
| `network.learns_the_rings` | `network_rings`, full profile, `--models linear,network` (D92, D93) | 0.793 to 0.914 (0.852, 0.029), a network configuration chosen on all 30; the application 0.781 to 0.904 (0.856, 0.029), a network on all 30 | 0.72 to 0.99 | F54: −0.164 to +0.100, a linear configuration chosen on all 30 | 0.62 |
| `network.noise` | `network_noise`, full profile, `--models network` (D92, D93) | −0.201 to +0.007 (−0.052, 0.037); the application −0.130 to +0.003 (−0.034, 0.026) | −0.22 to 0.12 | F55: −19.0 to −13.6 | 13.4 |
| `network.rare_class` | `network_rare`, full profile, `--models network` (D93) | 0.308 to 0.672 (0.524, 0.089); the application 0.333 to 0.647 (0.499, 0.080) | 0.12 to 0.93 | F57: −0.457 to −0.103 on 28 seeds of 30, and 0.436 and 0.585 on the other 2 | **none on every seed**: 0.41 on 28 of 30 (10.14) |
| `svm.learns_the_curve` | `svm_curve`, full profile, `--models svm` (D109) | 0.746 to 0.820 (0.777, 0.020); the application 0.749 to 0.831 (0.786, 0.022) | 0.68 to 0.87 | F65: −18.7 to −13.5 | 14.2 |

`leak.near_leak_warned` asserts no score: on `near_leak` the headline is the
near-copy itself (0.969 to 1.000 over 30 seeds, against 0.672 to 0.801 on
`signal_clf`), which is what its warning is for. Its margins are in 10.2.

`time.flat_holdout_reported` (D36, added 2026-11-17) asserts no band either,
since on `flat_tail` there is no skill to put in one. It recomputes both
baselines from the source (the previous value scores exactly 0, the training
mean about 300) and the score from `predictions.csv`, and requires a null
`skill`, one `skill_undefined` warning, an interval on the score that holds
the score, and 200 resamples used for the score against none for skill. The
reference as it stood before D36 failed it with a `skill` of 0.0, and the
first build with a `ZeroDivisionError`. Adding the dataset last moved nothing
else: between the two states of the judge, at the gate's seed, 18 datasets, 30
checks, 92 recorded values and every number of 23 runs are identical; what
differs in those runs is the text of the console summary and one new key,
`headline.n_resamples_skill_used` (`docs/measurements/CP3`).

**Re-measured on 2026-11-16, for D27 to D30 and again for D34.** The 30 data
seeds of the first measurement were not recorded, and 22 likely schemes failed
to reproduce its range on `messy`, so this measurement uses its own: the base
seeds 1115 + 100*k*, *k* = 0 to 29 (*k* = 0 is the gate's own data). The
reference was run on the same seeds, fast profile, in three states: as it was
on 2026-11-15; after D27 to D30; and after D34.

| Dataset | Reference, all three states: range (mean, sd) | Band (unchanged) |
|---|---|---|
| `signal_clf` | 0.672 to 0.801 (0.741, 0.033) | 0.54 to 0.91 |
| `leak` | 0.648 to 0.821 (0.751, 0.037) | 0.54 to 0.91 |
| `signal_reg` | 0.819 to 0.891 (0.848, 0.017) | 0.76 to 0.93 |
| `leak_reg` | 0.806 to 0.859 (0.840, 0.014) | 0.76 to 0.93 |
| `messy`, with `revenue` and `fee` | 0.670 to 0.826 (0.746, 0.035) | 0.55 to 0.91 |
| `noise_clf` | −0.115 to +0.159 (+0.004, 0.058) | −0.27 to 0.27 |
| `noise_reg` | −0.503 to −0.242 (−0.377, 0.076) | −0.65 to −0.05 |
| `imbalanced` | −0.150 to +0.376 (+0.017, 0.097) | −0.42 to 0.42 |
| `time_blocks` | −0.248 to +0.217 (−0.007, 0.115) | −0.48 to 0.48 |
| `random_walk` | −0.100 to +0.012 (−0.006, 0.021) | −0.30 to 0.05 |

The three states are identical on every seed: 390 runs (the ten above and
three more configurations, 30 seeds each) with no difference in the headline,
the row counts, the task, the validation record, the baselines, the models
table or the predictions, and 420 between the second state and the third,
which share `near_leak`. At the gate's own seed the same holds for all 19 runs
of the first state, the three full-profile ones included. What differs is the
new warnings and the two new limitation strings.

`messy` changed in three ways and its headline did not move. It gained
`revenue` and `fee`, which reach no model. And for D34 three text cells of
`spend` were reworded, `1,200` and `3,450` becoming `tbc` and `pending`: they
were coerced to missing before and are now. Over the 30 seeds its eleven
original columns hold 508,110 identical cells and 90 that differ as text and
read the same. The other fifteen datasets of the first state are
byte-identical, and every dataset's seed is what it was.

**No band's measurement changed, so no band was changed;** each still rests on
the first measurement, in the table above this one. Every value here is inside
its band. On this second set of seeds two bands are narrower than 4.5 sd on
one side: `noise_reg` (its lower edge is 3.6 sd below this mean) and
`imbalanced` (its upper edge is 4.2 sd above; the highest of 30 was 0.376).
D35 leaves both as they are, because a band changes only when it was measured
wrong and the gate judges one fixed seed. There the reference lands at −0.407
on `noise_reg`, 0.243 above the band's lower edge and 0.357 below its upper,
and at +0.072 on `imbalanced`, 0.492 above the lower edge and 0.348 below the
upper.

Two other measured margins:

- `model.noise_p_value`: the fast profile's p-value is a multiple of 1/201. On
  `noise_clf` the reference gave 0.010 to 0.965 and never the floor; F1 gave
  exactly 1/201 on all 30 seeds. The check requires at least 0.0075. A correct
  implementation lands on the floor by chance once in 201 (accepted, D31).
- `model.metric_clf`: the distance between `headline.score` and the majority
  share is 0.363 to 0.549 for the reference and 0.000 to 0.078 for F4. The
  check requires more than 0.20.

Three things the measurements showed, which shaped the datasets:

- **A refit on all rows (F1) is invisible on low-dimensional noise unless the
  tree is chosen.** With 10 noise columns the linear model was chosen on 7 of
  20 seeds for classification and on all 20 for regression, and its skill
  after the faulty refit (−0.01 to +0.08; +0.012 on average) is inside any
  honest band. `noise_clf` and `noise_reg` therefore have 300 columns, where
  the fault shows whichever model is chosen. The price: on `noise_reg` the
  honest result is below zero, because a linear model fitted to 300 useless
  columns on 1,125 rows is worse than the mean. The band says "no positive
  skill", not "about zero".
- **The best cross-validation score (F3) is inside the noise bands**, under
  both profiles. It is caught by recomputing the headline from
  `predictions.csv`, where it differs from the true holdout score on every
  seed (by at least 0.0016 under the full profile).
- **Blocks of 20 dates gave too few holdout blocks.** `time_blocks` uses blocks
  of 5 dates and exact feature values; with 20 and small feature noise the
  honest range (−0.40 to +0.37) came close to the fault's (0.74 to 0.95).

### 10.2 Cut-offs of the tool

| Cut-off | Starting value | Pinned | Measurement |
|---|---|---|---|
| leak: single-column skill | 0.98 | **0.98** | 30 seeds: `outcome_copy` 0.995 to 1.000 and `amount_scaled` 0.996 to 0.998, flagged 30 of 30; `strong_feature` 0.60 to 0.71, and no other column of any dataset, flagged 0 of 30. Where the edge is: a copy of a 0/1 target with noise of sd 0.25 is flagged on 14 of 30 seeds and with sd 0.30 never; a copy with 0.5% of labels flipped on 21 of 30, with 2% never; a legitimate feature with true ROC AUC 0.993 never, with 0.998 on 10 of 30. Regression, on the screen of D74 (measured again on 2026-11-25): a rescaled copy is flagged on 30 of 30 seeds while its noise is up to 12% of the target's deviation, and on 2 of 30 at 15%. |
| leak warning: single-column skill (D30; measured 2026-11-16; approved as D33) | 0.90 | **0.90** | 30 data seeds. `outcome_noisy` of `near_leak`, the target with exactly 2% of its labels flipped: 0.938 to 0.960 (mean 0.949, sd 0.005); warned 30 of 30, excluded 0 of 30. The highest single-column skill of any legitimate column in any gate dataset: `strong_feature` of `leak`, 0.609 to 0.748 (mean 0.656, sd 0.032); the next is `f1` of `signal_reg`, 0.530 to 0.610; warned 0 of 30. The cut-off is 9.5 sd below the first mean and 7.7 sd above the second; 0.98 is 6.1 sd above the first. Where the tier's edges are, for a copy of a 0/1 target on 1,500 rows with an exact share of its labels flipped: 0.5%, 0.979 to 0.990 (excluded on 28 of 30); 1%, 0.965 to 0.980; 1.5%, 0.952 to 0.972; 2.5%, 0.925 to 0.947; 3%, 0.915 to 0.937 (each warned 30 of 30); 4%, 0.892 to 0.916 (22 of 30); 5%, 0.872 to 0.898 (never). Regression, the target rescaled with noise as a share of its deviation, on the screen of D74 (measured again on 2026-11-25; the reading with every row scored): 12%, 0.984 to 0.988 (excluded on 30 of 30); 15%, 0.976 to 0.982 (excluded on 2 of 30, warned on 28); 20%, 0.957 to 0.968; 25%, 0.935 to 0.951; 30%, 0.908 to 0.931 (each warned 30 of 30); 35%, 0.878 to 0.908 (1 of 30); 40%, never. Recipes for the tests follow this table. |
| leak: missing by class | above 95% and below 5% | **the same** | 100%/0% and 97%/2%: flagged 30 of 30. 96%/4%: 26 of 30. 94%/3% and 97%/6%: 6 of 30. 90%/10%: never. |
| id-like, text | more than 95% of rows distinct (D19) | **the same** | 100% and 98% distinct: id-like. 70%: free text. 44% and 2%: features. |
| id-like, whole numbers | distinct, and consecutive or strictly ordered (D19) | **the same, and since D74 a second clause: more than 95% of the values distinct and filling at least half of their range (10.10)** | At 200, 2,000, 20,000 and 100,000 rows: salary, price in pence, volume, age and a distinct unordered measure are features at every size (the 95% rule called volume an identifier at every size, and salary and price at the smaller ones). Consecutive ids in order, in order with 1% blank, and shuffled: caught. Increasing non-consecutive ids: caught. **Not caught** by that clause: a random unordered identifier (as D19 says), and a shuffled consecutive identifier with any blank cell, which the clause of D74 now catches. **Wrongly caught:** a whole-number measure with every value distinct in a table sorted by that measure. Both are accepted limits (D31) and show in the column accounting. |
| free text | not given | **more than 50% of non-missing values distinct** | Needed to tell free text from categories; see the row above. |
| numeric coercion | at least 90% parse | **90%** | Only values of 1,000 or more carry a thousands separator, so a column with 50% of its cells written that way still parses 91% and passed this rule with 173 of 2,000 cells coerced; written that way throughout, 81% parse and the column was excluded as free text. That is how the rule behaved when it was measured. Since D34 neither column reaches it: both are excluded by rule 4a (next row). The rule now decides only columns whose text cells are of another kind. |
| numbers with separators (D28, D34; measured 2026-11-16) | 90%, counting the values that parse together with those that match the pattern | **the same, and at least one value that matches** | On `messy` over 30 data seeds. `revenue`, written with separators throughout: 17% to 22% of its values are below 1,000 and parse; 78% to 83% match the pattern; every value does one or the other; 99.8% to 100% are distinct. `fee`, plain numbers with six cells of 1,000 or more written with separators: 99.6% to 99.7% of its values parse, and 4 to 6 of the six cells are in rows with a target. Both are excluded with the reason `numeric_with_separators` and named by its warning on 30 of 30. The reference as it was on 2026-11-15, with no such rule, calls `revenue` `id_like` on 30 of 30; under the coercion rule alone `fee` would be numeric with its six largest values coerced. `spend`, whose eight text cells are words: numeric, with `values_coerced` and no `numeric_with_separators`, on 30 of 30. On 2,000 crafted rows, amounts mostly below 1,000: written with separators throughout (83% parse), excluded; with half the cells written that way (92% parse, 167 cells with a separator, all of them the amounts of 1,000 and more), excluded, where the coercion rule alone kept it. On 400 crafted rows, excluded with this reason: written with separators and every value distinct, 60% distinct, or five distinct values (without the rule: `id_like`, `free_text`, a categorical feature); plain numbers with one cell written `1,200`; plain numbers with 5% of the cells written with separators. Not this reason: `1,200` in every row, `constant`; the same amounts written `1.200,50` or `12,34`, `id_like` when all distinct and `free_text` at 60% distinct; 85% with separators and 15% words, `id_like`; plain numbers whose only text cells are words, numeric with `values_coerced` alone; plain numbers whose one `1,200` sits in a row with no target, numeric with that cell coerced. |
| date-like | 95%, fixed forms | **95%, the forms of 4.5** | The fixed list matches ISO dates and date-times, d/m/y, m/d/y, d-m-y, d.m.y, y/m/d and month-name forms (4 of 4 each), and none of `1,200`, `May`, `09:30`, `2024Q1`, `1/2`, `1.2.3`, `2024-01`, or impossible dates. pandas' lenient parser accepts the first five. |
| small holdout | fewer than 50 of the rarer class | **50** (regression: 50 holdout rows; with three or more classes, of the rarest class: D88) | On pure noise, 95% of honest results fall within ±0.23 of zero with 50 rows of the rarer class in a balanced holdout (±0.16 at 5% positives), ±0.36 with 20, ±0.16 with 100. |
| too small to profile | fewer than 100 usable rows | **100**, and 10 of each class | 30 seeds per size. Random scheme at 100 rows: every run finishes; skill sd 0.17 (classification) and 0.06 (regression). Time order at 100 rows: fold 1 trains on 13 rows, every run finishes, no fold unscored, skill sd 0.16 and 0.08. Below the floor under time order, folds start to hold one class: 1 run in 30 at 80 rows, 4 at 60, 13 at 40. |
| no block-bootstrap interval | fewer than 20 holdout timestamps | **30** | See 10.3. |
| autocorrelated panel target | lag-1 autocorrelation above 0.8 | **0.5** | "The same as last period" beats the training mean exactly when the autocorrelation is above 0.5 (its skill over the mean is 2r − 1). Measured on simulated panels of 200 timestamps: at a measured autocorrelation of 0.45 that naive rule has skill −0.07; at 0.74 it has +0.49, and a cut-off of 0.8 warned on only 19% of such panels; at 0.85 it has +0.75. |

The rows measured on 2026-11-16 use 30 data seeds of their own (the base seeds
1115 + 100*k*, *k* = 0 to 29): the seeds of the first measurement were not
recorded. That is why `strong_feature` reads 0.60 to 0.71 in the first row and
0.609 to 0.748 in the second.

**Since the eighth pass (D74, D76)** the two leak cut-offs stand at 0.98 and
0.90, and what they read has changed: a second reader beside the tree, rows
set aside, 1% left unscored for 0.98 alone, and for the warning a second
reading by order (step 8). On the gate's clean tables no column changes tier
(10.10). The edges this table gives for a regression were measured again on
that screen on 2026-11-25, on the tables and the 30 seeds of the first
measurement (`docs/measurements/CP9/edges.py`; its output is
`output/edges.txt` there). The line reads a noisy copy a little better than
the tree did, so each edge sits two to three points of noise higher than
before D74, when the copy was excluded on 28 of 30 seeds at 12%, warned about
on 15 of 30 at 30% and never at 35%. The edges for a classification were
measured again with them and are what they were.

**Recipes for a column clearly inside the warning tier.** A test cannot measure
a column's single-column skill before the application exists, so these were
measured on the reference implementation, over the same 30 seeds. Each is on
**1,500 rows**, with a target of two roughly balanced classes (or, for
regression, a continuous target) and the rows to flip drawn without replacement
from a fixed seed. The tier is 0.90 to 0.98.

| Scheme | The column | Single-column skill: range (mean, sd) |
|---|---|---|
| random | a copy of the target with exactly 2% of the rows flipped (30 rows) | 0.938 to 0.960 (0.949, 0.005) |
| random | the same with exactly 2.5% (38 rows) | 0.925 to 0.947 (0.936, 0.005) |
| time order, unique timestamps | the same with exactly 2.5% | 0.927 to 0.961 (0.941, 0.008) |
| time order, unique timestamps | the same with exactly 2% | 0.939 to 0.969 (0.953, 0.008) |
| random, regression | the target plus independent normal noise whose deviation is 20% of the target's own (rescaling the result, as × 3.7 + 12, changes nothing) | 0.957 to 0.968 (0.961, 0.003) |

What does not sit clearly inside it: the 2% copy on 400 rows (0.918 to 0.967
under the random scheme, sd 0.013; up to 0.985 under time order); a copy in
which each row is flipped at a 2% chance, so that the share itself varies
(0.924 to 0.959 on 1,500 rows, sd 0.008); and any share from 4% up or from 1%
down. A column near 0.6 or below is clearly under the tier, and an exact copy
is clearly over it.

The regression recipe is read by the line as well since D74. It is still
clearly inside the tier: a rescaled copy with noise of 20% of the target's
deviation is warned about and not excluded on 30 of 30 tables, on each of six
gate tables (10.10). Its range above is that of the screen of D74, measured
again on 2026-11-25; with the tree alone it was 0.946 to 0.961.

### 10.3 The block bootstrap's coverage

How often the nominal 95% interval of step 12 holds the true squared error, in
400 simulated holdouts per cell, one row per timestamp, by the serial
correlation of the errors:

| Holdout timestamps | Block length | Independent | Correlation 0.5 | Correlation 0.8 |
|---|---|---|---|---|
| 8 | 2 | 75% | 70% | 46% |
| 12 | 3 | 81% | 74% | 55% |
| 16 | 3 | 84% | 76% | 56% |
| 20 | 3 | 79% | 79% | 62% |
| 25 | 3 | 88% | 85% | 70% |
| 30 | 4 | 86% | 82% | 64% |
| 40 | 4 | 90% | 85% | 71% |
| 50 | 4 | 89% | 88% | 74% |
| 100 | 5 | 94% | 90% | 80% |
| 250 | 7 | 94% | 90% | 85% |

For comparison, the row bootstrap of the random scheme on independent rows:
88% at 20 rows, 92% at 50, 95% at 100 and 250.

Reading: the interval is too narrow on short holdouts whatever the method, and
the floor of 30 is where the block interval on independent data reaches the row
bootstrap's coverage on the smallest holdout the random scheme allows (25
rows). Under strong serial correlation the interval stays too narrow even at
250 timestamps: the cube-root block length of D9 is shorter than the
dependence. That is a property of the decided method, reported to the owner;
it is not something an implementation can fix. D27 keeps the method and has
the output say so: the `interval_approximate` warning on every block-bootstrap
interval (step 12), and sentence 8 of the limitations on every run (5.4).

### 10.4 Run time and reproducibility

See section 9: full runs of 178.6 and 205.6 seconds at 100,000 × 100 on all
cores; identical files at `n_jobs` 1, 2, 4, 16 and 64. The time of one fit of
each family by the number of classes is in section 9 and 10.12.

### 10.5 Measured for the third pass (D44 to D48)

On 2026-11-20; scripts and tables in `docs/measurements/CP4/`.

- **No gate value moved.** Between the judge before CP4 and after it, at the
  gate's seed: 19 datasets, 31 checks, 100 recorded values and all 14,302
  values of 24 runs on the reference are identical. The only differences are
  the failure modes four checks name (F6b, F6c, F6d, F7b in place of F6 and
  F7). No band, seed or dataset was changed, and none was added: everything
  A to E decided can be caught by a test.
- **Every pair of a gate check and a failure mode it names was seen failing:**
  22 of 22, over 12 broken copies of the reference, each run twice. Before,
  four pairs had never been (section 8).
- **The changed reference fails none of the 370 cases of the first two
  passes**, so nothing decided in D44 to D48 contradicts a locked test. Each
  of F6b, F6c, F6d and F7b fails existing tests (8, 15, 3 and 6 cases).
- **The cut-off of D48** is the largest 32-bit float, 3.4028234663852886e+38.
  A value just above it rounds to it and would pass scikit-learn's own check;
  the rule is the simpler "greater than", so nothing the trees refuse is ever
  handed to them. 1e38 is kept and 1e39 is missing.
- **The previous value** exists for every validation and holdout row: 8,175
  splits, of 100 to 400 unique timestamps and every gap the split accepts,
  and 1,898,456 rows checked in each implementation; none without one.

### 10.6 Measured for the fourth pass (D49 to D54)

On 2026-11-20; scripts and tables in `docs/measurements/CP5/`.

**The rule on copies (step 8a; D49, D53).** Holdout rows with a copy among the
training rows, counted by the reference implementation with
`duplicates="keep"` and again by the measurement script through the seam; the
two counts agree on every run that has one (1,440 runs were made in all). 30
data seeds (1115, 1215, ...), each dataset as the gate runs it.

| Data | Holdout rows | Rows with a copy | Share | Runs that meet the rule |
|---|---|---|---|---|
| every gate dataset run under the random scheme but the two below (13 runs) | 100 to 500 | 0 | 0% | 0 of 390 |
| the README's example table, 30 tool seeds, both profiles; the suite's copy of it | 100; 60 | 0 | 0% | 0 of 120 |
| `int_stamps` with no time column declared (not a gate run) | 375 | 0 to 1 | 0% to 0.27% | 0 of 30 |
| `time_blocks` with no time column declared (the gate run `time_blocks_undeclared`) | 500 | 494 to 500 | 98.8% to 100% | 30 of 30 |
| `dup_noise`: noise with every row present twice | 375 | 263 to 305 | 70.1% to 81.3% | 30 of 30 |
| `signal_clf` and `signal_reg` with 0.5% of their rows written twice | 377 | 0 to 6 | 0% to 1.59% | 0 of 60 |
| the same, 1% | 379 | 1 to 10 | 0.26% to 2.64% | 1 of 60 |
| the same, 2% | 383 | 4 to 15 | 1.04% to 3.92% | 47 of 60 |
| the same, 5% | 394 | 20 to 37 | 5.08% to 9.39% | 60 of 60 |
| the same, 10% | 413 | 46 to 71 | 11.1% to 17.2% | 60 of 60 |
| the same, 25%, 50%, 100% | 469 to 500 | 121 to 285 | 25.8% to 57.0% | 180 of 180 |

So data with no repeated rows sits at 0 to 1 rows and at most 0.27%, far below
both parts of the rule, and data with 5% or more of its rows repeated sits at
20 rows and 5.08% or more, above both. Between the two, at 1% to 2% repeated
in a table of 1,500 rows, it is the count of 10 that decides, and the outcome
varies with the seed. One existing gate run meets the rule: `time_blocks` with
no time column, where the rows of a block of five dates differ in nothing but
the date. It passes `--duplicates keep` (D53), and the message of the error it
would otherwise raise names the undeclared date column.

In the locked suite, two tests profile a table with repeated rows under the
random scheme: 2 of 31 holdout rows have a copy in one, 2 of 38 in the other
(by the reference's split). Neither meets the rule, by its count; a share
alone at 1% would have stopped both, which is why D53 added the count.

**Whole-number timestamps (step 3; D50).** `int_stamps`: 1,500 rows, one
nanosecond stamp each, 100 apart from 1.7 × 10¹⁸. Read as integers: 1,125
training and 375 holdout timestamps, unique, both baselines, the previous
value used. Read as floats (the reference before the change, and its copy
F7c): 439 and 148, not unique, no previous-value baseline.

**No existing gate value moved.** Between the judge before CP5 and after it,
at the gate's seed: the 19 datasets, 31 checks, 100 recorded values and
14,302 values of 24 runs that existed before are identical but for two, both
in the run `time_blocks_undeclared`: its command line, which gained
`--duplicates keep`, and its console summary, which gained the line of the
`holdout_copies_kept` warning. Every run that writes a `profile.json` gained
the three new keys (`input.duplicates`, `validation.n_holdout_copies`,
`validation.holdout_copy_share`) and that run its new warning. Two datasets,
two runs and two checks were added, last in their lists, so no seed moved. No
band was changed and none was added.

**Each new gate check was seen failing before the reference was changed:**
`data.holdout_copies_stop` (the run exited 0 with a headline) and
`time.integer_keys_distinct` (439 and 148 timestamps against 1,125 and 375).
Both pass on the changed reference, and each fails on its broken copy in the
self-test, F9 and F7c.

**The type matrix (section 7).** 805 cases. On the changed reference 484 end
in a result and 321 in a named error; none in anything else. On the
application as it stood, 37 end in a raw exception, from the four causes
section 7 lists; on the reference as it stood, 18.

**The changed reference against the 411 cases of the first three passes:** it
fails one, `test_skeleton.py::test_profile_signature_and_defaults`, which pins
the nine-parameter signature that D49 extends. D54 has the tests stage loosen
that one test; with it loosened the reference fails none. Nothing else decided
in D49 to D53 contradicts a locked test.

### 10.7 Measured for the fifth pass (D56 to D60)

Measured on 2026-11-21, on the reference as changed for this pass, 30 data
seeds (the gate's base seed 1115, then 1215, and so on), fast profile, one
core, unless stated. The scripts behind the two bands and behind the interval
and the p-value under the grouped scheme, with every value seed by seed, are
in `docs/measurements/CP6/bands/` (D35, D61).

**The two new bands (10.1).** `entities`: 300 entities of five rows, six
measures alike within an entity, a label drawn per entity; with the entity
column declared the reference's skill is −0.260 to +0.168 (mean −0.027, sd
0.119), the holdout is 375 to 380 rows of 75 or 76 entities, and no run stops.
With the split made row by row (F10) it is 0.760 to 0.882. `panel`: twelve
random walks on 125 business days with their own lag as the one feature; with
the series declared the baseline is the previous value in all 30 runs and
skill is −0.023 to +0.006 (mean −0.003, sd 0.007); scored against the
training mean (F8b) it is 0.995 to 0.999.

**The interval and the p-value under the grouped scheme (step 12).** On
`entities` the true skill is zero, so a sound 95% interval holds zero in about
19 runs of 20 and a sound p-value is below 0.05 in about one of 20. From the
same holdout predictions, 1,000 resamples or shuffles each:

| Method | Outcome over 30 runs |
|---|---|
| interval from resampled rows | holds zero in 19 |
| interval from resampled whole entities | holds zero in 30 |
| p-value from the holdout labels shuffled row by row | below 0.05 in 5 (smallest 0.001) |
| p-value from labels shuffled entity by entity | below 0.05 in 0 (smallest 0.073) |

So the rows of an entity cannot be resampled or shuffled singly. The tool
resamples whole entities and reports no p-value: a shuffle of entities is
sound here only because each entity holds one label, which a table in general
does not, and no p-value is better than one that holds on some tables.

**Each new gate check was seen failing before the reference was changed.** On
the reference as it stood: `time.undeclared_stops`, the run exited 0 with a
headline; `time.panel_previous_value`, `groups.kept_together` and
`groups.no_skill_on_entities`, the command line refused `--group-col` (exit
2). All four pass on the changed reference, and each fails on its broken copy
in the self-test: F7d, F8b and F10.

**No other gate value moved.** Between the judge before CP6 and after it, at
the gate's seed: the 21 datasets, the 33 checks with their 100 values, and the
108 values the gate recorded are identical. Of the 14,573 values of the 26
runs that existed before, six moved, each because a change requires it: the
command lines of `messy` and `time_blocks_undeclared`, which gained
`--no-time-order`, and their `input.time_col`, which is now `false`; the text
of the copies error on `dup_noise`, which now names `duplicates='group'`; and
the text of the `task_ambiguous` error on `ambiguous_target`. Every run that
writes a `profile.json` gained the six new keys (`input.group_col` and five of
`validation`). Two datasets, three runs and four checks were added, last in
their lists, so no seed moved. No band was changed; two were added.

**The changed reference against the 1,313 cases of the first four passes**
(the README's own tests apart): it fails ten, in nine tests, each of which
pins something D57 or D58 changes: the ten-parameter signature (two tests),
a run on a table with a date column and nothing said about time order (five
tests, six cases), and a persistent panel with nothing said about entities
(two tests). D59 has the tests stage loosen exactly those; the test plan
lists each with its loosened form. With the prototypes of the loosened tests
in place the reference fails none.

**The entity role of the type matrix (section 7):** 353 cases on the changed
reference; none ends in anything but a result or a named error.

**The broader screen for repeated rows (D60)** was designed and measured in
this pass and is not part of this version. Its prototype, the first rule
proposed, D49's count, and the lead's runs of all three on eleven real public
tables are in `docs/measurements/CP6/`. In short: a rule that allows for
chance agreement stopped no clean made-up table and stopped clean diamonds,
taxis and daily prices, because real columns do not vary independently; and
D49's exact count itself stops clean tables of whole-number or few-valued
columns from about 4,000 rows up, which is what `duplicates="keep"` and
`"group"` are for.

---

### 10.8 Measured for the sixth pass (D62 to D66)

Measured on 2026-11-21 and 2026-11-22, on the reference as changed for this
pass unless stated, 30 data seeds (the gate's base seed 1115, then 1215, and
so on), fast profile, one core. Every script, with its command, its seeds and
its values seed by seed, is in `docs/measurements/CP7/` (D35).

**The new band (10.1).** `few_valued`: a region of four levels and a branch of
sixteen, each branch in one region, 2,000 rows, a label drawn at random, run
with `--duplicates group`. The reference's skill is -0.121 to +0.084 (mean
-0.000, sd 0.044), on 5 or 6 holdout units, so with no interval; the band is
-0.20 to 0.20. With the sets formed with the target (F12) it is -1.000 to
-0.648 (mean -0.906). The table was chosen for that gap. Where two columns
cross (twelve combinations of four and three levels, 2,000 rows) the linear
model softens the fault: the broken copy scored -1.000 to -0.127, its best
seed inside any band the good copy's -0.077 to +0.095 would give. With the
branch alone saying which combination a row has, a model learns a combination
exactly. Seventeen tables were tried; all are in the measurements.

**The grouped holdout (step 7).** The holdout's share of the rows over 30
seeds, for the rule as the fifth pass built it and the rule of D64, and the
seeds on which each warning of D66 is raised:

| Table of 2,000 rows (the long-tailed one: 2,000 or a few more) | As built: min, mean, max | D64: min, mean, max | Kept in training | Is the holdout |
|---|---|---|---|---|
| 400 entities of 5 rows | 0.250, 0.250, 0.250 | the same | 0 | 0 |
| one entity of exactly a quarter | 0.250, 0.278, 0.472 | 0.250, 0.250, 0.250 | 30 | 0 |
| one entity of 30% | 0.250, 0.314, 0.540 | 0.250, 0.250, 0.250 | 30 | 0 |
| one entity of 60% | 0.250, 0.453, 0.792 | 0.250, 0.250, 0.250 | 30 | 0 |
| one entity of 74.5% (the gate's `dominant_entity`) | 0.750, 0.895, 0.988 | 0.250, 0.250, 0.250 | 30 | 0 |
| one entity of 90% | 0.902, 0.948, 0.988; 4 runs stop | 0.900, 0.900, 0.900 | 0 | 30 |
| five entities of 12%, the rest of 5 rows | 0.250, 0.288, 0.367 | 0.250, 0.250, 0.250 | 0 | 0 |
| eight large entities and no other | 0.250, 0.305, 0.400; 2 runs stop | 0.250, 0.259, 0.275 | 0 | 0 |
| two of 40% and five of 4% | 0.400, 0.414, 0.440; 13 runs stop | 0.400, 0.400, 0.400 | 30 | 30 |
| sizes from a long-tailed law | 0.250, 0.258, 0.325 | 0.250, 0.250, 0.250 | 0 | 0 |
| classification, one entity of 40%, of class 1 | 0.250, 0.440, 0.647 | 0.250, 0.252, 0.253 | 30 | 0 |

"Stop" is `too_few_groups`. On the gate's `entities` dataset, where every
entity has five rows, the two rules give the same holdout and the same folds,
row for row, on 30 of 30 data seeds: its band and its split did not move.
With one entity of 74.5% the rule as built overshoots on every seed, which is
why the gate's dataset has that shape: at 60% it overshoots on 14 seeds of
30, with a holdout of 0.61 to 0.79 of the rows.

**Dates written as whole numbers (step 5, rule 2a).** Over 30 data seeds the
rule names no column of the 25 gate datasets that are not made for it (22,470
columns looked at, 570 of them of whole numbers) and none of the seven of
`examples/customers.csv`; on `day_numbers` it names `day`. On sixteen tables
made for the purpose, at 30 seeds each, it names every column of dates so
written (as integers, as floats with empty cells, as text of digits, one row a
day in order, month ends over forty years, two date columns) and no other
(identifiers of eight digits drawn at random, identifiers counting up from
20230101, whole numbers drawn between 19000101 and 21001231, years, `YYYYMM`,
seconds and days since 1970, cents, counts and post codes, dates with one
cell of 20231301, day-first numbers). A whole number drawn at random between
19000101 and 21001231 reads as a date with probability 0.037, so 100 of them
all do with probability below 1e-140.

**The panel warning on short panels (step 11; the fifth review, finding 2).**
Random walks on the same timestamps, each at a level of its own, with
`group_col=False`; every such table is a persistent panel. The warning fired
in this many of 30 tables:

| Series | 8 timestamps | 12 | 16 | 24 | 36 | 60 | 125 |
|---|---|---|---|---|---|---|---|
| 12 | 15 | 22 | 19 | 28 | 30 | 30 | 30 |
| 40 | 15 | 21 | 22 | 24 | 29 | 30 | 30 |
| 150 | 17 | 21 | 24 | 27 | 29 | 30 | 30 |

The cut-off was not changed. Until D63 this number decided whether such a
table stopped; it now decides a warning only, and the limit is stated in 11.

**A column whose levels are series (D66: measured, not built).** For a text
or whole-number column whose levels could be series, take 1 minus the squared
error of the previous value within a level over that of the table's own
baseline, on the training rows. Eight panels, of 8 to 125 timestamps, with
equal and with offset timestamps: 0.991 to 0.999 on every seed. One random
walk with a weekday, a month, a segment and a rating: below -1 for each. But
independent rows with a segment that only sets the level: 0.889 to 0.920 with
the levels four standard deviations apart and 0.996 to 0.997 at twenty, and a
weekly pattern over independent noise: 0.846 to 0.895. No cut-off separates a
column that names series from one that sets a level. Asking as well that the
previous value beat each level's own training mean by 0.5 names none of those
false cases, and misses the panels of 8 and 12 timestamps and the series that
return quickly to their level (0 of 30 each). On the gate's four datasets in
scope the only column named is `series` of `panel`, rightly; on
`examples/customers.csv` none of seven.

**The existing suite under D63 (D59, D65).** Of the 1,757 cases of the first
five passes, 1,435 leave at least one statement unsaid, and in 1,006 of them
(193 test functions in 39 files) a call would now stop: it reaches step 5
today and does not already stop there. Unloosened, the changed reference
fails 274 of the 1,747 counted cases, in 36 files, each of which makes such a
call itself or through a fixture it shares. The type matrix would
not fail: each of its 751 such cases accepts any named error, and would prove
nothing past step 5. With the 39 replacements of the test plan in 22 files,
the application as it stood fails 0 of 1,757 and the changed reference 0 of
1,757. For each of the 39 broken copies the suite caught before, the number
of failing cases is the same with the loosening as without it on the judge as
it stood, but for F6, which gains five (140 to 145); none loses a case.

**Each new gate check was seen failing before the reference was changed.** On
the reference as it stood: `statements.time_order_asked` and
`statements.entities_asked`, the run exited 0; `duplicates.group_on_features`,
8 of the 16 combinations had rows on both sides; `duplicates.group_no_skill`,
skill -0.808; `groups.holdout_bounded`, a holdout of 1,500 of 2,000 rows;
`time.date_numbers_seen`, the column `day` a feature. The 37 other checks
passed there, with the statements added. The application as built by the
fifth pass fails the same six and no other. All 43 pass on the changed
reference, and each new one fails on its broken copy in the self-test: F11 to
F14, 34 of 34 pairs of a check and the mode it names over 21 broken copies.

**No other gate value moved.** Between the judge before CP7 and after it, at
the gate's seed: the 23 datasets, the 37 checks with their 102 values, and
the 113 values the gate recorded are identical. Of the 15,142 values of the
29 runs that existed before, 69 moved, each because a change requires it: 27
command lines, which gained the statements; `input.group_col`, now `false`,
in 22 runs and `input.time_col` in 16, and the same two in the copy of the
result the API run prints; the text of the copies error on `dup_noise`, which
now says when each answer fits; and the text of the stop on
`time_blocks_unstated`. In the 24 runs that write a `profile.json`, and in
the API run, the key `validation.n_rows_with_copies` went and
`validation.n_rows_same_features` came, null in each. Three datasets, five
runs and six checks were added, last in their lists, so no seed moved. No
band was changed; one was added.

### 10.9 Measured for the seventh pass (D69 to D73)

Measured on 2026-11-22, on the reference as changed for this pass and on the
application as built by the sixth pass, fast profile, one core, tool seed 0
unless stated. Every script, with its command, its seeds and its values seed
by seed, is in `docs/measurements/CP8/` (D35).

**The date rule (step 5, rule 2a; D69, D72).** Seven forms were measured over
30 seeds on 21 columns that are dates, 26 that are not, and every column of
the gate's other datasets and of the README's table. *d* is the number of
distinct values that read as dates, *x* the number that do not.

| Form | Wrong on the 21 columns of dates | Wrong on the 12 controls of the sixth pass | Wrong on 14 code columns | Distinct values that are no dates needed to defeat it on `day_numbers` |
|---|---|---|---|---|
| every value a date (D66, as built) | 18 | 0 | 0 | 1 |
| 95% of the cells | 8 | 0 | 0 | 91 |
| *x* ≤ 2 | 1 | 0 | 6 | 3 |
| *x* ≤ 2 and *d* ≥ 5 | 1 | 0 | 0 | 3 |
| *d* ≥ 9 × *x* | 2 | 0 | 0 | 67 |
| *d* ≥ 9 × *x* and *x* ≤ 2 | 3 | 0 | 0 | 3 |
| **adopted: *d* ≥ 9 × *x*, or *x* ≤ 2 and *d* ≥ 5** | **0** | **0** | **0** | **67** |

The columns of dates: the gate's `day_numbers` (600 days, three rows a day),
clean and with one cell of `99991231`, of `0` and of `20240230`; `99991231`
in 5%, 30% and 60% of the rows; two sentinels and three; floats with gaps;
eight-digit text, with `0`, `99991231` and `00000000`; 96 and 12 month ends,
8 quarter ends and 5 month ends with one or two sentinels in 30% of the rows;
and the control of the sixth pass with one cell of `20231301`, which D69
reverses. A share of the cells is wrong on every column with its sentinel in
30% or 60% of the rows. Nine dates for each other value, alone, is wrong on
the two short columns (8 quarter ends and a sentinel; 5 month ends and two),
and at most two other values, alone, on three sentinels; the adopted rule is
the two together and is wrong on none. The controls: identifiers drawn at
random and counting up from 20230101, whole numbers drawn in the range of the
dates, years, `YYYYMM`, seconds and days since 1970, cents, counts, ages, post
codes, day-first numbers. The code columns: two, three and five distinct
eight-digit values of which one to four read as dates, as numbers and as
text. No form names any column of the 28 other gate datasets over 30 data
seeds, or of `examples/customers.csv`. Stated limits of the adopted rule,
shown in the same output: four quarter ends and a sentinel, and 26 days
beside three sentinels, are not named.

What a sentinel cost, and what the rule gives back, on `day_numbers` with both
statements `False` (the truth is skill about 0):

| `day_numbers` with | Application as it stood: `day` a date column | skill | Reference: `day` a date column | skill |
|---|---|---|---|---|
| nothing changed | 30 of 30 | −0.182 to +0.089 | 30 of 30 | −0.052 to +0.081 |
| one cell of `99991231` | 0 | +0.820 to +1.000 | 30 | the same as clean, run for run |
| one cell of `0` | 0 | +0.844 to +0.995 | 30 | the same |
| one cell of `20240230` | 0 | +0.820 to +1.000 | 30 | the same |
| 5% of the rows `99991231` | 0 | +0.004 to +0.458 | 30 | the same |
| 30% of the rows | 0 | −0.049 to +0.231 | 30 | the same |
| 60% of the rows | 0 | −0.183 to +0.119 | 30 | the same |
| `0` and `99991231`, one cell each | 0 | +0.832 to +1.000 | 30 | the same |
| three sentinels, one cell each | 0 | +0.829 to +0.995 | 30 | the same |
| 70 distinct values that are no dates (a stated limit) | 0 | +0.187 to +0.582 | 0 | +0.226 to +0.551 |

With the sentinel in many rows the column is a weaker feature on this table
(a third of its rows then say nothing of their block, and the trees read
32-bit floats, in which days next to each other merge once a value near 10⁸
has stretched the scale), which is why the harm falls from one cell to 60% of
the rows. The lead's own table gave 0.92 to 0.95 at 5%
(`docs/measurements/review-6/`).

**`duplicates="group"`: what it measures (step 7; D69 point 3).** 2,000 rows,
30 seeds, the reference.

| Combinations of feature values | Noise: skill under `"group"`, range (mean, sd) | Runs below −0.2 | Parity label: `"keep"`, mean | Parity label: `"group"`, range (mean) | Holdout units | Runs with an interval |
|---|---|---|---|---|---|---|
| 8, two crossed columns | −0.116 to +0.091 (−0.002, 0.049); 4 runs stop | 0 | +0.80 | −0.828 to +0.041 (−0.661); 16 runs stop | 2 to 3 | 0 |
| 16 | −0.082 to +0.070 (+0.007, 0.036) | 0 | +0.79 | −0.839 to +0.565 (−0.492) | 4 to 6 | 0 |
| 24 | −0.113 to +0.107 (+0.002, 0.054) | 0 | +0.80 | −0.818 to +0.630 (−0.246) | 6 to 8 | 0 |
| 48 | −0.138 to +0.127 (−0.008, 0.059) | 0 | +0.79 | −0.806 to +0.380 (−0.262) | 12 to 14 | 0 |
| 120 | −0.093 to +0.095 (+0.005, 0.054) | 0 | +0.79 | −0.574 to +0.524 (−0.074) | 29 to 34 | 30 on noise, 29 on parity |
| 8, 16, 24, a branch within a region | means −0.013, −0.005, −0.004; ranges within −0.105 to +0.090; with 8 branches 6 of the 30 runs stop | 0 | | | 3 to 8 | 0 |

On noise there is no bias at any number of combinations: the mean is within
0.013 of zero and none of 240 runs is below −0.2. "Stop" is `too_few_groups`,
with fewer than six combinations among the rows. The parity label is the
sixth review's worst case: the label is fixed by the combination, a model can
learn it where it has met the combination (`"keep"`), and knows nothing of
one it has not (`"group"`); with few combinations what it has learned of the
others even points the wrong way.

**The stop after a removed leak (step 8a; D69 point 2).** `few_valued` at
2,000 rows with a column that copies the label, `duplicates="group"`: the
application as it stood excluded the column and went ahead, at skill −0.943,
with no holdout row counted as a copy; the reference stops, with 585 of 585
holdout rows and 10 of the 16 combinations on both sides. With the copy made
distinct in every row both stopped already, by the count of copies. Under
`"keep"` and `"error"` neither changed.

**The fast profile's cap (step 6; D70, D72).** One entity of the size shown
and 300 of five rows, tool seeds 0 to 29:

| Rows of the large entity (share of the usable rows) | Application as it stood: left out by the cap | Reference |
|---|---|---|
| 500 (25%) | 0 of 30 | 0 of 30 |
| 1,000 (40%) | 12 | 0 |
| 1,500 (50%) | 21 | 0 |
| 1,900 (56%) | 28 | 0 |
| 2,000 (57%) | 30 | kept alone: `fast_profile_too_few_rows` on all 30 |
| 2,001 (57%) | 30 | `fast_profile_group_too_large` on all 30 |
| 2,500 (62%) | 30 | `fast_profile_group_too_large` on all 30 |

Left out, the run profiled the other 1,500 rows on every such seed. D70 as
first worded stops only the last two rows of the table; D72 keeps every
entity of a quarter or more. Two entities of 1,100 rows among 4,000 (each
27.5%, 2,200 together) stop with the same error; an entity of 2,500 rows
beside three small ones stops with `too_few_groups`, the full profile's own;
and a few-valued table of 40,000 rows under `duplicates="group"` with no
entity column runs on a sample of 2,000, as before.

**Each new gate check was seen failing before the reference was changed.** On
the reference as it stood: `time.date_sentinel_seen`, the column `day` a
feature; `duplicates.group_leak_stops`, `fast.large_entity_stops`, the run
exited 0; `fast.large_entity_kept`, 1,500 rows kept and 1,200 left out. The
43 other checks passed there. The application as built by the sixth pass
fails the same four and no other. All 47 pass on the changed reference, and
each broken copy of this pass fails the check that names it: F12b, F14b, F19,
F20 and F22 fail that check alone; F15 its two; F16 also `leak.excluded`,
`data.columns_accounted` and `uncertainty.reported` (skill −0.40 on
`signal_clf`); F17 also `leak.regression`, `model.noise_reg`,
`time.persistence_baseline` and `time.panel_previous_value` (0.648 on
`signal_reg`, against a band from 0.76); F18 also the two checks on dates
written as numbers; F21 also `output.same_at_any_n_jobs`.

**No other gate value moved.** Between the judge before CP8 and after it, at
the gate's seed: the 26 datasets, the verdicts and messages of the 43 checks,
and the 119 values the gate recorded are identical; seven checks gained the
failure mode they name. Of the 15,818 values of the 34 runs that existed
before, eight moved, each because a change requires it: the message of
`date_column_undeclared` on `day_numbers`, `messy` and
`time_blocks_undeclared`, the message of `same_features_grouped` on
`few_valued`, and the console summaries of those four runs, which print
them. Four datasets, four runs and four checks were added, last in their
lists, so no seed moved. No band was changed and none was added.

**The gate's launch settings (section 9; D72).** Seconds for one gate run on
the reference, three runs for each setting, alone on the machine; every
verdict the same in all of them:

| Start spacing, side by side | As the gate stood, 38 runs: full | per edit | With this pass, 42 runs: full | per edit |
|---|---|---|---|---|
| 0.5 s, 8 (until D72) | 22.6 | 17.3 | 29.0 | 20.9 |
| 0.25 s, 8 | 19.7 | 13.6 | 27.1 | 18.9 |
| **0.25 s, 16 (D72)** | **13.1** | **10.5** | **17.6** | **12.9** |
| 0.1 s, 16 | 12.4 | 8.4 | 16.8 | 12.4 |

The budget for a run on each edit is 20 seconds. With the four runs of this
pass the settings the gate had would be over it.

**The judge's two other tools (8.2), on the reference and on the application
as built by the sixth pass**, with nothing else on the machine. The battery
makes 794 tool runs: the 32 fast runs of the gate as they are, and 762 pairs
of a run and a change; 518 pairs make no sense and are left out, each with
its reason. The generated tables are the 1,000 of seed 20261122.

| Tool, run on | Holds, or agrees | Stated limit | Open (D73) | Fails, on neither list | Seconds |
|---|---|---|---|---|---|
| battery, the reference | 766 | 2 of 2 listed | 26 of 30 listed | 0 | 226 at 16 side by side |
| battery, the application | 667 | 2 | 28 | 97 | 193 |
| generated tables, the reference against itself | 987 | none is listed | 13 | 0 | 96 at 24 workers |
| generated tables, the application against the reference | 940 | 0 | 21 | 39 | 97 |

Every failure on the application is owned by a task of the seventh pass, and
none by anything else. The battery: 33 by the date rule (T55: `day_sentinel`
as it is and 29 of its pairs, and the three sentinels on `day_numbers`), 20
by the stop after a removed leak (T56: `few_valued_leak` as it is and 18 of
its pairs, and `few_valued` with a two-valued copy of the label), 44 by the
fast cap (T57: `large_entity` and `quarter_entity`, 22 each). The generated
tables: 27, 5 and 7 tables. A listed pair can hold on one side: four of the
30 hold on the reference (`signal_clf` with either extreme number,
`binary_numeric` and `messy` with 999999) and two on the application
(`noise_reg` with −999 in a feature and in the target). Of the 21 open
tables, 8 are forests under time order (none when the reference is run
against itself) and 15 an exact copy of the target left a feature (13 on the
reference alone); two are both.

The battery also found two faults in the reference itself, both mended in
this pass. On its first run: a date beyond the nanosecond range ended the
process (section 9). On its first run against the changed reference, one
pair on neither list: `few_valued_leak` with a column of ISO dates added,
where the message of the new stop named the excluded copy and not the date
column excluded beside it, which section 11 pins for every message of
`holdout_copies_in_training`. The reference was changed, and the plan gained
a test; the list was not touched.

**The changed reference against the 1,828 counted cases of the first six
passes** (the README's own tests apart): it fails eleven, all cases of one
test, `test_date_numbers.py::test_values_that_are_no_dates_leave_the_column_what_it_was`,
each a column of 200 days with one value that is no date, which D69 now calls
a column of dates. D59 has the tests stage loosen that test for those eleven
cases; with the prototype of the loosened test in place the reference fails
none. Nothing else decided in D69 to D72 contradicts a locked test: not the
stop after a removed leak, the fast cap, the two pinned readings or either
fixed text.

### 10.10 Measured for the eighth pass (D73, D74, D76)

Measured from 2026-11-23 to 2026-11-25: on a prototype of the reference that
carries each rule of this pass, on the reference as it stood, and on the
application as built by the seventh pass. Fast profile, one core, tool seed
0, and the 30 data seeds 1115 + 100*k* unless stated. The prototype, every
script with its command, and the outputs are in `docs/measurements/CP9/`
(D35). Its `output/` folder holds a table seed by seed for each part
(`a1_per_seed.txt`, `a2_per_seed.txt` with `a2_summary.txt`,
`a3_per_seed.txt`, whose last table adds its runs up, `a6_per_seed.txt`,
`gate_per_seed.txt`) and the output of each other script as it was printed:
`noise_scale.txt`, `order_reading.txt`, `order_strong.txt`, `a3_share.txt`,
`a3b_defeat.txt`, `extreme.txt`, `visits.txt`, `a5.txt`, `a5_messy.txt`,
`a6_cut.txt` and `a6_screen.txt`. The reference
of this pass is the reference as it stood with the prototype's rules written
into it. The copies of the target are counted on that reference itself, and
the previous value and the dominant entity were run again on it and gave the
numbers below.

**The previous value at repeated timestamps (step 11; D74 point 1).** Rows
written twice in a table under `--time-col` and `--no-entities`:

| Run | Rows repeated | Before: baselines | Before: skill | After: headline baseline | After: skill |
|---|---|---|---|---|---|
| `random_walk` | one | the training mean alone (one run of 30 stops with `no_features`) | +0.939 to +0.9996 | the previous value, 30 of 30 | −0.101 to +0.012 |
| `random_walk` | 1% | the same | +0.940 to +0.9996 | the same | −0.085 to +0.012 |
| `random_walk` | 10% | the same | +0.940 to +0.9996 | the same | −0.096 to +0.009 |
| `int_stamps` | one | the training mean alone | +0.960 to +0.9996 | the previous value, 30 of 30 | −0.190 to +0.005 |
| `int_stamps` | 1% | the same | +0.960 to +0.9996 | the same | −0.193 to +0.005 |
| `int_stamps` | 10% | the same | +0.961 to +0.9996 | the same | −0.251 to +0.006 |
| `flat_tail` | one, 1% or 10% | the training mean alone | −0.230 to −0.024 | the previous value, with an error of exactly zero | null, with `skill_undefined` |
| `panel` under `--no-entities` | none | the training mean alone | +0.772 to +0.958 (mean +0.893) | the previous value, 30 of 30 | +0.759 to +0.958 (mean +0.891) |

With nothing repeated, `random_walk` and `int_stamps` are what they were:
−0.100 to +0.012 and −0.182 to +0.005. On the panel the previous value is a
mean over twelve series at once: its squared error is 94.5% to 99.96% of the
training mean's (mean 99.0%), so the headline hardly moves; the lag
`level_prev` is excluded as a suspected leak on 30 of 30 seeds before and
after, and the `autocorrelated_panel_target` warning is raised on 30 of 30,
now with the baseline's name. With the entity column declared the same table
gives −0.023 to +0.006 (10.1).

**The leak screen: a copy of the target (step 8; D74 point 2).** One column
added to nine regression tables of the gate, 30 seeds each. On how many the
copy is excluded: before, by the screen as it stood; after, by the reference
of this pass (`a2_summary.txt`). Where the copy is not excluded after, it is
warned about on every seed that is left, and kept in silence on none:

| The column added | Random and grouped scheme, before | after | `random_walk`, `int_stamps`, `panel`, before | after | `dominant_entity`, before | after |
|---|---|---|---|---|---|---|
| an exact, a rescaled or a negated copy | 30 | 30 | 0 | 30 | 0 | 30 |
| a copy scaled by 1e-9 | 0 | 30 | 0 | 30 | 0 | 30 |
| a rescaled copy, 5 cells differ | 25 to 30 | 30 | 0 | 30 | 0 | 30 |
| 15 cells differ (1%) | 12 to 19 | 30 | 0 | 29, 28 and 26; the rest warned | 0 | 30 |
| 2% of the cells differ | 0 to 2 | 30 | 0 | 1 on each; 29 warned | 0 | 30 |
| one cell of the copy at 999999 | 27 to 30 | 30 | 0 | 30 | 0 | 30 |
| one cell of the copy at −999 | 28 to 30 | 30 | 0 | 30 | 0 | 30 |
| a rescaled copy, and one target cell of −999 | 5 to 13 | 30 | 0 | 30 | 0 | 30 |
| the square of the target, or its exponential | 30 | 30 | 0 | 0; 30 warned | 0 | 30 |

The random and grouped scheme are `signal_reg`, `noise_reg`, `leak_reg` and
`quarter_entity`. On `flat_tail`, under time order with a target that does
not trend, the screen as it stood excluded the exact copies on 30 of 30, the
copy with 5 cells altered on 4, and those with 15 cells or 2% altered on
none; the reference excludes each on 30 of 30. In none of these runs is
another column excluded, but for the lag of `panel` under `--no-entities`.
With the copy excluded, the skill of each table is in the range of the table
without it. Before, with the exact copy kept, the application reported
`dominant_entity` at skill 1.000 on 30 of 30.

**Noise on a copy, under time order (D76 point 2).** A rescaled copy of the
target with normal noise, as a share of the target's spread; excluded /
warned / kept in silence, of 30 seeds, and the headline:

| Noise | `random_walk` | headline | `int_stamps` | headline | `panel` | headline |
|---|---|---|---|---|---|---|
| 0.5% | 30 / 0 / 0 | −0.100 to +0.012 | 30 / 0 / 0 | −0.182 to +0.005 | 30 / 0 / 0 | −0.023 to +0.006 |
| 1% | 20 / 10 / 0 | −0.100 to +0.969 | 19 / 11 / 0 | −0.176 to +0.971 | 3 / 27 / 0 | −0.002 to +0.953 |
| 2% | 1 / 20 / 9 | +0.012 to +0.981 | 0 / 23 / 7 | +0.824 to +0.977 | 0 / 5 / 25 | +0.729 to +0.939 |
| 5% | 0 / 1 / 29 | +0.387 to +0.938 | 0 / 0 / 30 | +0.441 to +0.863 | 0 / 0 / 30 | +0.210 to +0.734 |

Up to 1% the copy is excluded or warned about on every seed; above it the
copy can be kept in silence, which is the stated limit of section 11
(`noise_scale.txt`). Under
the random and the grouped scheme the same copy with noise of 5% is excluded
on 30 of 30, with 10% on 27 to 30 (and warned about on the rest), and with
20% it is warned about on 30 of 30.

**The order reading (step 8; D76 point 1).** D74 first had each column read
with the chosen model for the warning; measured, that reading stayed silent
on 29 of 30 copies with 2% of their cells altered, on each of the three
tables, and on 27 to 30 of 30 curves. With the order reading the altered
copy is excluded on 1 and warned about on 29 of 30 on each table, and the
square and the exponential of the target are warned about on 30 of 30. It
adds no warning to a copy with noise of 5%. On 960 clean fast runs of the
gate it adds no warning and moves no number. A running total with its own
lag as a feature: the lag is warned about on 0 of 30. And on a feature that
is legitimately strong, under time order, with no copy in the table (drawn
afresh in every row, or a random walk the target follows; 50, 100 and 200
rows; a true R-squared of 0.90, 0.95 and 0.99), its two conditions hold on 0
of 30 tables in each of the 18 cells: the smallest share against the order
is 0.194, against a cut-off of 0.10. The first reading does speak there: at
an R-squared of 0.99 the feature drawn afresh is excluded on 30 of 30 tables
of 100 and of 200 rows, and at 0.95 it is warned about on 30 of 30; the
random walk at 0.99 is warned about on 14 and on 7 of 30.

**No clean table moves.** Over the 37 runs of the gate and 30 seeds, 36 runs
are identical before and after in skill, model, baselines, column roles,
warnings, rows and folds; `dominant_entity` is the one that changes, below.
No column of any regression table changes tier. The largest single-column
skill of a legitimate column rises from 0.610 to 0.651 under the fast
profile and from 0.590 to 0.657 under the full one, the line reading a
linear feature a little better than the tree; the largest of a lag on
`random_walk`, `int_stamps` and `panel` is +0.001.

**One extreme cell (step 11; D74 point 3).** One cell of −999 or 999999 in a
numeric feature or in the target, on six regression tables and three
classification tables of the gate:

| Runs | The cell's row is | Runs | Out of band | Named by the statement on the holdout | by the statement over the selection folds | by `extreme_value` |
|---|---|---|---|---|---|---|
| regression | in the holdout | 566 | 482 | 475 | | 482 |
| regression | among the training rows | 1,594 | 1,530 | 57 | 1,398 | 1,530 |
| classification | in the holdout | 141 | 0 | | | |
| classification | among the training rows | 399 | 289 | | | 289 |

The holdout statement alone is what CP9 began with, and it names 57 of the
1,530 runs in which the row is a training row: there the row bends the model
and carries no holdout error. Of those 1,530, a `largest_row_dominates`
warning of any kind is raised in 1,402. Every run out of band is named by
`extreme_value`. **What defeats the rows set aside (step 8).** With target
cells of −999 in a share of the rows, beside a rescaled copy of the target:
on `leak_reg` the copy is excluded on 30 of 30 tables with one cell and with
0.5% of the rows, on 14 with 1%, and on none with 2% or 5%; on `random_walk`,
where the row after a wild cell counts too, on 30 with one cell, on 8 with
0.5% and on none from 1%. No other column is excluded in any of those runs
(`a3b_defeat.txt`). On clean tables the largest row's share of the squared
error on the holdout, of the model and of the baseline, over 30 seeds
(`a3_share.txt`):

| Holdout rows | Normal errors: largest share | either above 0.5 | above 0.25 | t, 3 degrees of freedom: either above 0.5 | Log-normal: either above 0.5 |
|---|---|---|---|---|---|
| 25 | 0.381 | 0 of 30 | 11 of 30 | 2 of 30 | 14 of 30 |
| 50 | 0.306 | 0 | 2 | 4 | 14 |
| 100 | 0.132 | 0 | 0 | 3 | 9 |
| 250 | 0.066 | 0 | 0 | 1 | 8 |
| 1,000 | 0.032 | 0 | 0 | 1 | 3 |

On the gate's own clean regression tables the shares are 0.014 to 0.048.
Hence 0.5 and not 0.25.

**The cut-off of `extreme_value` (step 11; D76 point 3).** The ratio of a
value's gap to the spread of the ten distinct values after it, at cut-offs
of 20, 25, 30, 40 and 50:

- *planted cells.* One cell of −999, and one of 999999, in every numeric
  feature and every regression target of every gate table that finishes, 30
  seeds: named on every seed at all five cut-offs, with one exception. The
  smallest ratio outside `messy` is 119 (`int_stamps` with −999). On `messy`
  every planted cell is named at all five but −999 in `visits`, named on 0
  of 30 at all five: its smallest ratio is 1.59. With that cell `messy`
  scores +0.670 to +0.826 on 90 runs, the range of the table unchanged, in
  its band on 90 of 90;
- *clean columns.* No value is named in any of those columns as they are, at
  any of the five cut-offs; the largest ratio is 8.24 (`noise_reg`). None in
  `examples/customers.csv`; the largest ratio is 0.648;
- *long tails,* columns of 200, 2,000, 20,000 and 100,000 rows, 30 seeds
  each. Normal, exponential, Poisson, t with 3 degrees of freedom, Pareto of
  shape 2.5, log-normal with sigma 1, 1.5 and 2, and a rounded log-normal
  volume: none named at any cut-off; the largest ratio is 15, on the volume
  at 200 rows. Pareto of shape 1.5: named in 7, 5, 4, 1 and 1 of 120 columns
  at the five cut-offs; the ratios reached 27, 211, 36 and 24 at the four
  sizes.

So 30 has margin on both sides: it is twice the largest ratio of a column
that must stay quiet (15), and the smallest ratio of a planted cell that is
named at every cut-off, 51.8 for −999 in `spend` of `messy`, is 1.7 times
it.

**The whole-number identifier (step 5, rule 8b; D74 point 5).** Columns of
200, 2,000, 20,000 and 100,000 rows, 30 seeds; called an identifier by the
clause of D19 alone, and by the rule as adopted:

| Column | D19 alone | As adopted |
|---|---|---|
| consecutive, in file order; the same with 1% blank; with 3% or 30% of the rows gone, in order | 30 of 30 | 30 |
| consecutive, shuffled | 30 | 30 |
| consecutive, shuffled, with 1% blank; with 3% or 30% of the rows gone, shuffled | 0 | 30 |
| consecutive with one row repeated, 1% or 5% of the rows repeated, in order or shuffled | 0 | 30 |
| consecutive with 10% of the rows repeated; every row present twice | 0 | 0 |
| 60% of the records gone: in order; shuffled | 30; 0 | 30; 0 |
| increasing in steps of 1 to 3: in order; shuffled | 30; 0 | 30; 15 to 17 |
| increasing in steps of 1 to 10, of 7 or of 1,000: in order; shuffled | 30; 0 | 30; 0 |
| drawn at random, nine digits | 0 | 0 |
| a measure as it comes: salary, price in pence, traded volume, age, a count, a score, a measure with no repeated value | 0 | 0 |
| the same measures in a table sorted by them: age, price, count, score | 0 | 0 |
| salary, sorted: 200 rows; larger | 18; 0 | 18; 0 |
| traded volume, sorted: 200; 2,000; larger | 30; 10; 0 | 30; 10; 0 |
| a measure with no repeated value, sorted | 30 | 30 |

A second clause that asked for a quarter, or a tenth, of the range in place
of half called an unsorted measure with no repeated value an identifier on
30 of 30; with half, none. On the gate's `messy`, over 30 seeds: with the
rows shuffled, with one row repeated, and with 1% of the rows repeated,
`record_id` is `id_like` on 0 seeds by D19 alone and on every seed as
adopted; `visits` is a feature on every seed either way, and skill is in its
band on every run.

**The dominant entity (step 9; D74 point 6).** `dominant_entity`, one entity
of 1,490 rows and 255 of two, with `--group-col customer`: one fold trains on
10 rows on every seed.

| Selection | Linear model chosen, of 30 | Tree chosen | Skill with the linear model | with the tree |
|---|---|---|---|---|
| the reference as it stood: every fold scored, the best mean chosen | 28 | 2 | −0.011 to +0.003 | −0.872, −0.806 |
| the application as it stood | 28 | 2 | −0.011 to +0.003 | −1.128, −0.960 |
| the ten-row fold not scored (where CP9 began) | 28 | 2 | −0.011 to +0.003 | −0.872, −0.806 |
| **no choice (D74)** | **30** | **0** | **−0.012 to +0.003 (mean −0.004, sd 0.004)** | |

Leaving the fold unscored changes nothing because the four folds that are
left validate on ten rows in all; and in the leak screen it raises the
largest single-column skill of a noise column from 0.204 to 0.563. The floor
of 50 was placed with the small entities left among the training rows set to
10, 20, 30, 50, 100 and 200 rows: with every fold scored the tree is chosen
on 2, 0, 0, 0, 0 and 0 of 30 tables. The rule does not fire on
`quarter_entity`, `entities` or `few_valued`, whose smallest fold trains on
245 rows or more, and their 30 runs each are what they were. The band of
`groups.choice_not_made`, −0.03 to 0.02, is the mean of the last row plus or
minus more than 4.5 standard deviations, rounded outwards (10.1).

**The judge's two other tools (8.2), on the prototype.** The battery makes
1,016 tool runs: 1,010 hold, 6 are the stated limits of the four kinds, none
is open and none fails. The generated tables agree on all 1,000 tables of
seed 20261122 and on those of seeds 1 and 2: 3,000 tables, none open, none
failing. Of 585 generated tables that finish, none carries an `extreme_value`
warning, one a `largest_row_dominates` and three a `selection_not_made`.
Generated table 859 of seed 20261122 is the lag of section 11.

**The prototype against the suite as it stood:** seven cases fail, and each
pins the previous value as it was before D74:
`test_guard_review5.py::test_m23_the_panel_warning_starts_just_above_one_half`
(two cases), `test_metrics.py::test_f8_previous_value_refuses_repeated_keys`,
`test_panel_stop.py::test_the_statement_lets_the_run_go_ahead_as_before`,
`test_time_pipeline.py::test_panel_uses_training_mean_and_flags_persistence`
(two cases) and `test_whole_numbers.py::test_missing_and_repeated_integer_stamps`.
D59 has the tests stage loosen them. `tests/test_judge_tools.py` is loosened
too, to accept exactly the failures the plan of this pass lists, and a
strict test of the two tools is owned by the pass's last task (D74 point 7).

### 10.11 Measured for the ninth pass (D77, D78, D80, D81)

Measured from 2026-11-25 to 2026-11-26 in the harness session of CP10. The
scripts, the seeds and a per-seed table for each set are in
`docs/measurements/CP10/` (D35), with a README that gives each command. Every
rule was measured first on a prototype, a copy of the reference as it stood
with one switch for each proposed rule, and then on the reference as changed:
on every set below the two give the same output, record by record (section 0
of that README). Data seed *k* of a gate table is the gate's base seed 1115 +
100 × *k*, *k* = 0 to 29; the tool's seed is 0.

**A. What the headline rests on (step 12a).**

- *The spread over shuffles.* On twenty gate tables with two columns that give
  the target only together, one shuffle's fall for the weaker of the two had a
  standard deviation of 0.016 to 0.049 in a classification and 0.04 to 0.24 in
  a regression, where the falls are 0.22 to 2.0. Five shuffles are the mean of
  five draws: on none of 6,000 draws per table did the weaker column's mean
  fall below 0.05 where its fall is above it (D78 point 7).
- *The cost,* at 100,000 rows by 100 columns, full profile, all 64 cores (D16):
  classification 194.6 seconds before and 218.2 after, regression 222.0 and
  243.5; the statement 21.8 and 21.5 seconds of it. A forest predicts on one
  thread, so a chosen forest's 495 predictions take 214 to 357 seconds one
  after another and 21 to 34 side by side: they are spread over the cores.
- *Two columns that give the target only together* (`a` = the target plus a
  noise of its spread, `b` = that noise), added to the gate's tables, 30 seeds
  each. Under the random and the grouped scheme, both tasks, the fast and the
  full profile: skill 1.000, the warning raised and both columns named on 30
  of 30 seeds of each of fifteen runs, and of `random_walk`, `int_stamps` and
  `panel` under the full profile. Under time order and the fast profile (D78
  point 2): skill 0.68 to 0.995, at 0.98 or more on 0 to 2 of 30, and both
  columns named in the list on 30 of 30 of `random_walk`, `int_stamps`,
  `panel` and `walk_repeated`. On `imbalanced`, 5% of one class, `a` alone
  ranks the rare class almost perfectly: it was excluded on 9 of 30 seeds,
  and on the other 21 skill was 1.000, the warning raised and only `a` named,
  `b`'s fall being 0.001 to 0.015. On `flat_tail` skill has no value (D36).
- *The gate runs that gain the warning* (30 seeds): `near_leak` on 27 and the
  undeclared `time_blocks` on 29; at the gate's own seed, `time_blocks_undeclared`
  alone. No noise table of the gate reaches 0.98 on any seed.
- *Copies (D78 point 3, D80 point 4).* Each copy's fall as a share of the
  column's fall alone, 30 seeds:

  | Copy | Linear | Forest | Boosting |
  |---|---|---|---|
  | exact, once or twice | 0.97 to 1.06 | 1.00 to 1.14 | 1.00 |
  | rescaled, 2 × f + 3 | 0.97 to 1.05 | 1.14 (1 table) | |
  | negated, −f | 0.97 to 1.05 | 1.00 to 1.11 | 0.99 to 1.00 |
  | a text column with its levels renamed | 0.78 to 1.63, mean 1.02 | | |

  In every case the copy and its column hold the same three numbers. Found by
  their loaded values, as first proposed, a rescaled copy was shuffled alone
  and each of the two showed 0.11 to 0.38 of the fall (mean 0.25).
  *A column and another that carries the same information,* a copy of `f1`
  with noise of 5% or 20% of its spread: `f1` fell on average by 0.37 to 0.98
  of its fall alone, the noisy copy by 0.01 to 0.28; at least one of the two
  named on 23 to 30 of 30, both on 0 to 27.
- *The floor of the list (D80 point 1).* Seeds of 30 on which the list names
  any column:

  | Gate run | at 0.05 alone | at the floor of D80 | the floor |
  |---|---|---|---|
  | `noise_clf` | 3 | 0 | 0.091 to 0.143 |
  | `noise_reg` | 0 | 0 | 0.118 to 0.182 |
  | `imbalanced` | 13 | 1 | 0.050 to 0.254 |
  | `time_blocks` | 20 | 0 | 0.157 to 0.261 |
  | `time_blocks_gap` | 21 | 1 | 0.177 to 0.251 |
  | `entities` | 17 | 1 | 0.170 to 0.292 |
  | `full_noise_small` | 18 | 0 | 0.211 to 0.242 |
  | `few_valued` (no interval) | 5 | 0 | 0.050 to 0.095 |
  | `day_numbers` | 13 | 2 | 0.082 to 0.117 |
  | `day_sentinel` | 10 | 1 | 0.078 to 0.115 |
  | `dominant_entity`, `quarter_entity` | 0 | 0 | 0.050 |

  The lag stays named on 30 of 30 seeds of `random_walk`, `int_stamps`,
  `panel`, `walk_repeated`, `walk_copy` and `walk_copy_cell`. On
  `walk_late_cell` it was named on 10 and is now named on none: the one
  holdout cell of 999999 makes the skill interval about 4e9 wide, and
  `extreme_value` and `largest_row_dominates` name that cell. *The stand-in*
  was measured on 12 kinds of noise table with no interval (20 entities of 25
  rows, fewer than 30 in the holdout; 100 timestamps of 5 rows, 25 in the
  holdout), both tasks, 30 seeds: a bootstrap of the holdout rows named a
  column on at most 1 of 30; a fixed 0.10 on up to 9 of 30, 0.15 on up to 5.
  With signal, and with the two columns of above, every candidate named them
  on 30 of 30.
- *The carrier pairs of the battery (8.2; D81).* Of 146: excluded 103, warned
  about by name 2, named by the near-perfect warning 20, named in the list 7,
  the headline within the unperturbed run's floor 8, lowered by more than it
  5, and `flat_tail:two_columns_together`, where skill has no value (D36).
  The five that lower it are coded copies under time order (text on
  `random_walk`, `walk_repeated`, `walk_copy`, `walk_copy_cell`; numbers on
  `walk_copy_cell`), by 1.46 to 907 in skill. Read with each pair's own floor,
  or in both directions, six pairs failed; read as D81 has it, none. The table
  of every pair, with its lift and both floors, is in the README.
- *The one-feature run of the gate* (`result.rests_on_recomputed`): the
  reported shuffled score of `level_prev` on `random_walk`, in standard
  deviations of the mean of five shuffles from its exact mean, −1.46 to +3.40
  over 30 seeds; over five one-feature runs of the gate, 150 in all, |z| at
  most 3.40 and above 3 once. F29, which shuffles nothing: −43.1 to −40.3.

**B. The reading by levels (step 8).**

- *Coded copies of a regression target,* as text with labels in random order,
  as text in the target's order, and as a numeric code in random order, 30
  seeds each, excluded / warned: under the random scheme (three runs) 8 bands
  0 / 270 and 16, 24, 30, 40 and 60 bands 270 / 0 each; beside a quarter
  entity, 8 bands warned on 90, 16 bands excluded on 87 and warned on 3, 24
  and up excluded on 90; beside a dominant entity, 8 bands warned on 78, 16 on
  33 excluded and 51 named, 24 and 30 bands 69 excluded and 21 named, 40 bands
  87 and 3, 60 bands 90 excluded. Under time order on the walks
  (`random_walk`, `int_stamps`, `panel`, 90 tables each count): 8 to 30
  bands excluded on none and warned about on 0 to 3, named in the list on 130
  to 150 of 270; 40 bands warned about on 24; 60 bands warned about on 87 and
  excluded on 3. Wherever a banded copy on a walk was named by nothing it
  lifted the headline by at most +0.019. On `flat_tail`, a time-ordered
  target that does not wander, 8 and 16 bands were warned about on 90 of 90
  and 24 and up excluded on 90 of 90. *Two to eight bands* (D80 point 3), text and numeric code
  together: under the random scheme (180 tables a count) 2 bands named in the
  list on 180, 3 on 134, 4 on 172, 5 warned on 58 and named on 122, 6 to 8
  warned on 180; level readings 0.61 to 0.66 at 2 bands, 0.84 to 0.88 at 4,
  0.90 to 0.96 at 6 to 8. Beside a quarter entity 5 bands warned on 16 of 60
  and 6 to 8 on 60; beside a dominant entity 6 to 8 bands warned on 22 to 52
  of 60, readings 0.39 to 0.97. A banded copy that nothing named lifted the
  headline by at most +0.037 over about 1,500 tables.
- *Codes of a class,* text or numeric, of which every level holds one class
  (10, 40 and 100 levels), under the three schemes: excluded on 1,260 of
  1,260 tables.
- *Must not be excluded,* 30 seeds under each of the three schemes (90): an
  honest column of 10, 24 and 60 levels that explains 50% or 70% of the
  target, as text or numbers: excluded on none and warned about on none; at
  90%, warned about on 1 to 37 of 90 and excluded on none. Noise of 10, 60
  and 300 levels; a column of two to four rows a level at 0%, 50% and 90%;
  every column of every clean gate dataset (10,110 columns); and
  `examples/customers.csv` (largest level reading 0.358): excluded and warned
  about on none. *Where the two meet,* by the rule as written: an honest column
  that explains 98% is excluded on 7 to 83 of 90 tables and warned about on
  the rest, and one of 99% on 90 of 90; a text column of two to four rows a
  level that explains 99% is excluded on 87 of 90.
- *The floor of the reading (D78 point 5).* With unseen levels not scored and
  no floor, regression noise columns never read 0.90 or more at any number of
  scored rows (at most 0.63, at 5 to 9 rows). Classification noise read 1.000
  when the rarer class had one to four scored rows, at most 0.867 at five to
  seven, and 0.74 or less from ten. With the floor of 20 rows and 10 of each
  class, none of 16,836 noise columns was excluded or warned about (largest
  reading 0.737). An unseen level given the baseline's prediction, as first
  worded, failed 24 battery pairs.
- *The smallest changes that defeat the reading:* time order, where the
  holdout's levels are not the training rows'; four bands or fewer, which read
  like an honest column of that strength; and a code that names an entity
  each of whose rows has one target value, which is excluded with the
  `group_col` sentence (D78 point 6) and is indistinguishable from a coded
  copy.

**C. The order reading without the tie fault (step 8).** Share against the
order, 30 tables each, of columns of 25, 40, 100 and 400 distinct values at
1,125, 20,000 and 100,000 training rows:

- *Noise, and a weak column (5% and 20% of the target):* as built (ties in the
  target's order) warned about on 30 of 30 wherever values repeat; the pairs
  form on none, shares 0.475 to 0.500. One point for each distinct value, the
  mean target, warned about an honest column that explains 5% on 23 of 30 at
  100,000 rows and 25 values, and on 18 of 30 one that explains 20% at 20,000
  rows: it was not adopted.
- *Quiet:* noise of 5, 10, 40, 100 and 400 values and noise rounded to one and
  two decimal places, beside a target with signal in other columns, on nine
  regression runs: 0 warnings in 1,890 runs; 10,110 clean gate columns, of
  which none has both conditions hold (the smallest share 0.457); the CP9
  small-table cells as before; `age` and `s6` of the diabetes table are no
  longer named.
- *Still warned about, under time order (`random_walk`, `int_stamps`,
  `panel`), 120 tables each, excluded / warned / named in the list / nothing:*
  a copy with 2% of its cells rotated 33 / 87 / 0 / 0; its square 30 / 90 / 0 /
  0; its exponential 30 / 90 / 0 / 0. Rounded to 40 distinct values: the
  square 30 / 90 / 0 / 0, the copy with 2% rotated 30 / 82 / 7 / 1, the
  exponential 30 / 84 / 5 / 1, the exact copy 30 / 89 / 1 / 0; to 100 values
  the exponential 33 / 86 / 0 / 1. Under the random and the grouped scheme
  every one of them is excluded. A copy with noise of 5% of the target's
  spread is the stated limit of D76, and is now named in the list on 89 of
  90.

**D. A copy with a handful of cells changed (step 8).** 1, 5 and 15 cells of
1,500 changed by 0.1, 1, 5, 20 and 1,000 times the target's typical step (time
order) or spread, by a factor of 1.5, and to another row's value, on the
gate's regressions and on long-tailed tables, 30 seeds each: under the random
and the grouped scheme excluded on every table before and after; under time
order, with 15 cells changed, excluded on 98 to 115 of 120 and warned about on
the rest, before and after. On long-tailed targets (log-normal, σ 1.0 and
1.5), where the tail marks more than 1% of the rows: the copy with 5 cells
changed by 20 spreads was excluded on 0 of 30 before and on 30 of 30 after,
under the random and the time-ordered scheme alike; with 15 cells, on 20 to 30
of 30. Without the median baseline, noise columns were excluded beside a
target with 1.2% to 1.5% of its cells set to −999 or 999999 (186 of 2,430
tables); with it, on none. No other column was excluded on any table, before
or after.

**E. A large time-ordered holdout (step 7).** On tables whose last timestamp
holds 0.2, 0.26, 0.3, 0.34, 0.4, 0.45, 0.5, 0.55, 0.6 and 0.7 of 1,000 rows
(5 seeds each), the holdout is that timestamp, and the warning was raised on
every table from 0.5 up and on none below. On 33 tables of 8 to 40 equal
timestamps of 40 rows the holdout holds 0.25 to 0.33 of the rows, and the
warning was never raised; nor on any run of the gate before this pass, over
30 seeds.

**The gate at its own seed.** No value of an older run moved: compared with
`docs/measurements/CP2/long_rows.py compare` on every recorded value of every
check, before and after (the README of CP10). The one run that gains a
warning at the gate's seed is `time_blocks_undeclared`
(`near_perfect_headline`).

### 10.12 Measured for the tenth pass (D85, D88)

Measured in the harness session of CP11. The scripts, the seeds and a
per-seed table for each set are in `docs/measurements/CP11/` (D35), with a
README that gives each command. D85 point 4 left four things to be settled
from measurement when the change was written; D88 settles them, and what
follows is the evidence and the reasoning for each ruling. Data seed *k* of a
gate table is the gate's base seed 1115 + 100 × *k*, *k* = 0 to 29; the
tool's seed is 0. The long proofs of the pass (the gate's self-test, the
mutation check, the battery, the generated tables and the two slow gate
checks) could not be run in the session that wrote it, which had two cores
(D88, "Consequence"). They were run afterwards on GitHub's runners (D89),
and all passed: the last paragraph of this section has the results.

**A. The task rule (step 4; D88 point 1).** Text, and every other type that
is not numeric, can only be classes, so a target of that kind with three or
more values is a classification by the rule. A numeric target of 3 to 20
values could be classes or a quantity: a rating of 1 to 7 is as often a
quantity, and D4's "the tool must not guess" stands, so it still stops with
`task_ambiguous`, and the message now names both declarations. The gate's
`ambiguous_target`, a whole-number rating of 1 to 7, still stops, so
`task.ambiguous_stops` is unchanged. No third value of `task.type` was made:
the caller declares `classification` with any number of classes, and the
number is `task.n_distinct`. `roc_auc` was not kept as the metric's name: the
mean over the classes is another measure, and a reader of `headline.metric`
alone must be able to tell.

**B. The metric and what is written (steps 11 and 12, 5.1, 5.2; D88 point
2).** The mean of the classes' ROC AUC against the rest, each class counting
equally, keeps the scale of D5: skill 2 × score − 1, 0.5 by chance. Weighting
by the classes' shares was rejected in D85, since the common classes would
decide the headline (F36 is that weighting). Each pair of classes in turn
was rejected in D85 as harder to read class by class; what it would add is
measured below. `y_pred` as the
most probable class was rejected: the same column would hold a probability
in one run and a label in the next; the file carries one probability per
class instead, so the gate recomputes every class score and the headline
(5.3, rules 22 and 23). The multiclass p-value compares a mean of several
rank ratios, so a tie is a tie within 1e-12 × max(1, |observed skill|).

- *The bands of the two new checks,* over 30 seeds, on the reference and on
  the application, as 10.1 derives the older ones:

  The reference: `signal_multi` 0.626 to 0.780 (mean 0.718, sd 0.038), with
  `west` the highest class on 30 of 30; `noise_multi` −0.061 to +0.063
  (−0.005, 0.033). The application: 0.642 to 0.794 (0.723, 0.041), `west`
  the highest on 30 of 30; −0.110 to +0.071 (+0.001, 0.041). Each band is
  the reference's mean ± 4.5 sd, rounded outwards: 0.54 to 0.89 and −0.16 to
  0.15. The application's lowest values lie 0.10 and 0.05 inside them; its
  spread on `noise_multi` is the wider, and its own mean ± 4.5 sd would
  reach −0.18 to 0.19. On `noise_multi` the two chose a different
  configuration on 14 of the 30 seeds: which rows a random split takes is
  open (section 11).

- *What the broken copies of the pass give on those runs* (F36, F37, F42 on
  `signal_multi`, F1 on `noise_multi`):

  F37: skill −0.077 to +0.053, and `west` the highest class on none of 30.
  F1 on `noise_multi`: +0.553 to +1.000 (1.000 on the 17 seeds where the
  tree is chosen). F36 reports a score 0.024 to 0.047 below the plain mean
  of the class values recomputed from `predictions.csv`, on 30 of 30; its
  skill, 0.537 to 0.732, is inside the band on 29 of 30, so it is
  `multi.headline_recomputed` that catches it, not the band. F42 writes
  `row,y_true,y_pred` on 30 of 30, and no class value can be recomputed.

- *What the class scores show, and what they do not* (D85 point 2), on
  tables of three classes where one is easy to pick out and the other two
  are drawn alike, 30 seeds, both packages (`e_headline.py`). Where the easy
  class is the rarest, the other two have a class skill of 0.14 and 0.24,
  and the class scores show that they cannot be told apart. **Where the easy
  class is the commonest (60% of the rows), they do not:** the two classes
  that are drawn alike have a class skill of 0.755 to 0.886 and of 0.391 to
  0.729, because each is scored against all the rest, and the rest is mostly
  the easy class; the headline skill is about 0.8. Scored against one
  another on their own rows the two give −0.33 to +0.32, about nothing,
  which the tool does not report. So the class scores answer D85 point 2
  only in part: a stated limit (section 11), and the reading of each pair of
  classes in turn, which D85 rejected, is what would show it.

- *Binary and regression runs are unchanged.* Every gate run of two classes
  or of a regression, compared file for file before and after the pass
  (`compare_runs.py`), differs only in `meta.timing`, the new key
  `headline.class_scores`, null, and the end of the
  `whole_number_regression_target` message:

  45 runs of the application's fast gate, before and after: in 35 the
  `predictions.csv` is the same byte for byte and `profile.json` differs
  only in what is named above; 10 stop with the same error. Three runs of
  the full profile, made again at the end, are the same too
  (`full_noise_small`, `full_signal_clf_j1`, `full_signal_reg_j1`); the run
  at four jobs does not finish in the gate's 180 seconds on two cores,
  before or after. The reference's older runs are the same too (its 44 fast
  runs, apart from the folder in `input.source`).

**C. A class below the floor, and a class missing from a side (steps 6 and
7; D88 point 3).** Below the floor of 10 rows the run stops and names the
classes; nothing is dropped or merged, since either changes the question
without the caller's say (F38 is the silent drop). A class with no row in the
holdout or in the training rows stops the run with `class_missing`: the
average over the classes the holdout holds would silently be a headline about
fewer classes, where the binary rule is a stop (F41). A fold or a resample
that lacks a class is not scored. The fast profile's cap stays a simple
random sample: a stratified cap would change the rows of every binary run.

- *How often a fold or a resample lacks a class,* by the size of the rarest
  class, under each scheme:

  Three classes on 1,000 rows, the rarest with 10 to 100 rows, 30 seeds,
  both packages (`d_rare_class.py`). *Random scheme:* every run finishes,
  with five folds scored and an interval; of 200 resamples 161 to 195 are
  used at 10 rows, 184 to 194 at 12, 193 to 199 at 15, and all 200 from 50
  rows; the interval on skill is 0.15 to 0.17 wide at the median, against
  0.12 with balanced classes; `small_holdout` is raised on every run.
  *Time order,* the rare rows on days drawn at random: `class_missing`, for
  the holdout, on 2 of 30 at 10 rows and on 1 at 12; a run that goes on
  scores 2 to 5 folds, and three runs of the application and two of the
  reference have no interval, fewer than half of the resamples holding
  every class; from 15 rows every run finishes. Such a run can finish with
  one holdout row of the rare class, and that row then decides a third of
  the headline. *Grouped scheme,* entities of five rows: at 10 rows, two
  entities, every run stops with `class_missing`, no fold holding the class
  on both sides; from 12 rows every run finishes, with 2 folds scored at 12
  and 15 rows, 3 at 20, 4 at 30 and 5 from 50.

**D. The leak screen (step 8; D88 point 4).** Each reader gives a
probability for each class and is scored by the same macro skill, against the
same 0.98 and 0.90. A tree of one split has two leaves and cannot rank three
classes, so the direct reader becomes a tree of as many leaves as there are
classes. The reading by levels keeps its floor for each class. Rule 1 asks for
one class above 95% and another below 5%. The class reading warns and
excludes nothing: one class that an honest column separates cleanly is
common, as a species by one measurement, and the binary rule's cost is not
worth paying once per class.

- *Exact copies and codes of a multiclass target* (a numeric code, a code of
  many levels, a copy of a class with fewer than five rows in a fold),
  excluded over 30 seeds:

  With three classes in shares of 30, 60 and 10, and with four balanced
  classes, each of these is excluded by `predicts_target` on 30 of 30, in
  both packages (`a_excluded.py`): an exact numeric copy, in class order or
  not; the class as text labels; and the class as a text code of 40 levels
  on 400 rows or of 150 on 1,200. A number filled in for one class only is
  excluded by `missing_by_class` on 30 of 30, whichever class it is. **A
  copy that is not exact is a limit, as with two classes:** with 1% of its
  cells changed to another class it is excluded on 16 to 24 of 30 and
  warned about on the rest; with 2% it is warned about on 30 of 30; with 5%
  it is warned about on 26 to 30 and kept with no word on 3 or 4 of 30
  (three classes, macro skill 0.886 to 0.900, just under 0.90). Rule 1 at
  96% and 4% excludes on 16 to 30 of 30, the shares of the training rows
  falling on either side of its two cut-offs; at 90% and 10% the column is
  kept with no warning on 30 of 30.

- *A column that gives one class away* (`west_flag` and its like): its macro
  skill, the class skill, and how often it is warned about:

  An exact 0/1 flag of the rarest, of a middle or of the commonest of three
  classes on 1,000 rows has a class skill of 1.000 and a macro skill of 0.41
  to 0.86: kept, and warned about by the class reading with its class named,
  on 30 of 30, under the random scheme and under time order, in both
  packages (`b_class_flags.py`). **The reading is sharp at 0.98:** with 1%
  of the flag's cells flipped it is warned about on 1 to 16 of 30, most
  often for the rarest class; with 2% on at most 2 of 30 (some at a class
  skill of 0.975 to 0.978); with 5% on none (class skill 0.79 to 0.95).

- *Honest and noise columns beside a multiclass target:* how many are
  excluded or warned about, by each reading, the class reading among them:

  Twelve honest and noise columns beside three and beside four classes, and
  300 noise columns beside four balanced classes: none is excluded or warned
  about on any of 30 tables, in either package; the largest class skill of
  a noise column is 0.20 (`c_honest.py`). **The price of the class
  reading:** an honest column that sets one class *d* standard deviations
  apart from the others is warned about, never excluded: at *d* = 3 on no
  table; at 4 on 3 to 11 of 30; at 5 on 16 to 30 of 30, the fewest for the
  rarest class; at 6 and 8 on 29 or 30. Beside a class of 10 to 15 rows the
  honest `f2`, 2.5 standard deviations apart, is warned about on 1 or 2 of
  30.

- *The p-value on noise.* Four balanced classes of noise, 30 seeds, four
  tables: a p-value under 0.05 on 4 of 120 runs (`e_headline.py`).

- *With two classes the mean is the binary value* (D85 point 1): on 30
  tables of two classes, `roc_auc_ovr` of the two columns `1 − y_pred` and
  `y_pred` against `headline.score`: no difference at all on any, in either
  package, and the two class values are equal (`e_headline.py`).

- *The application against the reference* on every table of this section
  (`g_agreement.py`): under time order, 240 runs, the two agree on the
  outcome, the task, the rows, every role and leak rule, the warnings, each
  column's skill in the screen, the headline score and skill, the chosen
  configuration, the folds and the class scores; their intervals differ, the
  resamples' stream being open (section 11), and on one run that tips the
  half rule: 97 of 200 resamples used, so no interval, in the application,
  and an interval in the reference. Under the random and grouped schemes,
  870 runs, the outcomes and the row counts agree on all, and 84 runs differ
  in 197 columns that lie near a cut-off, the rows of the split being open.

**E. The grouped scheme (step 7; D88 point 5).** A unit counts with the class
most of its rows hold, the last in class order among equals, which with two
classes is the positive class on a tie, as before; and the holdout is drawn
once for each class in class order from the one generator, which with two
classes is the same two draws. So a binary grouped split is unchanged row for
row (B), and every class is drawn for (M70, M71).

**F. Run time (section 9; D88 point 6).** One fit and one prediction of each
family's default configuration, on one thread, on 2,000 and 5,000 rows by 20
columns, measured by `time_by_classes.py`; the full table is in section 9. On
5,000 rows boosting took 0.23 seconds with two classes, 1.09 with five, 4.96
with twenty and 13.16 with fifty; the linear model at most 0.07 and the tree
at most 0.14 at any number; the forest 1.20 with two and 2.80 with fifty. So
the cost of many classes is boosting's, under the full profile alone. No cap
follows: any number would be arbitrary, and the fast profile has no boosting.

**The gate at its own seed.** Each new run was added last, so no seed of an
older one moved:

At the gate's seed every older fast run of the application gives the same
files after the pass as before it (B): the fast gate passed 58 checks before
and passes 65 after, the seven more being the new runs. On two cores it
takes about 42 seconds, 35 before. Of the two slow checks,
`model.selection_full` passes; `output.same_at_any_n_jobs` cannot on two
cores, before or after. The self-test was not run in the session of the
pass (D88): the nine new pairs of a check and its mode were each seen to
fail by hand, on a copy of the reference with that one fault. The mutation
check was run on the good reference and the 19 new variants: none of 2,327
tests fails on the good one, and each variant fails at least one; the 113
older variants were not run again (`docs/measurements/CP11`).

**The long proofs, on GitHub's runners (D89), 2026-12-12**, Linux, 4 cores,
Python 3.12 and the pinned libraries, by the workflow `Long proofs`
(`docs/measurements/CP11/reports/long_proofs_github.txt` has each job's
verdict lines). The suite: 2,368 passed, the four files that run the judge's
two other tools left out, and no other. The full gate: 67 of 67 checks, the
two slow ones among them, in two minutes. The gate's self-test: 51 broken
copies, each caught by a check that names it; 67 of 67 pairs of a check and
its mode seen failing; the good copy passing twice with the same results;
it took 1 hour 36 minutes on one runner and 2 hours 45 on another, where the
full gate took 54 and 98 seconds. The mutation check, in eleven shards of
twelve variants: each of the 132 variants fails at least one test, and the
good reference none of 2,327. The battery: 1,725 tool runs; 1,718 pairs
hold, 7 are stated limits, none is open, none fails. The generated tables:
1,300 of 1,300 agree with the reference. These timings are of GitHub's
runners, not of the owner's machine.

---

### 10.13 Measured for the eleventh pass (D90)

The pass asserts no band, so there is no range to derive. What was measured
is what its structural checks rest on. Session of 2026-12-15, a two-core
Linux machine with the pinned libraries; reports and scripts in
`docs/measurements/CP12/`.

**A. A column the caller excluded is, to every fit, a column that is not
there.** Before the pass was built this was measured on the application as
it stood, with a column the rules exclude (a whole-number identifier, first
in the table) in place of one the caller excludes: `predictions.csv`, the
score and the chosen model were identical with the column and without it,
under the fast profile. The step 12a values were not: a column's shuffles
are drawn from a stream that depends on its position in the table, as they
always were (11). Hence `roles.excluded_reaches_no_model` compares the
predictions, `headline.score`, `headline.baseline_score` and
`headline.model`, and nothing of step 12a. As built:

| | `roles_excluded` | `roles_dropped` |
|---|---|---|
| reference: score, baseline, model | 5.064981131789334, 5.025625065166457, `linear-0` | the same |
| application: score, baseline, model | 5.184015884187971, 5.144835531655346, `linear-0` | the same |
| `predictions.csv` | | byte for byte that of `roles_excluded`, on each side |

The two sides differ from one another, as two correct builds may: they hold
out different rows from one seed (11). With `f1`, which carries all the
signal, the same table scores a skill of 0.817 on the reference; without it
skill is about zero (−0.008 on both sides), so a build that records the
exclusion and still hands `f1` to the models (F43) differs in 300 of 300
holdout rows.

**B. What the datasets hold without `roles`, on the reference.** `roles_leak`:
`copy_a` and `copy_b` are both excluded by `predicts_target`. `roles_codes`:
`batch` is `datetime` by rule 2a, `row_id` is `id_like` and `opened` is
`datetime` by rule 4. So each override of the gate overrules a verdict the
tool really gives. With the overrides: `roles_leak_kept` has a skill of
0.999995 on the reference and 0.999996 on the application, with the
near-perfect warning naming `copy_a`; `roles_codes_in` a skill of 0.628 and
0.665. Neither is asserted.

**C. The invariant.** Every fast run of the gate that existed before the
pass (49 run folders) was compared before and after, on the application and
on the reference: `predictions.csv` byte for byte, and `profile.json` after
`meta.timing` and the new key `input.roles` were taken out. No difference on
either side, and `input.roles` is `{}` in each. The 47 older dataset files
are byte for byte what they were.

**D. The broken copies.** Each of F43 to F49 fails the gate check that names
it, proven by hand with `--only` (the self-test takes hours on two cores);
F45 also fails `roles.leak_kept_and_named`, and no other broken copy of the
seven fails another of the seven checks. The twenty-four new variants (F43 to F49, M82 to M98) and the good
reference were run against the pass's six test files, 274 tests: the good
reference fails none, and each variant fails between 2 and 37, the tests
named for it among them (`reports/mini_mutation_new_variants.txt`). The
whole suite passes on the application, the five judge-tools files left out:
2,652 tests.

**F. What the independent review measured (D91).** On the pass as first
built, on the application, full profile, seed 0
(`docs/reviews/pass11-independent-review.md`):

- 600 rows of noise each written twice, with a distinct whole-number
  identifier and a distinct date number, `time_col=False`,
  `group_col=False`. With no `roles` the run stopped for copies (230 of 300
  holdout rows). With `duplicates="keep"` skill was 0.892, and with
  `"group"` −0.065. With the identifier named `"feature"` the run finished
  with a skill of 0.637 (p = 0.001) and a count of 0; with the date number,
  0.689; under `"group"` with the identifier forced in no two rows agreed
  and skill was 0.637. The same table without the repeats, identifier
  forced in: −0.104. The reference gave 0.569 and 0.618. Hence the
  `copies_rule_bypassed` warning of step 5 (the owner's ruling, D91: the
  run goes ahead and says so).
- A random walk of 900 daily rows with the day written `YYYYMMDD` and one
  noise column, `time_col=False`: skill −0.002 with the date warning; with
  the day named `"feature"`, 0.986 (p = 0.001) and no date warning. Hence
  the date warning that stands.

As built, on the gate's `roles_dup_noise` on the reference: without `--role`
the run stops, 228 of the 300 holdout rows having a copy among the training
rows; with `--role row_id=feature` it finishes with a count of 0, a skill of
0.523, which is recall and is not asserted, and one `copies_rule_bypassed`
warning that holds 228 and `'row_id'`. In the battery, a counting column
forced in on the gate's `dup_noise` finishes with a skill of 0.629, and on
`few_valued_leak` with −0.102, each with the warning.

**E. Not measured in the session,** and run by the long proofs on GitHub's
runners (D89), where every job passed on the pass as merged (2026-12-15;
`docs/measurements/CP12/reports/long_proofs_github.txt`: the suite 2,652
tests, the gate 74 checks, 2,089 battery pairs holding with 9 stated
limits, 1,400 tables agreeing, 156 variants each caught): the gate's self-test with all 58 broken copies, the whole mutation
check of 156 variants against the whole suite, the whole battery and the
whole generated-table test.

### 10.14 Measured for the twelfth pass (D92)

Scripts, outputs and the notes that say what each proves:
`docs/measurements/CP13/`, and for part A `docs/measurements/CP12/next-pass/`.
Measured on the two-core Linux machine of the session with the pinned
libraries; timings there are of that machine, mostly under load, and are
not the reference timings of section 9.

**A. Before the pass: a fit that stops at its cap said nothing.** With the
cap forced to 3, the logistic fits of a run sent scikit-learn's
`ConvergenceWarning` to Python's `warnings` only, 6 times under the fast
profile and 31 under the full one, and the output held nothing. At the cap
of 1,000, on the standardised columns every family is handed, the logistic
regression converged in 12 to 40 iterations on every table tried. Hence
`not_converged`, and a default that changes no run tried.

**B. The network's stopping rule, the owner's ruling.** On a class shaped as
a ring (the gate's `network_rings`), 8 seeds, three shapes of network:

| Rule | Holdout skill | Passes | One fit |
|---|---|---|---|
| early stopping, patience 10, learning rate 0.001 (scikit-learn's own, the rule first approved) | median 0.04 to 0.08 | 12 to 84 | |
| early stopping, patience 30, learning rate 0.01 (as first built; C says what replaced its score) | least 0.32 to 0.83, median 0.83 to 0.87 | | 0.24 to 0.36 s |
| stop on the training loss (scikit-learn's default with no early stopping) | median about 0.85 | mostly the cap of 1,000 | 1.5 to 2.3 s |
| boosting, for comparison | 0.86 to 0.88 | | |

With the first rule the validation score did not move in the first ten
passes and the fit stopped before it had learned anything. On twelve tables
that are mostly linear the rule as built scored higher on the holdout than
the first on 10, at up to 2.7 times its time. Stopping on the training loss
took from 4 to 72 times as long as early stopping on those tables and
scored lower on the holdout on 11 of 16. In a regression on a raw target
near 1,000 most fits reached the cap or took more than 20 seconds, where
the standardised target took about one. On those tables boosting scored
higher than every setting of the network, and the network higher than the
linear model on 20 of 24: the reason it is a family the caller names and
no default (D92).

**C. The review, and the rule that reads the loss (D93).** The rule of B was
scikit-learn's own early stopping, which scores the inner tenth by accuracy
in a classification. The independent reviewer ran 18 tables of 2,000 rows
with four N(0, 1) columns, `z` = 1.5 × `x1` − `x2` plus logistic noise and
the class "yes" for the top 5% of `z`: the network alone gave a skill below
0.3 on 7 (0.07, 0.06, −0.26, 0.00, −0.05, −0.10, 0.09), with a median of
0.70, where the linear model alone gave 0.68 to 0.81 on all 18. Inner
accuracy stood at 0.95 from the first pass, and 19 and 26 of the 30
selection fits of two of those runs ended at pass 32 with the weights of
pass 1. The lead then measured, in direct fits of the three shapes
(`logloss_stop.py`), a loop that stops on the log loss of a stratified inner
tenth, with the same patience and learning rate:

| Table | The accuracy rule | The loss rule |
|---|---|---|
| the rare class, 10 seeds, 30 fits | below 0.2 on 7 | lowest 0.56; the logistic regression 0.67 to 0.80 |
| the ring, 8 seeds, 24 fits | below 0.6 on 3 (0.57, 0.24, 0.11) | lowest 0.74 |

The slowest fits went from about 0.7 seconds to between 2 and 4. **The owner
chose the loss rule (D93),** and 4.1 is that loop. In full runs of the
application on the reviewer's seven collapsed tables the network alone then
gave 0.655, 0.697, 0.641, 0.732, 0.698, 0.603 and **0.408**, beside the
linear model's 0.716, 0.730, 0.685, 0.776, 0.750, 0.682 and 0.738: the
collapse is gone, and one run of seven is still far below the linear model
(11). scikit-learn rebuilds its random stream from the integer seed at
every `partial_fit`, so each pass visits the rows in the same shuffled
order; against a stream that runs on from pass to pass (`reshuffle.py`, 90
fits on the rare class and 36 on the ring) the mean skill was 0.700 against
0.706 and 0.779 against 0.783, so it is left as scikit-learn does it. One
fit of those 36 on the ring ended near zero (0.03): a shape that waited out
its patience on a flat stretch of the loss. The folds choose among six
configurations, and on the gate's ring a network configuration was chosen
on all 30 seeds with a skill of at least 0.78.

**D. The bands of the three checks** (10.1), measured again with the loss
rule over 30 data seeds on the reference, the application and the broken
copies, tool seed 0, one thread (`bands_d93/`; the first build's are in
`bands_first_build/`). Each band is the reference's mean ± 4.5 standard
deviations, rounded outwards.

| Run and quantity | Reference, first build | Reference, D93 | Application, D93 | Broken copy |
|---|---|---|---|---|
| `network_rings_linear`, skill | −0.164 to +0.100 | the same: no network | −0.081 to +0.126 | |
| `network_rings_both`, skill | 0.761 to 0.923 | 0.793 to 0.914 | 0.781 to 0.904 | F54: −0.164 to +0.100 |
| `network_noise_alone`, skill | −0.161 to −0.012 | −0.201 to +0.007 | −0.130 to +0.003 | F55: −19.0 to −13.6 |
| `network_noise_alone`, mean of `y_pred` | 968.6 to 1,041.9 | 972.5 to 1,038.3 | 964.3 to 1,027.4 | F55: −0.1 to +0.1 |
| `network_rare_alone`, skill | | 0.308 to 0.672 | 0.333 to 0.647 | F57: −0.457 to −0.103 on 28 seeds; 0.436 and 0.585 on 2 |

On `network_rings_both` a network configuration was chosen on all 30 seeds
on each side. **F1 on `network_noise_alone`,** the copy that refits on every
row: −0.017 to +0.115, inside the band on all 30 seeds: a network that
stops on rows it has not trained on gains little from rows it has seen, so
this check cannot name F1 and does not. No good run of the measurement
carried `not_converged`.

**The rare-class check has no clear gap on every seed.** Four constructions
were measured for `network_rare`. A linear signal of the same rarity gave no
gap at all (good 0.53 to 0.75, F57 0.26 to 0.70): one pass at a learning
rate of 0.01 already learns a line. A rim that is open outwards gave F57
−0.58 to −0.22 on 28 seeds and 0.48 and 0.58 on 2: after a dozen passes a
fit comes to put one lone far-out row of the rare class above one half, the
count of rows classed rightly rises by that one row, and the accuracy rule
moves on to trained weights; the same at 2,400 rows. The band cut off on
the outside, as built, gave no such escape in 60 direct fits, and in the
tool 28 seeds of 30 at −0.457 to −0.103, with 0.436 and 0.585 on the other
two. A run makes 31 fits and the folds choose whichever configuration
escaped, so a rare event per fit is about one run in fifteen. The check is
kept: the gate's own dataset has F57 at −0.369, far outside the band, and
the exact proof of the rule is a test that counts passes (8.1). A build
that carried F57 on other rows than the reference's would pass this check
about one time in fifteen, and the test would still fail it. The second review
bent the application's rule to accuracy in its own process: −0.261 on the
gate's table and −0.47 to −0.14 on eight more, all below the band. **The
gate's own table is the reference's lowest of its 30** (0.308, a margin of
0.19 to the band's lower end): a change of the dataset's seed or of a
library needs this measurement again before the band is trusted.

**E. The invariant and the broken copies.** With neither argument passed,
every fast run of the gate that existed before the pass wrote the same
`predictions.csv`, byte for byte, and the same `profile.json` apart from
`meta.timing` and the two new keys: 56 run folders on the application,
before and after D93, and 46 finished runs and 14 stops on the reference,
with the older full-profile runs at one thread among them; three
full-profile tables of the builder's own and eight of the reviewer's (every
scheme, both tasks, three classes) were the same on the application before
and after. Each of F50 to F57 fails the gate check that names it; F50 also
fails the `network.` checks that read the models table. Each of M99 to M112
behaves as its row says on a script of its own. No gate run but
`models_cap_one` carries `not_converged`. **Under time order, where the rows
of every fit are the same on both sides, the two builds give the same
network fold scores to the last digit** in a classification, and in the
generated tables agree to 2.3e-13 in a fold score, no more than the forest
and the linear model differ there.

**F. Choosing among runs** (the review; 11). 41 tables of pure noise, 300
rows, six noise columns, a binary target; every `models` list is scored on
the same holdout. The default set: mean skill 0.000, p below 0.05 on 2 of
41. All five families in one run: −0.006, 1 of 41. The best of six runs,
the default and each family alone: +0.130 (−0.05 to +0.37), with a skill
interval wholly above zero on 5 of the 41.

**G. Run time, and where it goes.** A full-profile run of the network alone
on the gate's ring (1,500 rows, six configurations, 31 fits, 6,067 passes)
took 47 seconds of one core on the application. Under a profiler about a
quarter of it was scikit-learn's training step and most of the rest the
input checks scikit-learn makes on every call of `partial_fit`,
`predict_proba` and `log_loss`; switching those checks off where its
configuration allows (`assume_finite`, `skip_parameter_validation`) saved a
tenth and changed no number, and was not built. The gate's limit for a
full-profile run was raised from 180 to 360 seconds for these runs: a
harness limit, not a band. One run alone, one thread, on the reference, first build:
`models_only_linear` 1.9 s, `models_cap_one` 1.8 s, `network_rings_linear`
2.6 s, `network_rings_both` 7.7 s, `network_noise_alone` 5.7 s. Medians
over the 30 seeds on two busy cores, before and after D93, reference:
`network_rings_both` 31 s and 72 s (the application 106 s);
`network_noise_alone` 17 s and 15 s; `network_rare_alone` 39 s (the
application 59 s). On the application, all cores of two, a full-profile run
of the network alone on 1,500 rows by 20 columns: 13 s before D93 and 25 s
after; on 20,000 rows 91 s and 87 s. To be measured on the owner's machine.

### 10.15 Measured for the fifteenth pass (D108 to D112)

Scripts, outputs and the notes that say what each proves:
`docs/measurements/CP17/`. Measured on a two-core Linux machine with the
pinned libraries, one thread a fit; the seconds are that machine's, under
load. The public tables are 36 of the PMLB collection, 20 with a number and
16 with classes to predict: at most 2,000 rows to fit, 60% of the table where
that is fewer, and at most 3,000 others to score; columns standardised on the
rows of the fit.

**A. The svm's six usual settings** (`svm_grid.py`, `svm_fixed.py`,
`svm_pick.txt`). 33 settings were scored on every table: four kernels,
strengths from 0.01 to 100, and for `rbf` a `gamma` of 0.1 to 3 times
`"scale"` or of 0.001, 0.01 and 0.1. `rbf` was best on 34 tables of the 36
and is the only kernel of the usual settings. Against the best of all 33 on
each table, the skill lost by the best of a few, on average:

| Settings | Loss |
|---|---|
| `C` 1, 10, 100 at `"scale"` and a linear kernel | 0.0118 |
| `C` 1 and 10 at `"scale"`, 10 and 100 at 0.01 | 0.0108 |
| the six of 4.1: `C` 1 and 10 at `"scale"`, 10 at 0.1 and at 0.01, 100 at 0.01 and at 0.001 | 0.0026 |
| the best six of `rbf` that hold `C` 1 at `"scale"` | 0.0024 |

The six lost more than 0.01 on two tables, 0.062 at most, and took 1.7 seconds
a table at the median and 4.1 at most.

**B. What `max_rows` costs** (`svm_rows.txt`). Eight tables of 10,000 rows or
more, the best of the six settings, at 1,000, 2,000, 5,000 and 10,000 rows:
from 5,000 to 10,000 the skill rose by 0.000 to 0.017, 0.007 on average, and
the time by a factor of 1.9 to 4.0, the slowest single fit from 11 to 44
seconds. So 5,000 is the default, and a caller who has the time can raise it.

**C. A machine's scores beside calibrated ones** (`svm_scale.txt`). Ten
tables with classes, `C` 1: the svm as 4.1.3 step 4 has it against
scikit-learn's `CalibratedClassifierCV` over five folds, which is what stands
in the place of `probability=True`. With two classes the skill was the same to
four decimals on all four tables; with three to 26 it moved by −0.010 to
+0.003. It took two to four times as long, and an eleventh table with a class
of fewer than five rows could not be fitted at all. What calibration gives is
a number to be read as a chance, and the headline does not read it.

**D. The lasso's six usual settings and its tolerance** (`lasso_grid.py`,
`lasso_pick.txt`, `saga_tol.txt`). Each table as it is, and again with 300
rows and 40 columns of noise beside its own. The best of the six settings of
4.1 lost 0.0012 skill at most against the best of eight. Against the best of
the `linear` family's settings, by their skill on the rows left out:

| Tables | Lasso less `linear`, on average | Lasso ahead on |
|---|---|---|
| 20 with a number, as they are | +0.0006 (−0.005 to +0.013) | 7 |
| 16 with classes, as they are | −0.0004 (−0.012 to +0.014) | 8 |
| the 20 with a number, 300 rows, 40 columns of noise added | +0.046 (+0.004 to +0.261) | 20 |
| 15 with classes, the same | +0.043 (0.000 to +0.174) | 14 |

So it is worth its place where a table has columns that say nothing, and is as
good as the other where it has none. The solver `saga` at scikit-learn's
tolerance of 0.0001 was stopped by the cap of 1,000 iterations in 12 of 27
fits, and at 0.001 in none; the skill was then lower by 0.0064 at most, and
moved by less than 0.001 in 18 of the 27.

**E. The gate's new runs over 30 data seeds** (`bands.py`, `bands_30.txt`;
tool seed 0, one thread), on the reference, on the application and on the
copies a check is meant to catch:

| Run | Reference | Application | Broken copy |
|---|---|---|---|
| `svm_curve_alone`, skill | 0.746 to 0.820 (0.777, 0.020) | 0.749 to 0.831 (0.786, 0.022) | F65: −18.7 to −13.5 |
| `svm_curve_alone`, mean of `y_pred` | 977 to 1,042 (1,001, 13.8) | 972 to 1,029 (1,002, 13.8) | F65: −0.1 to 0.2 |
| `params_many`, the chosen configuration has the best `cv_mean` | 30 of 30 | 30 of 30 | F63: 0 of 30 |
| `lasso_signal`, the largest fall of `n1`, `n2`, `n3` | 1.1e-16 | 0 | F64: 0.000048 to 0.0024 |
| `lasso_signal`, the smaller fall of `f1` and `f2` | 0.269 or more | 0.277 or more | |

The two bands are the reference's mean ± 4.5 standard deviations, rounded
outwards.

**F. What choosing on the holdout would claim** (the same runs). In
`params_many` the target is drawn apart from every column and 60 settings are
tried. Chosen by the folds, the headline's skill was −0.05 on average over
the 30 seeds in the reference and −0.02 in the application; with the setting
that does best on the holdout (F63) it was +0.13, and up to +0.31, for a
table that holds nothing.

**G. The invariant.** With neither argument passed, the output is what it was
but for `input.folds` and `input.params`: every fast run of the gate that
existed before the pass on the application and on the reference
(`compare_runs.py`), 16 calls under the full profile (`same_full.py`) and 5 of
`forecast()` (`same_forecast.py`), against the code as it was.

**H. The two builds against one another.** `differential.py` draws `params`
and `folds` at random, right and wrong, on small tables under time order,
where both hand a fit the same rows: of 750 calls 474 finished and 276
stopped, and none disagreed, in a fold score, a prediction, an error's code or
a key of the output. The generated tables of the pass's series: 2,200 of two
seeds, every one agreeing once the three findings of 8.2 were put right.

**I. A line with no penalty** (`ols.py`). On tables of 100 to 2,000 rows with
three numbers and a category of 3 or 12 levels, one-hot, `Ridge(alpha=0)`
ended at weights of up to 7e14: the same fit with the columns in another
order predicted rows of the table's own kind up to 0.69 apart, on a target
with a spread of about 1, and a row with a level it had not seen up to 7e14
apart; its `svd` solver did no better. `LinearRegression` agreed with itself
to 1e-13 in every case. Hence the rule of 4.1.

**J. How many steps a fit of the svm takes** (`svm_steps.py`, `svm_stopped.py`,
`svm_steps.txt`), on noisy tables of 20 columns, with no limit. The six usual
settings took from 1,012 to 343,999, on 1,000 rows and on 5,000. With the
linear kernel the steps grow with `C`: on 1,000 rows and two classes 49,405 at
1, 407,035 at 10, 5 million at 100 and 100 million at 1,000; on 5,000 rows 20
million at 100, and at 1,000 the fit had not ended in a minute. What a fit
stopped early is worth, on three such fits:

| Stopped at | Lower than the full fit, on 4,000 new rows |
|---|---|
| ten million steps | 0.0001 to 0.0004 |
| one million | 0.03 to 0.14 |
| a hundred thousand | 0.22 to 0.78 |

Ten million is libsvm's own limit. Those three fits took 14, 33 and 39 seconds
with it, and 25, 60 and 37 without.

**K. Values nobody should give** (`odd_values.py`, `same_reading.py`). Every
parameter of the catalogue was given 172 of them: numbers beyond a float or
too long to be written out, fractions, decimals, texts, containers inside
containers, arrays of no and of two dimensions, a `range` of a billion, ranges
to beyond a float. All 43,344 calls end in an `InputError` or go on, and the two
builds read these values, and 60,000 random values and ranges, the same. Until
the lead's last reading before the release 28 of the 172 ended in an error of
Python's own, and one, the billion, took all the memory there was.

## 11. What is open

The builder decides these, and no test may pin them:

- the internal module layout, function names and helper classes (only the
  surface of 2.1 to 2.7 is a contract; `stages` and `extensions` are facades
  over code that may live anywhere);
- how the one seed is turned into generator streams for the cap, the split, the
  folds and the resamples, and so which permutations the five shuffles of
  step 12a draw and which resamples its stand-in draws: two correct builds
  give different shuffled scores, and the gate judges the one it recomputes
  by the distribution of a shuffle (8). Two correct implementations will choose different
  holdout rows from the same seed, and that is fine: the properties of step 7
  are the contract, not the row numbers. (Within one implementation,
  `profile()` and `stages.split_random` must agree: 2.7.);
- the wording of every warning `message`, every error message, the console
  summary and `interval_reason` / `p_value_reason` (their presence is pinned).
  What a message must name is pinned in seven places and nowhere else: the
  excluded columns and their reasons in `no_features` (2.4), the columns
  involved in `feature_name_collision` (step 5), the number that is not finite
  in `non_finite_score` (section 3, "Numbers that are not finite"), what
  the console summary shows (2.2), and, since the fourth pass, three more.
  The message of `holdout_copies_in_training` holds the count and the number
  of holdout rows as whole numbers in digits, the share as a percentage (some
  number in it is within 0.1 of 100 × the share), the word `keep`, and, when a
  column was excluded as `datetime` with no time column declared, that
  column's name and the text `time_col` (step 8a). The message of
  `fast_profile_too_few_rows` holds the cap as `2000` or `2,000` and the word
  `full` (step 6). The message of `time_column_invalid` for a value refused
  only for the length of its fraction quotes that value and holds the word
  `fraction` (step 3). And, since the fifth pass, five more. The message of
  `time_order_undeclared` holds the name of every date column, each in quotes
  as `repr` writes it, and the texts `time_col`, `--time-col`,
  `time_col=False` and `--no-time-order` (step 5). The message of
  `entities_undeclared` holds the texts `group_col`, `--group-col`,
  `group_col=False` and `--no-entities` (step 5). The message of
  `task_ambiguous` is as step 4 pins it (replaced by D88 point 1: it gives
  *k* and holds `task='classification'` and `task='regression'`). The message of
  `holdout_copies_in_training` also holds the word `group`; and when it is
  raised under `duplicates="group"`, the name of every column excluded as a
  suspected leak (step 8a). The message of `group_column_invalid` holds the
  name of the entity column. And, since the sixth pass, five more (D63, D66).
  When `group_col` is unsaid as well, the message of `time_order_undeclared`
  also holds the four texts of `entities_undeclared` (step 5). Under a time
  column whose timestamps repeat, the message of `entities_undeclared` holds
  the number of usable rows and the number of distinct timestamps, each as a
  whole number in digits (step 5). The message of
  `holdout_copies_in_training` holds the first fixed passage of 5.4. The
  message of each `large_group_kept_in_training` warning, and of each
  `large_group_is_holdout` warning, holds the unit's rows as a whole number
  in digits, its share of the rows it is drawn among as a percentage (some
  number in it is within 0.1 of 100 × the share), and its fixed passage of
  5.4 (step 7). And, since the seventh pass, five more (D69, D72). The
  message of `time_column_invalid` for a column of dates written `YYYYMMDD`
  that holds a value that is no date holds that value as it is written in
  the column, the one most rows hold when there are several, and the number
  of rows that hold it as a whole number in digits (step 3). The message of
  `holdout_copies_in_training` raised under `duplicates="group"` holds, as
  its count, the number of holdout rows that agree with a training row in
  every feature that is left, with the number of holdout rows, the share,
  the words `keep` and `group`, the excluded columns, the first fixed passage
  and the name of an excluded date column with `time_col`, as before (step
  8a). The message of `fast_profile_group_too_large`
  holds the cap as `2000` or `2,000` and the word `full` (step 6). The
  message of `same_features_grouped` holds its fixed passage of 5.4. The
  message of each `date_column_undeclared` warning holds the column's name in
  quotes as `repr` writes it, the text `time_col=False`, and the run's
  `validation.caveat` (5.4). And, since the eighth pass, seven more (D74,
  D76). The message of `autocorrelated_panel_target` holds its fixed passage
  of 5.4, with the name of the headline baseline in it. The message of each
  `extreme_value` warning holds the text `holds the value X in N row`, X
  being the value as `repr` writes that float, with no white space in it, and
  N the number of rows that hold it, as a whole number in digits (step 11).
  The message of a `largest_row_dominates` warning holds, for the model on
  the holdout: the word `holdout`, the name of the chosen configuration, the
  row's number as a whole number in digits, and its share as a percentage
  (some number in it is within 0.1 of 100 × the share); for the baseline on
  the holdout: the same, with the name of the headline baseline in place of
  the configuration's; for the baseline over the selection folds: the words
  `selection folds`, the baseline's name, the row and the share in the same
  way; for the configurations over the selection folds: the words `selection
  folds`, and the number of every row that is the largest row of a
  configuration whose share is above 0.5 (step 11). And, since the ninth
  pass, three more (D77, D78). The message of `near_perfect_headline` holds
  `headline.skill` as a number and the name of each column of
  `headline.rests_on`, in quotes as `repr` writes it (step 12a). The message
  of `holdout_far_above_quarter` holds `H of the N rows`, H the holdout rows
  and N the rows split, as whole numbers in digits, and its fixed passage of
  5.4 (step 7). The message of `suspected_leak` for a column read by its
  levels and excluded by rule 2 holds the fixed sentence of 5.4 that names
  `group_col` (step 8). The message of
  `selection_not_made` holds, as a whole number in digits, the training rows
  of the fold that has the fewest among the folds that meet its condition
  (step 9). The message of a `strong_single_column` warning raised by the
  order reading holds the share against the order as a percentage, in the
  same way (step 8). And, since the tenth pass, eight more (D88). The
  message of `task_ambiguous` gives *k* and holds the texts
  `task='classification'` and `task='regression'`; it no longer says that
  three or more classes are not supported (step 4). With three or more
  classes, the message of `too_few_rows` for the class floor names how many
  of the classes are under the floor, the smallest of them (the first in
  class order among equals) with its rows, the floor, and what would run: the
  table without the rows of those classes, or with them merged into another
  class (step 6); with two classes it is as before. The message of
  `class_missing` says which side lacks a class, names the first such class
  in class order and, where more than one is missing there, how many, and
  says what would run: the table without the rows of that class, or with them merged into
  another class; when no fold is scored it says that no fold holds every
  class in its training and its validation rows (step 7). The message of a
  `strong_single_column` warning raised by the class reading names the
  column, the class with the highest class skill (the first in class order
  among equals), that skill and the skill over all classes (step 8). With
  three or more classes the message of `small_holdout` names the rarest class
  (the first in class order among equals) and its holdout rows (2.5). The
  message of a `fold_not_scored` warning with three or more classes, and the
  message of `whole_number_regression_target`, hold their texts of 5.4. And
  the console summary's `per class:` line names the lowest and the highest
  class, each with its class score as a number (2.2). How a class is quoted
  in a message is open; in the `per class:` line it is not: each class is
  written as `repr` writes its value (2.2). And, since the eleventh pass,
  four more (D90). The message of `role_override_refused` names every
  refused column, in file order, each as `repr` writes a text, with its
  reason as `columns[].reason` spells it (step 5). The message of a
  `role_overridden` warning holds the reason the rule would have given,
  `datetime` or `id_like`, and the word `roles` (step 5). The message of a
  `leak_screen_overridden` warning holds the rule's name, `missing_by_class`
  or `predicts_target`, and the word `roles` (step 8). The message of
  `column_not_found` for a key of `roles` holds every key of `roles` that is
  no column (2.4). And two more with its review (D91): the message of a
  `date_column_undeclared` warning for a column the caller forced in holds
  what it holds for any column and does not hold the word `excluded`; and
  the message of `copies_rule_bypassed` holds the second count as a whole
  number in digits, the name of every overruled column as `repr` writes
  it, in file order, and the word `duplicates` (step 5). And, since the
  twelfth pass, four more (D92). The message of an `InputError` for
  `forest`, `boosting` or `network` under the fast profile holds that name
  and the word `full` (2.1). The message of `default_family_left_out` holds
  the name of every default family left out, in the fixed order, and the
  word `models` (2.5). The message of `not_converged` holds the name of
  every configuration it is about, in the order of the models table, the
  cap as a whole number in digits, and the word `max_iter` (2.5). Where a
  warning stands among the others in `warnings` is open, as it is for every
  code;
- under the grouped scheme, which units are held out and which fold each is
  in, beyond the properties of step 7; which entities the fast profile's cap
  keeps, beyond the properties of step 6; and the wording of `p_value_reason`
  there, which holds the words `independent rows` (step 12);
- under the grouped scheme, in which order the units the holdout can spare
  go back to the training rows: property 3 of step 7 is the contract;
- which of the two usual estimators of the lag-1 autocorrelation the panel
  warning uses (step 11);
- which of several values that are no dates the message of the time-column
  stop names beyond the one most rows hold, and how a text value is quoted in
  it (step 3);
- the order of the rows handed over only to be predicted or transformed: a
  fold's validation rows, the holdout rows. The order of the rows of a fit
  is pinned (step 9; D74 point 4);
- the order of the `extreme_value` records of one column, and whether a value
  that both ends of a column name gets one record or two (step 11);
- which error is raised under the fast profile when both an entity is too
  large for the cap and another rule of steps 6 and 7 is broken, beyond what
  step 6 says of the full profile's own error;
- how `--help` words that one of `--time-col` and `--no-time-order`, and one
  of `--group-col` and `--no-entities`, is needed (2.2);
- what `stages.read_time` returns for a whole-number column that holds a
  magnitude above 2⁵³ and also a missing value (2.7);
- the text a class value of an unusual type is written as (step 4; D53);
- whether the preprocessing of the final fit is fitted again for a
  configuration tried after another one failed (step 10): each such try gets
  a fresh estimator, and that is all that is pinned;
- what `stages.skill("roc_auc", ...)` does with a baseline of 1, which no run
  can produce; and what `stages.skill`, `stages.mse` and `stages.roc_auc`
  return when the arithmetic overflows (`profile()` checks every number it
  reports: section 3, "Numbers that are not finite");
- how the numbers of the console summary are formatted, as long as each agrees
  with `profile.json` to four significant digits (2.2);
- at scales where every reported number can be held but arithmetic on the way
  overflows (a target near 1e80), whether the run finishes with finite numbers
  or stops with `non_finite_score`. It never writes a null there and never
  ends in `all_models_failed`;
- which of the leak screen's two baselines is named when both are not finite;
- what `stages.split_random` does with a `classes` value that is missing;
- how close two skills must be to count as a tie in the regression p-value
  (step 12; D43); in the multiclass p-value it is pinned (step 12; D88);
- what `stages.Preprocessor` does with white space round a level in a frame
  handed to it directly. `profile()` strips before the preprocessing sees a
  cell (step 5; D42), and that is what is pinned;
- the floating-point type of the preprocessed matrix (its columns and their
  names are pinned by `stages.Preprocessor`, 2.7);
- extra keys in `profile.json` beyond those of section 5 (allowed anywhere
  except inside `rows`; they must be deterministic or live in `meta.timing`);
- extra keys inside `meta.timing`;
- how the work is spread over `n_jobs` cores, as long as the result does not
  depend on it;
- the content of `columns[].dtype`, and `kind` for a column that is not a
  feature.

Pinned, despite looking like detail: the estimators and grids of 4.1, the
pattern of step 5 for a number with thousands separators, which rows' levels
decide a name collision (step 5), the preprocessing of step 8, the
single-column screen of step 8 and both of its cut-offs, the order in which
configurations are tried after selection (step 10), the percentile and block
rules of step 12 and which resamples each interval keeps, that a tie counts in
the p-value, the fixed texts of 5.4, the range of the seed (2.1), the
magnitude above which a feature value is read as missing (step 5), that the
baselines are scored before any fit (section 3, "Numbers that are not
finite"), which error a fast run raises when the full profile would stop
too (steps 6 and 7), how two rows are compared to be copies and both parts of
the rule on them (step 8a), which mixtures of objects are read as numbers
(step 1a), the magnitude above which whole-number time keys stay integers
(step 3), the five properties of a split of whole units (step 7), which
earlier row is an entity's previous value and what stands in for it when
there is none (step 11), that a resample under the grouped scheme draws whole
units and that fewer than 30 of them give no interval (step 12), that the
finite check covers every part of the output and is made in the constructor
(2.3), that an object column is read once, over all loaded rows (step 1a),
that a statement left unsaid stops the run at step 5, after the errors of
steps 1 to 4 and before every later one, and with which code when both are
unsaid (2.4), that on the command line it is exit code 3 (2.2), that the
units of `duplicates="group"` are formed on the features alone and that the
count of step 8a still reads the target (steps 7 and 8a), the rule for a
date written as a whole number, value by value, and that it is asked before
the id-like rules (step 5), which units are named as large and with which of
the two warnings (step 7), and the three fixed passages of 5.4. And since the
seventh pass (D69 to D72): that a column of dates written as whole numbers is
judged by its distinct values, with both counts (nine for each value that is
no date, or five beside at most two), and that as the time column a value
that is no date stops the run (steps 3 and 5); that under `duplicates="group"`
one holdout row that agrees with a training row after a removed leak stops
the run, with no threshold (step 8a); which entities the fast profile's cap
must keep, when it stops, and with which error when the full profile would
stop too (step 6); one `fold_not_scored` record for each fold not scored
(2.5); how a cell that cannot be hashed is compared when repeated rows are
counted (5.2); and the two fixed texts of the seventh pass (5.4). And since the
eighth pass (D73, D74, D76): the previous value at repeated timestamps, as a
mean (step 11); the readers of the leak screen, the pairing of its line,
which rows it sets aside and which it leaves unscored, and every count in
them (step 8); the two conditions of the order reading and its 20 pairs
(step 8); both clauses of rule 8b (step 5); the no-choice rule and the order
it leaves, for the choice and for D38's fallback (step 9); the order of the
rows of a fit (step 9); the four largest-row statements, their null pattern,
which row counts among equals, and one warning for each above 0.5 (step 11);
the rule for a value far outside its column, its three counts and its
cut-off (step 11); and the fixed passage of the panel warning (5.4). And since
the tenth pass (D85, D88): the class codes handed to the models, 0 to *k*−1
in the sorted order of `task.classes` (step 4), and so the order of the
probability columns, `p_0` to `p_{k-1}` (5.1); the tie rule of the grouped
scheme, a unit counting with the last of its most-held classes in class
order, and the holdout drawn once for each class in class order (step 7);
the arithmetic of the mean, `float(numpy.mean(...))` of the class values in
class order (step 11), and the tolerance of a tie in the multiclass p-value
(step 12); the direct reader's constructor with three or more classes, the
floor of the reading by levels for each class, rule 1 with three or more
classes, and the class reading at 0.98 (step 8); that a class under the floor
stops the run, and that a class missing from a side, a fold or a resample is
never averaged over (steps 6, 7 and 12); and that a binary or regression run
gains `headline.class_scores`, null, and changes in nothing else (5.2).

**Known limits of this version, stated and not hidden (D56, D60, D66, D72,
D74, D76, D77, D78, D80, D81, D85, D88).** Nothing is open beside them: what D73 listed
as open, and owned by pass 8, is built (8.2).

- **What is a defect of the leak screen, and what is a stated limit (D56,
  D77 point 9, D78 point 2, D80 point 2, D81).** Four passes each taught the
  screen one more disguise of a column that carries the target, and each
  review found the next; two columns that give the target only together
  cannot be seen by any reading of single columns. So the rule is this. **A
  column, or columns, that carry the target in a form the screen does not
  read count as a defect only when the output neither excludes them, nor
  warns about them by name, nor names them under the `near_perfect_headline`
  warning, nor names them in `headline.rests_on`,** and the headline rises
  with them by more than the floor of the list of the run without them. What
  those statements catch is a stated limit of the screen, and each kind
  measured is below. On the perturbation battery's 146 pairs that plant a
  carrier: excluded 103, warned about by name 2, named by the near-perfect
  warning 20, named in the list 7, the headline within the floor of the run
  without the carrier 8, lowered by more 5, and one where the headline skill
  has no value (D36; 8.2).
- **Coarse bands of the target (D78 point 4, D80 point 3).** A coded copy of
  a regression target with few bands is a weaker column than one with many,
  and the screen reads it as what it is. **Six to eight bands are warned
  about** (`strong_single_column`), at readings of 0.90 to 0.96; **five
  sometimes,** on 58 of 180 tables under the random scheme and 16 of 60 beside
  a quarter entity; **four or fewer read like an honest column of that
  strength,** 0.39 to 0.88, are not warned about, and are named in
  `headline.rests_on` when they lift the headline above the floor (on 134 to
  180 of 180 tables under the random scheme). **Under time order, on a target
  that wanders, no count of eight bands or fewer is warned about or
  excluded,** since the levels of the latest rows are not those of the
  earlier ones: on the gate's `random_walk`, `int_stamps` and `panel`, none
  of 2 to 30 bands was excluded and at most 3 of 90 warned about; at 40 and
  60 bands some are warned about (up to 51 of 90) and a few excluded (3 of
  90). On a time-ordered target that does not wander (`flat_tail`) the copy
  is read as under the random scheme: 8 and 16 bands warned about, 24 and up
  excluded. Wherever a banded copy was neither excluded, warned about nor
  named, it lifted the headline by less than 0.05: at most +0.037 over about
  1,500 tables (10.11). From 16 bands up such a copy is excluded on every
  table under the random scheme, and beside entities on most: 87 to 90 of 90
  beside a quarter entity, 33 to 90 of 90 beside a dominant one.
- **A coded copy whose levels the holdout rows mostly do not hold, under time
  order, lowers the headline (D81).** The latest rows of a trending target
  hold bands the earlier rows never did, so a model that leans on the code
  predicts the holdout badly: the headline falls far below the run without
  the column, and reads as no evidence of predictability (limitation 9 of
  5.4). In the battery, coded copies as text on `random_walk`,
  `walk_repeated`, `walk_copy` and `walk_copy_cell`, and as numbers on
  `walk_copy_cell`, lowered the headline skill by 1.5 to 907 (10.11). A
  lowered headline is not a confident wrong number: such a pair holds, and is
  counted apart (8.2).
- **Two columns that give the target only together, under time order and the
  fast profile (D78 point 2).** Neither is excluded or warned about, the
  headline stays below 0.98, and the list names them: on the battery's
  `random_walk`, `int_stamps`, `panel`, `walk_repeated` and `walk_copy` the
  pair lifted skill to 0.78 to 0.97 and `headline.rests_on` named it. Beside
  one extreme holdout cell (`walk_late_cell`) both headlines are about −1e9,
  which `extreme_value` and `largest_row_dominates` already name, and the
  carrier moves it by less than the floor.
- **What the statement cannot show (D77 point 1).** Two columns that carry the
  same information, and are not copies of one another as the models receive
  them, each show less than the fall they share, because the other is still
  there: beside `f1` and a copy of it with noise of 5% or 20% of its spread,
  `f1` fell on average by 0.37 to 0.98 of its fall alone and the noisy copy by
  0.01 to 0.28 of it; at least one of the two was named on 23 to 30 of 30
  tables, both on 0 to 27 (10.11). Exact copies as the models receive them are shuffled
  together and share one fall, so a table with two exact copies of a strong
  legitimate column shows both, each with the fall the column shows alone
  (0.97 to 1.14 times it under the linear model, a forest and boosting). The
  statement says what the number depends on, column by column; it says
  nothing of columns in combination.
- **A near-perfect headline on an easy table (D77, "Consequence").** A
  legitimately easy table, such as one that scores 0.995, carries the
  `near_perfect_headline` warning: so do the gate's `near_leak` (on 27 of 30
  seeds) and the undeclared `time_blocks` (29 of 30), whose headlines are
  near perfect for reasons the gate knows. The warning asks a question; the
  caller is the one who can answer it.

- **A copy that differs.** A copy of a row that differs from it in any feature
  column is not detected (step 8a); the caller's control is `group_col`. A
  copy altered in every column cannot be told from a different row by any
  tool. Under D56 phase 1 does not close until the first of these is removed.
- **A statement is taken at the caller's word.** `time_col=False` is questioned
  only by the `date_column_undeclared` warning, which sees a column of a date
  type, text in a date form, and whole numbers written `YYYYMMDD` (step 5).
  **Day counts and `YYYYMM` are not seen as dates,** and nor are day-first
  numbers or seconds since 1970: 19,723 for 1 January 2024, or 202401, is a
  whole number that nothing tells from a measure. Such a column stays a
  numeric feature, and under `time_col=False` no warning names it. **Nor is
  a date with its hour, `YYYYMMDDHH`,** a whole number of ten digits (the
  sixth review measured skill 0.928 on such a column, with no warning), **nor
  a period label** held as text, such as a week `2024-W05`, a quarter
  `2024Q1` or a label for a block of days (0.11 to 0.18 in the same review).
  No rule is added for them in the hardening passes (D71): the caller's
  control is `time_col`, or leaving the column out.
- **What defeats the rule for dates written `YYYYMMDD` (step 5, rule 2a; D72).**
  A column of such dates is no longer seen as one when more than one distinct
  value in ten is no date, unless at most two values are not and five or more
  are dates. So: 600 days with 67 distinct values that are no dates, one cell
  each (a column with many mistyped dates), is a numeric feature, and the
  reference then scores 0.23 to 0.55 on the gate's table where the truth is 0
  (10.9); so is a column of four dates and a sentinel; and 26 dates beside
  three sentinels. And a column of two or three codes that all read as dates
  is still taken for dates, as before D69 (`docs/BACKLOG.md`). All of these
  show in the column accounting, and none is named by a warning.
- **The fast profile's cap keeps a large entity and samples the small ones
  (step 6; D72).** An entity under a quarter of the usable rows is kept or
  left out by the draw, like any row of a sample. With an entity column the
  fast profile therefore describes the large entities and a sample of the
  rest; and it refuses a table whose large entities do not fit under 2,000
  rows, where the full profile is the answer.
- **`group_col=False` is questioned only by the panel warning,**
  `autocorrelated_panel_target`, and that warning is no detector. It reads the
  lag-1 autocorrelation of the per-timestamp mean over the training
  timestamps, which on a short panel is often below the cut-off though every
  series in the table is a random walk. Measured on 40 random walks, each at
  a level of its own, over 30 seeds: it fires in 15 of 30 tables of 8
  timestamps, 21 of 12, 22 of 16, 24 of 24, 29 of 36, and in all 30 from 60
  timestamps on (10.8). And where each series has timestamps of its own (the
  same days, a second apart) no timestamp repeats, and it is not asked at
  all. Before D63 the same number decided whether the run stopped; it now
  decides only a warning, because the caller has had to say.
- **No check looks for a column whose levels are series of their own** (a
  `store` or `ticker` column that the caller did not declare). One was
  measured and not built (D66). It asked whether the target's previous value
  within a level predicts far better than the table's own baseline. It named
  every panel tried; it also named a segment that only sets the level and has
  no memory (a ratio of 0.89 to 0.92 for levels four standard deviations
  apart, and 0.997 at twenty, where panels gave 0.99), so no cut-off
  separates the two. A stricter form that also asked the previous value to
  beat each level's own mean named no such segment, and missed the panels of
  8 and 12 timestamps. The measurements are in `docs/measurements/CP7/`.
- **A table of about 30 combinations of feature values or fewer gives no
  interval under `duplicates="group"`.** The units are then the combinations;
  the holdout holds about a quarter of them, and an interval needs 30 units in
  the holdout (step 12), so about 120 combinations or more. With fewer than
  six combinations the run stops with `too_few_groups`. On such a table
  `"keep"` is the answer when the rows are different cases that look alike,
  which is why the message of the stop names it first.
- **No sound split exists when one unit holds more than three quarters of the
  rows.** That unit is then the holdout, and the `large_group_is_holdout`
  warning says so (step 7). A unit between a quarter and three quarters is
  kept among the training rows on every seed, so the headline never tests it;
  `large_group_kept_in_training` says that.

- **A copy of the target with noise, under time order (D76 point 2).** A copy
  with noise of up to 1% of the target's spread is excluded or warned about.
  With more it can be kept in silence. On the gate's `random_walk`,
  `int_stamps` and `panel` with a rescaled copy, 30 seeds each, excluded /
  warned / silent: at 1%, 20 / 10 / 0, 19 / 11 / 0 and 3 / 27 / 0; at 2%,
  1 / 20 / 9, 0 / 23 / 7 and 0 / 5 / 25; at 5%, 0 / 1 / 29, 0 / 0 / 30 and
  0 / 0 / 30, with a headline of 0.21 to 0.94 where the truth is about zero
  (10.10). Such a column cannot be told from a strong feature measured at
  the same moment: its miss is of the size of the previous value's own, and
  no rule was found that warns about it and not about every strong
  legitimate feature under time order. Whether a column is known before the
  outcome is the caller's to say: limitation 5 of 5.4. Under the random and
  the grouped scheme the same copy is excluded at 5% and warned about at 20%.
- **A copy with more than 1% of its cells altered is warned about, not
  excluded, under time order (D74 point 2, D76 point 1).** With 15 cells of
  1,500 altered it is excluded on 26 to 29 of 30 tables and warned about on
  the rest; with 2%, excluded on 1 of 30 and warned about on the other 29. A
  curve of the target (its square, its exponential) is warned about on 30 of
  30 and excluded on none. Under the random scheme each of these is excluded
  on 30 of 30 (10.10).
- **More than 1% of the training rows with a target wildly off.** The leak
  screen then sets none aside (step 8). Rule 2 still leaves unscored the 1%
  of rows the column misses by most and the 1% the baseline misses by most,
  and is read against the fold's training median as well (D77 point 5, D78
  point 7), so a copy of a long-tailed target with up to 1% of its cells
  changed, by any amount, is excluded (10.11). Beside a target with more of
  its cells wild than the 1% left unscored, a copy of it can still stay a
  feature: what those cells do to the copy's error is then more than the
  rows left out can hold.
- **An exact copy of the target where a baseline has no error (D36).** A
  column whose single-column skill cannot be computed is named by no rule,
  under either reading of rule 3 (step 8). So where a baseline's squared
  error over the screen's rows is exactly zero, an exact copy of the target
  stays a feature without a word. The table of
  `tests/test_skill_undefined.py::test_single_column_skill_that_cannot_be_computed_flags_nothing`
  is one: 240 rows in time order whose target is 0 in rows 20 to 179, and a
  column `lead` that is 2 × the target + 1. Every validation row of the
  screen has a target of 0 and a previous value of 0, the previous value's
  error there is zero, and `lead` is a feature with no `suspected_leak` and
  no `strong_single_column`. This follows from D36 and is not open: skill
  against a baseline with no error has no value, and the screen does not
  guess one.
- **A lag that is excluded as a suspected leak (D31 limit 2, D76 point 4).**
  A column that holds the target's last value predicts a persistent target
  almost perfectly. Where the screen has a previous value to measure it
  against (one series under time order, or an entity column) the lag stays a
  feature. Where it has none worth the name it is excluded: in a panel under
  `group_col=False`, whose previous value is a mean over every series at
  once (30 of 30 on the gate's `panel`, before D74 and after); and under
  `time_col=False`, where there is no previous value at all. That is the
  rule applied as written. The line has made it sharper: on generated table
  859 of seed 20261122 (200 rows, 25 entities on 8 timestamps,
  `time_col=False`, `group_col='who'`) the lag `level_prev` measures 0.948
  by the tree, which warned about it, and 0.998 by the line, which excludes
  it, and the headline goes from 0.9956 to 0.9507. The caller's control is
  to declare the time column. The caller's override of the column's role is
  the control for it since the eleventh pass (`roles`; step 8; D90).
- **What the whole-number identifier rule misses, and what it catches wrongly
  (step 5, rule 8b; D31 limit 1, D74 point 5).** Not seen as an identifier:
  one drawn at random; a consecutive one with a tenth of its rows repeated,
  or with every row present twice; one with more than half of its range gone
  and its rows shuffled; one that steps by 7, or by 1 to 10, with its rows
  shuffled; and one that steps by 1 to 3, shuffled, on about half of the
  tables (15 to 17 of 30). **Wrongly excluded: a whole-number measure with
  every value distinct, in a table sorted by it,** which the clause of D19
  still calls an identifier: a salary on 18 of 30 tables of 200 rows, a
  traded volume on 30 of 30 at 200 rows and 10 of 30 at 2,000, and a measure
  with no repeated value at every size (10.10). D74 keeps that clause,
  because without it an identifier that steps by 3 or more would no longer
  be caught. The clause of D74 itself calls an identifier any whole-number
  column whose values are nearly all distinct and fill half of their range,
  such as a rank: it cannot tell one from the other. All of these show in
  the column accounting.
- **One extreme cell still moves the headline.** The two statements of step
  11 report it; they leave no row and no value out of any number. In a
  classification no row carries a share of the score, so only
  `extreme_value` can speak: it named all 289 runs that left their band.
- **A value that is not far outside its column is not named (D76 point 3).**
  `extreme_value` judges a value by its distance from the others, and a
  sentinel just outside the column's range is not far: −999 in `visits` of
  `messy`, whole numbers from 1,000 to 100,000, is named on 0 of 30 tables
  at every cut-off from 20 to 50, and moves no number there. A sentinel
  inside the range of its column (0 among amounts, 99 among ages) is never
  named, and nor is one in a column of fewer than three distinct values.
- **A long tail is named, truthfully.** On a column with a tail as heavy as
  a Pareto distribution of shape 1.5 the largest value can lie far outside
  all the others, and `extreme_value` says so: in 4 of 120 such columns
  (10.10). And `largest_row_dominates` is raised on a clean table whose
  errors have a heavy tail: on 1 to 4 of 30 tables with errors of a t
  distribution with 3 degrees of freedom, on 3 to 14 of 30 with log-normal
  errors. Neither is a fault of the tool: one row does carry most of the
  squared error, and squared error is the metric.
- **The mean over the classes can hide classes that cannot be told apart
  (D85 point 2, D88).** With three or more classes the headline can be high
  when one class is easy to pick out and the others cannot be told from one
  another, and no warning is raised for it. **`headline.class_scores` and
  the summary's `per class:` line show it only in part:** each class is
  scored against all the rest, so where the easy class is the commonest,
  two classes that cannot be told from one another still score well, each
  being easy to tell from the rest (measured: a class skill of 0.39 to 0.89
  for two classes drawn alike beside an easy class of 60% of the rows, and
  about nothing when the two are scored against one another; 10.12, B).
  Where the easy class is rare the class scores do show it. The reading of
  each pair of classes in turn would show both cases; D85 rejected it, and a
  change needs its own decision.
- **A rare class counts as much as a common one (D85, "Consequence").** Each
  class weighs the same in the mean, so a rare class's noise shows in the
  headline's interval, and with it in the floor of `headline.rests_on`.
- **Class scores carry no interval and no p-value (D88 point 2).** Only the
  headline has them.
- **No upper limit on the number of classes (D88 points 1 and 6).** The class
  floor bounds it at a tenth of the rows. Boosting fits one tree for each
  class in each iteration, so the full profile's time grows with the number
  of classes (section 9; 10.12); the fast profile has no boosting.
- **A column that separates one class cleanly is warned about, not excluded
  (D88 point 4),** whether it is honest or a leak: the class reading of step 8
  asks the caller, and keeps the column.
- **A numeric target of 3 to 20 values still needs the caller's declaration
  (D88 point 1).** Under `task="auto"` it stops with `task_ambiguous`, whose
  message names both declarations.

**The caller's choice of model families, the cap and the network (D67, D75,
D92).**

- **A headline from a narrowed list measures fewer kinds of model.** With a
  default family left out, a low score says less than a low score from the
  default set: that these families did poorly, not that the tool's usual
  range did. One `default_family_left_out` warning says so; the number is
  not changed and no second run is made.
- **The settings of a family can be set since D108** (2.8); until then each
  family ran its pinned grid alone.
- **The highest headline among several runs has been chosen on the
  holdout.** The split does not depend on `models`, so runs of one table
  with different lists are scored on the same holdout rows, and picking the
  best of them is selection on the holdout: on 41 tables of noise the
  default set's mean skill was 0.000 and the best of six runs' +0.130, with
  a skill interval wholly above zero on 5 (10.14). **Families are compared
  inside one run, by naming them together, where the folds choose.** The
  tool cannot see earlier runs and says nothing.
- **The network's inner tenth is drawn without regard to time order or
  entities.** In a classification it is drawn within each class, otherwise
  at random among the rows of the fit: under time order it is not the
  latest rows, and with entities it cuts through them. It decides when a
  fit stops and which pass's weights are kept; no reported score is
  computed on those rows, and the folds and the holdout are those of every
  family. On a strongly persistent series or a panel the inner loss
  flatters the fit and it can run on past the pass an honest inner split
  would have kept: the fold scores, which choose the configuration, and the
  headline are still honest, and such a fit shows there as a lower score.
- **On a rare class the network alone can still score far below the
  default set, and what matters is the count of the rare class's rows,
  not its share.** The inner tenth holds a tenth of the training rows of
  each class: about 7.5% of the class's rows in the final fit, so a class
  of about 100 rows or fewer leaves under ten to stop on. The inner loss is
  then noisy and a fit can keep one of its first passes. Since D93 the
  family no longer reports no skill where there is some, but it can report
  far too little, and always too little, never too much. Measured by the
  second review on the first review's table (2,000 rows; the network alone
  beside the linear model alone): with 5% of the rare class, 18 seeds, 0.408
  to 0.808 against 0.682 to 0.806, worse by more than 0.10 on 2 and by more
  than 0.20 on 1; with 2%, 16 seeds, 0.379 to 0.929 against 0.566 to 0.919,
  worse by more than 0.10 on 7 and by more than 0.20 on 3, with the
  network's whole skill interval below the linear model's skill on 3; with
  10%, 8 seeds, at worst 0.064 below. In each clear case one fit did it, the
  final one: it kept pass 3 of 33, on an inner tenth of 150 rows with 3 or 7
  of the rare class, with a best inner loss no lower than the loss of the
  class shares alone, while the fold fits of the same run kept passes 11 to
  274. In direct fits on 20,000 rows, 60 rare rows gave 0.63 to 0.78 beside
  the logistic regression's 0.77 to 0.83, and 20 gave 0.29 to 0.68 beside
  0.72 to 0.84. **Name `linear` beside the network on such a target:** where
  the folds then choose the linear model the headline is its own (0.855
  where the network alone gave 0.433); where they choose a network
  configuration the headline still rests on that one refit. The only
  warnings are `default_family_left_out` and, where it applies,
  `small_holdout`. A warning that names a final fit whose inner loss never
  fell below that of the class shares is proposed and not decided
  (`docs/BACKLOG.md`).
- **Rows written twice, under `duplicates="group"`, sit on both sides of the
  network's inner split.** Both copies of a row are in each fit, so nine
  inner rows in ten have their copy among the rows trained on: the inner
  loss rewards recall and the fit runs on, often to the cap. No number is
  inflated, since the folds and the holdout keep the copies together: on
  noise written twice the network alone gave −0.07, −0.09 and +0.14. The
  cost is time (105 to 217 seconds where the same rows written once took 12
  to 16), `not_converged` on runs where a larger `max_iter` would only add
  recall, and on one table of two with signal a lower score (0.461 where the
  rows written once gave 0.598). Under `duplicates="keep"` the network adds
  nothing beyond what `holdout_copies_kept` says.
- **One extreme target value takes the network's standardisation with it.**
  With one cell of 1e6 in a target that otherwise spreads 1.6, the deviation
  of every fit that holds the row is 33,000 and the fit learns nothing of
  the other rows (skill −78 to +0.04 over four seeds). `extreme_value` and
  `largest_row_dominates` name the value and the row on every such run.
- **Where a fold trains on a handful of rows the network cannot run.** A
  fit needs rows enough for a tenth, and two of each class to draw within
  it. In the folds of `selection_not_made` (step 9), where one fold trains
  on ten rows, every network configuration fails: with another family named
  beside it the run finishes with six `model_failed` warnings, and with the
  network alone it stops with `all_models_failed`.
- **The network is slow, and never a default.** It is run on one matrix
  standardised for every family, with a grid of six; it has no GPU path. On
  the tables measured boosting scored higher than every setting of it
  (10.14). Under the fast profile it cannot be named.
- **A logistic fit that gives up below the cap is named as one that reached
  it.** `not_converged` names a `linear` configuration whenever scikit-learn
  reports that a fit did not converge. That can be a line
  search that fails before the cap; the message says "or earlier", and a
  larger `max_iter` does not help that fit.
- **`max_iter` reaches two models only.** Ridge regression is solved
  directly, trees and forests have no such setting, and boosting's own
  `max_iter` is its number of trees, on the pinned grid.

**Do not add a rule for one of these limits in a task that does not own it.**

**The caller's parameters and folds, the lasso and the svm (D108 to D112).**

- **The best headline of several calls has been chosen on the holdout,** as
  it has among runs with different `models` (above). The holdout does not
  depend on `params` or on `folds`, so changing a setting because the headline
  was low, and calling again, is tuning on the holdout by hand. **Settings are
  compared inside one call, as a list or a range, where the folds choose.**
  The tool cannot see earlier calls and says nothing.
- **Many settings flatter the folds, not the headline.** The best of a
  thousand cross-validation means is too high, and the more so the more
  settings there are: `cv.mean` and `models[].cv_mean` are for choosing. The
  headline is of rows that took no part.
- **More settings do not mean a better headline.** The folds can pick one that
  did best by luck: on the noise of 10.15 the 60 settings changed nothing but
  the spread. What a small table can choose among is small.
- **A setting the caller names replaces the usual ones,** all of them: with
  `{"boosting": {"learning_rate": 0.05}}` one configuration runs, on the
  tool's defaults for the rest. To have the usual ones too, give their values.
- **A caller's setting can be worse than useless,** and is run as asked: an
  `alpha` of 1 or more leaves the lasso no column, and it then predicts the
  mean. No rule judges a setting; its fold scores do.
- **Which parameters are taken is the tool's list (4.1.1), not
  scikit-learn's.** What the tool sets itself is not on it: the seed
  (`random_state`), the threads (`n_jobs`), a family's iteration cap where the
  run's `max_iter` is it; nor what no result shows (`verbose`, `warm_start`,
  `oob_score`). Weights for single classes cannot be given by name.
- **The svm's probabilities are none (4.1.3).** `p` is one half where the
  machine changes its answer and orders the rows as the machine does; that
  "0.8" is right four times in five is not claimed. The ROC AUC, the interval,
  the p-value and the falls are of the order alone and stand.
- **The svm uses at most 5,000 rows of a fit unless told otherwise,** drawn at
  random, under time order too: not the latest ones. `svm_rows_drawn` says so.
- **The svm is slow on a hard table.** Its time grows with the square of the
  rows of a fit, with `C`, and with every pair of classes. A fit ends after ten
  million steps at the latest (4.1.3), which on 5,000 rows is from half a
  minute to several: a grid that reaches a `C` of 1,000 with the linear kernel
  pays that for each such setting on each fold. `svm.max_iter` none takes the
  limit away, and then such a fit may not end in any useful time. The full
  profile alone has the family.
- **The lasso's choice of columns is not a finding.** Of two columns that say
  the same it keeps one, and which one can turn on a few rows.
- **`folds` changes what is chosen, and so can change the headline,** by a
  different model on the same holdout. It changes no row of the holdout and
  no verdict of the leak screen. With many folds and a rare class most cannot
  be scored; at least one must be.
- **The network keeps its own inner tenth** (above) whatever `folds` is.

**The caller's override of column roles (D76 point 5, D90, D91).**

- **A column forced in can hide copies, and the run goes ahead (D91, the
  owner's ruling).** A column forced in against the rule for dates written
  as whole numbers or an identifier rule is compared like any feature when
  copies are looked for. It usually differs from row to row, so rows written
  twice stop being copies: a table that stops with
  `holdout_copies_in_training` can finish, and under `duplicates="group"`
  its rows can be split one by one. One `copies_rule_bypassed` warning says
  so, with the number of holdout rows that have a copy once such columns are
  left out. **The headline of such a run is in part or in whole the model's
  recall of rows it has seen:** on noise with every row written twice,
  skill 0.637 where the truth is 0 (10.13, F). It is the one place where a
  headline the tool takes to be inflated is printed without the caller
  having passed `duplicates="keep"`: the caller's `roles` stands in for
  that statement. The warning is raised only where the copies rule would
  have been met; fewer hidden copies than that (1% of the holdout, or 10
  rows) are not named, as fewer copies never were (D49).
- **A kept leak drives the headline.** A column the caller names `"feature"`
  against the leak screen reaches the models, and when it is a leak the
  headline is the leak's. The run says so and changes nothing: the
  `leak_screen_overridden` warning always, and at a skill of 0.98 or more
  the near-perfect warning, which names the column when the headline rests
  on it (with several kept copies that share the signal, each one's fall
  can stay under the floor of `headline.rests_on`). No number is reported
  without the column beside the one with it (`docs/BACKLOG.md`, "Skill with
  and without the warned columns").
- **A text identifier cannot be a feature.** With rule 6a not asked, rule 6b
  reads it as free text and the run stops with `role_override_refused`.
  Phase 1 has no text features.
- **No override declares a kind, or another role.** `roles` cannot make a
  numeric column categorical or the reverse, and cannot give the role
  `target`, `time` or `group`: those have their own arguments. A column of
  whole-number codes forced in against rule 2a or 8b is a number to the
  models: a tree can still use it, a linear model reads an order into it.
- **What can be overruled.** Of the rules of step 5, the rule for dates
  written as whole numbers (2a) and the whole-number identifier rule (8b);
  and the leak screen's exclusion. The text identifier rule (6a) is not
  asked for a column named `"feature"`, and the free-text rule then refuses
  it, so in effect it cannot be. Every other exclusion is refused: a date type or
  text in a date form (the parts of a date are phase 2's), numbers written
  with separators (never parsed: D28), a constant, an empty column, free
  text, an unsupported type.
- **A column the tool excludes anyway keeps the tool's reason** when the
  caller also names it `"excluded"`, and its warnings: `input.roles` shows
  the caller's statement, and the record shows what the tool saw.
- **An overruled column forced in on a table with no repeated rows is a
  feature like any other,** and nothing warns beyond `role_overridden`: a
  whole-number code is a number to the models, and whether it is known
  before the outcome is the caller's to say (the fixed limitation on
  look-ahead).
- **`--role` and a name that starts with a dash:** `--role=-x=excluded`
  (2.2). Nothing is built for the other form.
- **The step 12a statement of a column depends on its position in the
  table,** as it always did (the shuffles' streams): a table with a column
  excluded by the caller and the same table without that column give the
  same rows, model, predictions and score, and may give different
  `shuffled_score` values within the distribution of a shuffle.

**Nothing is open and owned (D73, D74).** Until the eighth pass a second
list stood here: the faults that the judge's two tools found on their first
run, which were to be fixed and not accepted. Each is built, or is one of
the limits above with its decision. 8.2 says which rule closed which.

Not judged by any test or gate check, and left to a human: whether the
limitations read well, whether the console summary is clear, whether a skill
figure on real data is believable.

---

## 12. Decision index

| Decision | Where it is carried |
|---|---|
| D1 roadmap | 1 |
| D2 interface | 2.1 to 2.3 |
| D3 input and column handling | 3 (steps 1, 2, 5, 8), 6 |
| D4 task rule | 3 (step 4); its deferral of more than two classes lifted by D85, and the rule for three or more values set by D88 point 1 |
| D5 headline and baseline | 3 (step 11); extended by D85 point 1 to three or more classes, on the same scale |
| D6 random validation | 3 (step 7), 5.4; that it is used when nothing is said is replaced by D63: the caller says so; its stratification extended to any number of classes by D85 point 3 and D88 point 3 |
| D7 time-ordered validation | 3 (steps 3, 7); its warning for an undeclared date column was replaced by the stop of D58, and that stop by D63's, which asks whatever the table holds |
| D8 models and selection | 3 (step 9), 4.1 |
| D9 uncertainty | 3 (step 12) |
| D10 regression baseline under time order | 3 (step 11); its warning for a panel stands beside `group_col=False` (D63: the stop of D58 for a panel is gone, since every call is asked), and an entity column gives a panel its previous value (D57). That the previous value needs unique timestamps is replaced by D74, and so is the text of the warning |
| D11 leak rule | 3 (step 8), 4.3; the screen is repaired by D74, its warning tier has a second reading by D76, and it reads a column by its levels by D77; extended to three or more classes, with a class reading, by D85 point 3 and D88 point 4 |
| D12 scale and the fast profile | 3 (step 6), 4.2, 9 |
| D13 failure modes | 8 |
| D14 predictions in the output | 5.1; a probability for each class with three or more, by D85 point 3 and D88 point 2 |
| D15 UI direction | not in phase 1; 2.3 keeps the result object complete |
| D16 forest strength and budget | 4.1, 9 |
| D17 cores and reproducibility | 2.1, 3 (seeds and threads), 9 |
| D18 time column forms | 3 (step 3) |
| D19 id-like rule | 3 (step 5), 4.3; a second clause for whole numbers by D74 |
| D20 fast and full agree | 3 (steps 4, 5, 6) |
| D21 whole-number regression warning | 3 (step 4), 2.5 |
| D22 loading rules | 4.4, 4.5, 6 |
| D23 cut-offs approved as measured | 2.5, 3 (step 12), 4.3, 10.2, 10.3; the class floor and the small-holdout warning extended to three or more classes by D85 point 3 and D88 point 3 |
| D24 leak rule under time order | 3 (step 8); the previous value it reads is D74's at repeated timestamps |
| D25 pinned model settings | 3 (seeds and threads), 4.1, 9 |
| D26 step functions and the seam | 2.3, 2.6, 2.7 |
| D27 approximate interval under time order | 2.5, 3 (step 12), 5.4, 7, 10.3 |
| D28 numbers with thousands separators | 2.5, 3 (step 5), 4.3, 5.2, 6, 7, 10.2; its second warning form is replaced by D34 |
| D29 negative skill explained | 3 (step 11), 5.4, 7 |
| D30 warning tier below the leak cut-off | 2.5, 3 (step 8), 4.3, 7, 8, 10.2; it reads every row (D74) and has a second reading, by order (D76), which never puts rows of equal value in the target's order (D77); a coded copy of eight bands or fewer is in its tier (D78 point 4, D80 point 3) |
| D31 accepted limits | 3 (steps 5, 8), 9, 10.1, 10.2, 11 ("Known limits"); limit 1 is mended in part and limit 2 restated by D74 and D76 |
| D32 venv base path | 9 |
| D33 warning cut-off approved; three limits accepted | 2.5, 3 (steps 5, 8), 4.3, 10.1, 10.2; amended by D77: a near-perfect headline always carries a warning of its own (step 12a) |
| D34 a partly formatted numeric column is excluded | 2.5, 3 (step 5, rule 4a), 4.3, 6, 7, 10.2 |
| D35 measurements kept in the repo | 10, 10.1; `docs/measurements/CP1/`, `CP2/`, `CP3/` |
| D36 skill when the baseline's error is zero | 2.5, 2.7 (`skill`), 3 (steps 8, 11, 12), 5.2, 5.3, 7, 10.1; the part about resamples is refined by D40 |
| D37 colliding feature names stop the run | 2.4, 2.7 (`Preprocessor`), 3 (step 5), 7, 11 |
| D38 a configuration that fails after it has been chosen | 2.4, 2.5, 2.6, 3 (steps 9, 10, 11), 5.2, 7, 11; the order of the fallback where no choice is made is D74's (step 9) |
| D39 first review accepted | (1) the five test holes: 2.6, 8, 8.1; `verify/mutation_check.py`. (2) the output folder: 2.1, 2.4, 7. (3) process settings: 2.1. (4) the no-features message: 2.4, 3 (step 8), 7. (5) the console summary: 2.2, 11. (6) UTF-8 and leading blank lines: 2.4, 3 (step 1), 6, 7, 9. (7) the built library timed and compared: not in this spec; `docs/measurements/CP3/` |
| D40 the score interval is kept when skill is undefined | 3 (step 12), 5.2 (`n_resamples_skill_used`), 7, 10.1 |
| D41 README examples use a table kept in the repo | 1; `examples/customers.csv` |
| D42 three small rulings | (1) `no_skill_interval`: 2.2, 2.5, 3 (step 12), 5.2, 7. (2) white space is not part of a level: 2.6, 3 (steps 5, 8), 7, 9, 11. (3) a header cell of white space is a name: 2.4, 2.5, 6, 7, 9 |
| D43 limits accepted after CP3 | (1) the p-value's tie in regression: 3 (step 12), 8.1, 11. (2) F8: 8. (3) fold scores lost by a failure during selection: 3 (step 9). (4) a collision outside the rows or columns used: 3 (step 5). (5) undefined skill under the random scheme: 3 (step 11) |
| D44 no number that is not finite is written as empty | 2.4 (`non_finite_score`), 2.5 (`model_failed`), 3 (steps 8 to 13 and "Numbers that are not finite"), 5.1, 5.2, 7, 8.1 (M6), 9, 11 |
| D45 the seed's range | 2.1, 2.2, 2.4, 2.7 (`split_random`), 7, 9, 11 |
| D46 second review accepted | (1) the summary's significant digits: 2.2, 11. (2) every gate check seen to fail: 8, 8.1; `verify/smoke_test.py`, `verify/mutation_check.py`. (3) white space round a target value: 2.7, 3 (step 4), 5.1, 5.2, 5.3, 7, 9. (4) the fast profile's error: 2.4, 2.7, 3 (steps 6, 7), 7, 8.1 (M7). (5) the README: 1; `plan/test-plan.md`, task T30. (6) the self-test's own run folder: not in this spec; `verify/smoke_test.py`. (7) lines before a header: 6, 7, 9 |
| D47 when phase 1 ships | not in this spec; `docs/BACKLOG.md` |
| D48 three rulings from the CP4 session | (1) a feature value too large for the tree models: 2.5, 2.6, 2.7 (`Preprocessor`), 3 (steps 5, 8), 5.2 (`n_infinite`), 7, 9. (2) a complex-number target: 2.4, 3 (step 4), 7, 9. (3) a target cell of only white space: 2.7 (`usable_rows`, `decide_task`), 3 (steps 2, 4), 5.2 (`n_missing`), 7, 9 |
| D49 copies of a holdout row in training stop the run | 2.1 (`duplicates`), 2.2, 2.4 (`holdout_copies_in_training`), 2.5 (`holdout_copies_kept`), 3 (step 8a), 4.3, 5.2 (`input.duplicates`, `validation.n_holdout_copies`, `holdout_copy_share`), 7, 8 (F9), 10.6, 11; the cut-off is refined by D53 |
| D50 whole numbers are compared exactly | (1) integer time keys: 2.7 (`read_time`), 3 (step 3), 4.2, 5.2, 7, 8 (F7c), 9, 10.6. (2) distinct values counted exactly: 3 (step 5), 7, 9. (3) whole numbers too large for 64 bits: 2.4, 2.5, 3 (steps 1a, 3, 4, 5), 6, 7, 9; (1) is refined by D53 |
| D51 number columns as a database driver returns them | 2.5 (`unsupported_type`), 2.6, 2.7, 3 (steps 1a, 4, 5), 5.1, 5.2 (`dtype`, `target_dtype`), 6, 7, 9 |
| D52 third review accepted | (1) fractions of a second: 3 (step 3), 4.2, 7, 9, 11. (2) the six test gaps: 8.1 (M8 to M13); `verify/mutation_check.py`. (3) the fast profile's cap: 2.4 (`fast_profile_too_few_rows`), 3 (step 6), 7, 11. (4) the type matrix: 2.4, 7 ("The type matrix"), 10.6 |
| D53 rulings from the CP5 session's plan | (1) the rule needs a share and a count: 3 (step 8a), 4.3, 10.6. (2) no locked test is edited: `plan/test-plan.md`; amended by D54. (3) the message names an undeclared date column: 2.4, 3 (step 8a), 11. (4) the gate's undeclared-date run passes `--duplicates keep`: 8, 10.6; `verify/smoke_test.py`. (5) integer keys only above 2⁵³: 2.7, 3 (step 3), 4.2. (6) a target that cannot be compared; class values as written: 2.4, 3 (step 4), 5.2, 7. (7) a code of its own for the fast profile's row floors: 2.4, 3 (step 6) |
| D54 one locked test is loosened for the new argument | 2.1 (the ten parameters), 10.6; `plan/test-plan.md` ("Fourth pass"), tasks T32 and T11 in `plan/tasks.json` (the gate check `time.undeclared_warns` moves to T32) |
| D55 values approved after the CP5 session | (1) the cut-off of D49: 3 (step 8a), 4.3, 10.6. (2) a decimal that holds a whole number: 3 (step 1a). (3) limits accepted: 3 (steps 1a, 5), 9 |
| D56 phase 1 is not shipped with known defects | 1, 3 (step 8a, "What this step does not see"), 11 ("Known limits"); `docs/BACKLOG.md`. Its closing rule for the leak screen is amended by D77 point 9, D78 point 2, D80 point 2 and D81 (11, "What is a defect of the leak screen") |
| D57 entities and repeated rows (part 3 amended by D62; the names of its count and warning by D66) | (1) `group_col`: 2.1, 2.2, 2.4 (`group_column_invalid`, `too_few_groups`), 2.5 (`no_previous_value`), 2.7 (`column_roles`, `split_random`, `previous_value`), 3 (steps 2, 5, 6, 7, 8, 11, 12), 4.2, 5.2, 5.4, 7 (and the entity role of the type matrix), 8 (F10, F8b), 8.1 (M15, M16, M17, M21), 10.1, 10.7. (2) the broader screen: withdrawn by D60. (3) `duplicates="group"`: 2.1, 2.2, 2.4, 2.5 (`same_features_grouped`), 3 (steps 7, 8a), 5.2 (`n_rows_same_features`), 7, 8.1 (M22). (4) the target's infinite cells: 3 (steps 2, 5), 5.2 (`n_infinite`), 7, 8.1 (M20). The fourth review's findings 1, 4, 5 and the three-class message: 2.3, 2.6, 3 (steps 1a, 4, 9, 13 and "Numbers that are not finite", rule 6), 7, 8.1 (M14, M18); the three-class message replaced by D88 point 1 |
| D58 the tool stops and asks where it used to warn | (1) an undeclared date column: 1, 2.1 (`time_col`), 2.2 (`--no-time-order`), 2.4 (`time_order_undeclared`), 2.5 (`date_column_undeclared`), 3 (steps 5, 8a), 5.2 (`input.time_col`), 7, 8 (F7d), 11. (2) the default of D49 stays `"error"`: 2.1, 3 (step 8a). (3) a panel with no entity declared: 2.1 (`group_col`), 2.2 (`--no-entities`), 2.4 (`entities_undeclared`), 2.5 (`autocorrelated_panel_target`), 3 (step 11), 5.2 (`input.group_col`), 7, 8.1 (M19), 11. D7 and D10 are replaced in those parts. Parts (1) and (3) are replaced by D63: the two errors and the two statements stay, and the stops no longer depend on the table |
| D59 how a locked test follows a changed contract | 10.7; `plan/test-plan.md` ("Fifth pass"), tasks T39 to T47 in `plan/tasks.json` |
| D60 the broader repeat screen leaves pass 5 | 3 (step 8a: D49's rule unchanged, and what it does not see), 3 (step 7: `duplicates="group"` groups the exact copies), 5.2 (`n_holdout_copies` as a plain number), 7, 10.7, 11 ("Known limits"); `docs/measurements/CP6/` |
| D61 three rulings on the CP6 judge | (1) D49's rule whenever there is no time column: 3 (step 8a), 2.4 (`holdout_copies_in_training`), 5.2 (`n_holdout_copies`), 7. (2) `duplicates="group"` with any copy makes the scheme grouped: 3 (steps 7, 12), 5.2 (`scheme`), 7. (3) the scripts and the per-seed values of the fifth pass's bands: 10.7; `docs/measurements/CP6/bands/` |
| D62 fifth review accepted; `duplicates="group"` on the features alone | 2.1 (`duplicates`), 2.4, 2.5, 2.7, 3 (steps 6, 7, 8a, 12), 5.2, 5.4 (the copies passage), 7, 8 (F12), 8.1 (M25, M30), 10.1, 10.8, 11; amends D57 part 3 and D60's "groups the exact copies" |
| D63 the caller always states time order and entities | 1, 2.1, 2.2, 2.4 (both errors, and where the stop ranks), 2.5, 2.7, 3 (steps 5, 8, 8a, 11), 4.3, 5.2 (`input.time_col`, `input.group_col`), 5.3, 5.4 (no fixed text is false), 7, 8 (F11, F7d; every gate run says both), 8.1 (M19, M24), 10.8, 11; `plan/test-plan.md` ("Sixth pass": the loosening under D59 and D65) |
| D64 the grouped holdout; three hardening passes | (1) the holdout: 2.7 (`split_random`), 3 (step 7, property 3), 4.2, 5.3, 7, 8 (F13), 8.1 (M26), 10.8, 11. (2) findings 5 and 7: 8.1 (M23); finding 7 is pass 7. (3) and (4): not in this spec; `docs/BACKLOG.md`, `loop/loop.json` |
| D65 D59 may be applied through a shared helper | 10.8; `plan/test-plan.md` ("Sixth pass", rule 3), tasks T48 to T53 in `plan/tasks.json` |
| D66 rulings on the plan of pass 6 | (1) the rule of the grouped holdout: 3 (step 7). (2) the two warnings for a large unit: 2.5, 3 (step 7), 4.2, 5.4, 7, 8.1 (M27), 11. (3) dates written as whole numbers: 2.5, 2.7 (`read_time`), 3 (steps 3, 5, 8a), 4.2, 4.3, 4.5, 7, 8 (F14), 8.1 (M28, M29), 10.8, 11; that every value must be a date is replaced by D69 and D72. (4) no check that levels are series: 11 ("Known limits"), 10.8. (5) the two names: 2.5, 3 (step 7), 5.2, 7. (6) the codes, the step and the exit code: 2.2, 2.4, 3 (step 5). (7) the copies message: 2.4, 3 (step 8a), 5.4; the grouped holdout's draw for each class extended to any number of classes by D88 point 5 |
| D67 roadmap: feature engineering and deep learning | not in phase 1; `docs/BACKLOG.md`. D85 adds multiclass classification to the last changes of phase 1, built in this spec |
| D68 a pip-installable package | not in this spec yet: the last changes of phase 1 |
| D69 sixth review accepted (point 1 amended by D72) | (1) a column of dates with a sentinel: 2.4 (`time_column_invalid`), 2.5, 2.7 (`read_time`), 3 (steps 3 and 5, rule 2a), 4.2, 4.3, 4.5, 7, 8 (F14b), 8.1 (M31, M32), 10.9, 11. (2) `duplicates="group"` after a removed leak: 2.4, 3 (step 8a), 5.3 (rule 10), 7, 8 (F12b), 8.1 (M33), 10.9, 11. (3) what `"group"` measures: 2.5, 3 (step 7), 5.4, 8.1 (M37), 10.9. (4) `YYYYMMDDHH` and period labels: 3 (step 5), 11 ("Known limits"). (5) the text of `date_column_undeclared`: 2.5, 5.4, 8.1 (M36), 11. (6) the dormant branch: 3 ("Numbers that are not finite", rule 6) |
| D70 the fast profile and an entity larger than its cap (corrected by D72) | 2.4 (`fast_profile_group_too_large`), 3 (step 6), 4.2, 5.3 (rule 11), 7, 8 (F15), 8.1 (M34, M35), 10.9, 11 |
| D71 how the hardening passes are run | (1) the perturbation battery: 8.2, 10.9; `verify/battery.py`. (2) no new detection rule: 3 (step 5, "What rule 2a does not see"), 11; D74 counts the screen's repair as a repair and makes one exception, the `extreme_value` warning. (3) the scope of pass 7: 8 (F16 to F22), 8.2; amended by D73 |
| D72 rulings on the plan of pass 7 | (1) the date rule by distinct values, with its second clause: 3 (steps 3 and 5), 4.2, 4.3, 10.9, 11. (2) the stop after a removed leak, with no threshold: 2.4, 3 (step 8a). (3) the two fixed texts: 5.4. (4) the code `fast_profile_group_too_large` and the full profile's own error: 2.4, 3 (step 6). (5) an entity of a quarter or more is always kept; entity columns only: 3 (step 6), 4.2, 5.3, 7, 8 (F15), 10.9, 11. (6) the application's reading pinned: 2.5 (`fold_not_scored`), 5.2 (`duplicate_rows`), 7, 8.1 (M38, M39), 9. (7) the gate's launch settings: 8, 9, 10.9; `verify/smoke_test.py`. (8) who runs the two tools: 8.2; `plan/test-plan.md` ("Seventh pass"), task T60 |
| D73 what the judge's new tools found, and the order of work | (1) the previous value at repeated timestamps: 3 (step 11). (2) the leak screen: 3 (step 8). (3) one extreme cell: 3 (step 11). (4) the order of the rows of a fit: 2.6, 3 (step 9). (5) the three outcome classes and the open lists, now empty: 8.2, 11. Built in the eighth pass as D74 and D76 rule: 8 (F23 to F28), 8.1 (M40 to M51), 10.10 |
| D74 rulings on the plan of pass 8 | (1) the previous value at repeated timestamps, and the panel warning naming its baseline: 2.5, 2.7 (`previous_value`), 3 (steps 8, 11), 5.2 (`baselines`), 5.3, 5.4, 7, 8 (F23), 8.1 (M40, M51), 10.10. (2) the leak screen's repair: 2.5, 3 (step 8 and "Numbers that are not finite", rule 2), 4.2, 4.3, 7, 8 (F24, F25), 8.1 (M41, M42, M47), 9, 10.2, 10.10, 11; its fallback reading with the chosen model is replaced by D76; a categorical column's direct reading is replaced by the reading by levels, and rule 2 with too many rows marked is amended, by D77 points 3 and 5. (3) the largest row's share and the `extreme_value` warning: 2.3, 2.5, 3 (steps 9, 11), 4.2, 4.3, 5.2, 5.3, 7, 8 (F26), 8.1 (M45, M46), 8.2 (the claim for one extreme cell), 10.10, 11. (4) the order of the rows of a fit: 2.6, 3 (step 9), 7, 8.1 (M49), 9, 11. (5) the second clause of the id-like rule: 3 (step 5, rule 8b), 4.3, 7, 8 (F27), 8.1 (M50), 10.2, 10.10, 11. (6) no choice where the folds cannot choose: 2.5, 3 (steps 9, 10), 4.2, 5.3, 7, 8 (F28), 8.1 (M48), 10.1, 10.10. (7) the two tests of the judge's tools: 10.10; `plan/test-plan.md`. (8) the names: 8, 8.1 |
| D75 the caller sets the iteration cap | built with the twelfth pass, under D92: `max_iter` and `--max-iter`, 2.1, 2.2; `not_converged`, 2.5; the families it is handed to, 4.1; `input.max_iter`, 5.2 |
| D76 second rulings on the plan of pass 8 | (1) the order reading of the warning tier: 2.5, 3 (step 8), 4.2, 4.3, 7, 8.1 (M43, M44), 10.10, 11; read between rows of neighbouring distinct values since D77 point 4. (2) noise on a copy under time order: 7, 8.2, 10.10, 11 ("Known limits"). (3) `extreme_value` and its cut-off: 3 (step 11), 4.3, 10.10, 11. (4) a lag excluded under `time_col=False`: 3 (step 8), 11. (5) a caller's override of column roles, after the hardening passes: 3 (step 8), 11. (6) the battery's four stated limits, and no pair that asserts a wrong outcome counted as holding: 8.2 |
| D77 seventh review accepted; the headline says what it rests on (amends D11, D30, D33, D56, D74, D76) | (1) the statement of each feature: 2.2, 2.7, 3 (step 12a), 4.2, 5.2, 5.3 (rule 17), 7, 8 (F29, F31), 8.1, 10.11, 11. (2) the near-perfect warning: 2.5, 3 (step 12a), 4.3, 5.3 (rule 20), 7, 8 (F30), 8.1, 10.11, 11. (3) the reading by levels: 2.5, 3 (step 8), 4.2, 7, 8 (F32), 8.1, 10.11, 11. (4) the order reading without the tie fault: 2.5, 3 (step 8), 4.2, 4.3, 7, 8 (F33), 8.1, 10.11. (5) a copy with a handful of cells changed: 3 (step 8), 7, 8 (F34), 8.1, 10.11, 11. (6) a time-ordered holdout far above a quarter: 2.5, 3 (step 7), 4.3, 5.3 (rule 21), 5.4, 7, 8 (F35), 8.1, 10.11. (7) the judge-tools test: 8.2, in the form of D78 point 8. (8) the battery: 8.2, 10.11. (9) what is a limit of the screen: 11, amended by D78, D80 and D81 |
| D78 rulings on the plan of pass 9 (amends D77 points 1, 3, 7 and 9) | (1) the list in the headline and in the summary: 2.2, 3 (step 12a), 5.2, 5.3 (rule 19). (2) a carrier below 0.98 is named there: 8.2, 11. (3) copies shuffled together: 3 (step 12a), 4.3, 7, 8 (F31). (4) eight bands or fewer warned about: 11, in the words of D80 point 3. (5) unseen levels not scored, and the floor of the reading: 3 (step 8), 4.2. (6) a column of codes excluded, with the `group_col` sentence: 2.5, 3 (step 8), 5.4, 11. (7) the details: 2.5 (`shuffled_score_not_computed`, `holdout_far_above_quarter`), 3 (steps 7, 8, 12a), 4.2, 4.3. (8) each pass's judge-tools test: 8.2; `plan/test-plan.md` ("Ninth pass") |
| D79 the CP10 harness session finished on Opus | not in this spec: which model ran the session |
| D80 rulings on the CP10 prototype (amends D78; extends D79) | (1) the floor of the list and its stand-in: 2.2, 3 (step 12a), 4.3, 5.2, 5.3 (rule 18), 8.1, 10.11. (2) the carrier claim, and D36's stated limit: 8.2, 11. (3) the few-band case: 11. (4) copies up to sign: 3 (step 12a), 4.3, 7, 8.1. (5) `shuffled_score_not_computed`: 2.5. (6) who rules: not in this spec |
| D81 how the carrier claim reads its floor (clarifies D80 point 2) | 8.2 (the unperturbed run's floor, only a rise failing, and the six outcomes), 11 (a coded copy that lowers the headline), 10.11 |
| D82 every role on Opus while the Fable allowance is out | not in this spec: which model runs each role of the loop |
| D83 complex build tasks at `xhigh` effort | not in this spec: the effort of a tier of the loop |
| D84 Fable at `high` effort at most; D82 ends | not in this spec: the routing of the loop's roles |
| D85 multiclass classification (lifts the deferral in D4; adds to D67) | (1) the headline, the mean over the classes of their ROC AUC against the rest, baseline 0.5, skill 2 × AUC − 1: 2.7 (`class_roc_auc`, `roc_auc_ovr`, `skill`), 3 (steps 9, 11, 12, 12a), 5.2 (`headline.metric`, `cv.metric`), 5.3 (rules 4, 23), 8 (F36), 10.12. (2) each class's AUC beside it: 2.2 (`per class:`), 3 (step 11), 5.2 (`headline.class_scores`), 5.3 (rule 22), 8.1 (M79), 11. (3) every two-class rule extended: the leak screen and its tier, 3 (step 8), 4.2, 4.3, 8 (F39, F40), 8.1 (M72, M73, M80); the class floors and the small-holdout warning, 2.4, 2.5, 3 (step 6), 4.2, 8 (F38), 8.1 (M75); stratification and the grouped draw for each class, 2.7 (`split_random`), 3 (step 7), 8.1 (M70, M71); the fast profile's cap, 3 (step 6); the predictions, a probability for each class, 2.3, 5.1, 5.3 (rule 3), 8 (F37, F42). (4) settled by D88. Scope: 1. Limits: 11 |
| D86 real-data experiments live in `experiments\`, outside the package | not in this spec: the experiments are not part of the package |
| D87 the Dow Jones dashboard is committed with its data inside it | not in this spec: a report file of an experiment |
| D88 multiclass classification as built: the rulings D85 point 4 asked for (amends D4, D6, D11, D14, D23, D57, D66; completes D85) | (1) the task rule: `task="auto"` makes text of three or more values a classification and still stops a numeric target of 3 to 20 values, with a new message; `task="classification"` for any number of classes; `task.type` unchanged, `positive_class` null: 2.4 (`task_ambiguous`, `task_unsupported`), 2.5 (`whole_number_regression_target`), 2.7 (`decide_task`), 3 (steps 1a, 4), 5.2 (`task`), 5.4, 7, 9, 10.12 (A), 11. (2) the metric and what is written: `roc_auc_ovr`, `headline.class_scores`, `predictions.csv` with `p_0` onwards, the summary's line, the class codes, the seam's (rows, k): 2.2, 2.3, 2.6, 2.7, 3 (steps 4, 9, 11, 12, 12a), 4.2, 5.1, 5.2, 5.3 (rules 3, 4, 17, 22, 23), 5.4, 7, 8 (F36, F37, F42), 8.1 (M77, M78, M79, M81), 10.1, 10.12 (B), 11. (3) a class below the floor stops the run, `class_missing`, folds and resamples that lack a class not scored, the cap a simple sample: 2.4 (`too_few_rows`, `class_missing`), 2.5 (`fold_not_scored`, `small_holdout`), 3 (steps 6, 7, 12), 4.2, 7, 8 (F38, F41), 8.1 (M74, M75, M76), 10.12 (C), 11. (4) the leak screen: rule 1, each reader with a probability per class and the macro skill, the direct reader of as many leaves as classes, the floor of the reading by levels for each class, the class reading: 2.5 (`strong_single_column`), 3 (step 8), 4.2, 4.3, 7, 8 (F39, F40), 8.1 (M72, M73, M80), 10.12 (D), 11. (5) the grouped scheme: the tie rule and the draw for each class: 3 (step 7), 7, 8.1 (M70, M71), 10.12 (E), 11. (6) run time, and no cap: 4.1, 9, 10.12 (F), 11. Consequence: the judge's two other tools, 8.2; the long proofs on the owner's machine, 10.12 |
| D89 the project runs anywhere | (1), (2) the README's commands and their test: 1 (the package and where it is run from); `tests/test_readme.py`. (3) what `python` stands for: 1, 9 (the stack is the owner's machine's); `CLAUDE.md`. (4) the long proofs on GitHub's runners: not in this spec; `.github/workflows/long-proofs.yml` |
| D90 a caller's override of column roles (builds D76 point 5; amends D2, D19, D24, D66) | (1) the argument `roles` and `--role`: 2.1, 2.2, 2.4 (`input_error`, `column_not_found`), 2.7 (`column_roles`). (2) what can be forced in, the refusal and `role_overridden`: 3 (step 5, "The caller's override"), 2.4 (`role_override_refused`), 2.5. (3) a suspected leak forced in: 3 (step 8), 2.5 (`leak_screen_overridden`), 5.2 (`leak_rule`). (4) forced out: 3 (steps 5, 7, 8, 8a), 5.2 (`reason`). (5) the invariant and `input.roles`: 5.2, 5.3 (rules 24 and 25). The failure modes F43 to F48 and the faults M82 to M93: 8, 8.1; the judge's other tools: 8.2; what was measured: 10.13; the stated limits: 11 |
| D91 after the review of the override: copies hidden by a forced-in column are named, not stopped; the date warning stands (amends D90 points 2 and 4; adds to D49, D60, D62, D66) | (1) every feature is compared, and `copies_rule_bypassed` says when a forced-in column has hidden copies: 3 (step 5, "A column forced in can hide copies"; step 8a), 2.5, 5.3 (rule 10), 11 (the stated limit); F49, M94, M95 and M98: 8, 8.1. (2) a date column forced in is still named: 3 (step 5), 2.5 (`date_column_undeclared`), 11; M96: 8.1. (3) `input.roles` is plain text: 5.2; M97: 8.1. The command line and a leading dash: 2.2, 11. What the review measured: 10.13, F |
| D92 the caller chooses the model families; the network is one of them and no default (amends D8, D25 and D67; builds D75) | (1) `models` and `--models`, the five names and their fixed order, the default sets: 2.1, 2.2, 2.4, 2.6, 4.1, 5.2 (`input.models`), 5.3 (rule 26). (2) the network is not a default: 4.1. (3) `default_family_left_out`: 2.5. (4) `max_iter`, `--max-iter` and `not_converged`: 2.1, 2.2, 2.5, 3 (step 9, which names both), 4.1, 5.2 (`input.max_iter`), 5.3 (rule 27). (5) the `network` family and (6) its stopping rule: 4.1, 11. The failure modes F50 to F56 and the faults M99 to M108: 8, 8.1; the judge's other tools: 8.2; what was measured: 10.14; the stated limits: 11 |
| D93 after the review of the network: it stops on the loss of its inner rows, in a loop of the tool's own (amends D92 points 5 and 6) | the loop, step by step, the inner tenth and why the rule reads the loss: 4.1; `not_converged` for the network by the tool's own count: 2.5, 4.1; `--models` given once: 2.2; the failure mode F57, its dataset and check: 8; M109 to M112: 8.1; what was measured: 10.1, 10.14; the stated limits (comparing runs, the inner tenth, small folds): 11 |
| D94 to D98 predicting ahead: `forecast()`, up to five series, the other columns, SARIMA, how a forecast is judged | 13 |
| D108 a caller's settings for a model, and the headline that stays what it was | `params`, every combination and nothing else, what the holdout decides (nothing): 2.1, 2.8, 3 (steps 9 and 10), 5.2, 5.3 (rule 29); the failure modes F58, F59, F60, F63 and M114, M125, M128: 8, 8.1; the same for `forecast()`: 13.11 |
| D109 the `lasso` and the `svm`, families a caller names and no defaults | the fixed order of seven, their usual settings, one fit of each step by step: 4.1, 4.1.2, 4.1.3; `svm_rows_drawn`, `not_converged` for both: 2.5, 5.3 (rules 27 and 30); F64 to F66 and M120 to M124, M127: 8, 8.1; what was measured: 10.15; the stated limits: 11 |
| D110 how a parameter is said, what each takes, and what is refused | one value, several, a range; the limits of 200 and 1,000: 2.8; every parameter: 4.1.1; `--param` and the `params` command: 2.2; F67 and M115, M116, M119, M126, M129: 8, 8.1 |
| D111 the number of folds compares models and moves nothing else | `folds`: 2.1, 2.8, 3 (steps 7, 8 and 9), 5.2, 5.3 (rule 28); F61, F62, M117 and M118: 8, 8.1 |
| D112 the judge of the pass | ten checks, sixteen small faults, the two other tools: 8, 8.1, 8.2; `forecast()`'s: 13.8 |
| D103 to D106 the `predalpha` family of `forecast()`, named and never a default; what it is handed; how far the next row moves; its judge | 13.1, 13.5, 13.6, 13.8, 13.9, 13.10 |

## 13. Predicting ahead: `forecast()` (D94 to D106, D108 to D112)

### 13.1 The function

```python
predictable_professor.forecast(data, target, time_col, steps=1, season=None, group_col=None,
                     roles=None, models=None, max_iter=1000, seed=0, out_dir=None,
                     n_jobs=-1, folds=3, params=None)
```

It returns a `ForecastResult`. `data`, `target`, `roles`, `max_iter`, `seed`,
`out_dir` and `n_jobs` are as in `profile()` (2.1).

| Argument | Takes | Means |
|---|---|---|
| `time_col` | a column's name | the column that orders the rows, in a form of step 3 |
| `steps` | a whole number, 1 to 60 | how many rows after the last one to predict |
| `season` | `None`, `False`, or a whole number 1 to 60 | rows in one season; `False` or 1 is none; `None` takes the season usual for the spacing (13.3) |
| `group_col` | `None`, `False` or a column's name | `None` and `False`: the table is one series. A name: the column that tells up to five apart |
| `models` | `None` or a list, tuple or set of names | of `linear`, `lasso`, `tree`, `forest`, `boosting`, `svm`, `network`, `sarima`, `predalpha`, run in that order whatever the order passed; `None` is `linear`, `forest`, `boosting`, `sarima`. `predalpha` (13.10) runs only where it is named (D103), and so do `lasso` and `svm` (D109) |
| `folds` | a whole number, 2 to 20 | how many selection folds choose the configuration (D111; 13.3) |
| `params` | `None` or a mapping | the settings to try for each family (D108; 13.11) |

Any other value is an `InputError` before anything is loaded.

### 13.2 The table

1. Load, read numbers and dates, and leave out the rows with no target or no
   time as steps 1 to 3 do. The target must be numeric (`task_unsupported`).
2. The roles of the other columns are those of step 5, with the caller's
   `roles`. A table with no other column is allowed.
3. Each series is its rows in time order. A repeated timestamp in a series
   stops the run (`repeated_timestamps`), and so do more than five series
   (`too_many_series`) and an empty cell of `group_col` in a usable row
   (`group_column_invalid`).
4. Each series keeps its latest 3,000 rows (`older_rows_left_out`), and needs
   40 (`too_few_rows`) and two distinct values (`target_constant`).

The errors of a table of several series name the series. Beyond the rows and the
split, which are each series' own, the table is read as one: a column has one
role in the run, so one excluded for what it gives away in one series is
excluded for all (D95, corrected with D100).

### 13.3 Spacing, season and split

**The clock (D101).** Rows are put in order by the moment they stand for. The
calendar is read on the clock the table is written in, and every time in the
output is on that clock: a column with a named zone on that zone's, text with
an offset on the offset's, a column with neither as it stands.
`input.time_zone` names it: the zone; `UTC` or `UTC+05:30`; both offsets, or
`offsets as written`, where the rows carry more than one (later times then
take the last row's); null where the table gives none.

**Spacing** is read from those times: monthly, quarterly, half-yearly or yearly
(one row a month at most: on one day of it, cut to the month's length; on one
weekday of one week of it; or always in its first or its last week), business
days, half-hourly, hourly, daily, weekly, or another fixed gap; at least 90% of
the gaps must be one unit long. The first two need one time of day throughout.
Whole days are counted on the clock, hours and less in moments. Dates written
`YYYYMMDD` are read as dates and months written `YYYYMM` as months, and are
written back so. The usual season is 12, 4, 2, none, 5, 48, 24, 7, 52 and none
in that order. A series spaced otherwise is irregular: it has no season and its
forecast no dates (`uneven_spacing`); a regular one with some longer gaps gets
the same warning with their number.

**The next dates** of rows by the month are the month's last day where every
row's is; the day the rows stand on, cut to the month's length (the 30th is
followed by the 30th); the same weekday of the same week; the month's last or
first weekday where three in four rows stand on it (a trading day moved by a
holiday is followed by the usual one). Otherwise, and where a time would be past
the last one a timestamp can hold, they are null, with `no_dates_ahead`.

A season is used only where two of them and two rows lie before the last
fold's first origin; otherwise `season_not_used`, and the run goes on with
none.

**The split** of *n* rows: the latest quarter, rounded up, is the holdout; the
rows before it, `cut` of them, are the training rows. An **origin** is the row
a forecast starts from. The holdout's origins are every row from `cut - 1` to
`n - 1 - steps`, so that each sees all its steps; at least ten are needed, and
more steps than allow it stop the run with `steps_too_large`, which names the
most.

**The folds:** three, or as many as `folds` asks for, ending at the same
distances between the first and the last, each end once: a short series has room
for fewer, and where the caller asked for another number than three a
`fewer_folds` warning says how many. The last ends at 80% of the training rows, or earlier so that five
origins lie after it; the first at half of them, or later where two seasons
need it. A fold is fitted on the rows before its end and scored on every
origin from its last row on whose steps all lie before the holdout, at up to
six steps spread evenly from 1 to `steps`. The leak screen reads its own three
folds, those of `folds` 3, whatever the number asked for (D111).

### 13.4 Skill

At each step, 1 minus the model's mean squared error over that of the best
**simple guess** on the same rows: `last_value`; `drift`, the last value plus
the training rows' mean change for each step; `training_mean`; and with a
season `last_season`, the latest value a whole number of seasons before the
row predicted, and `last_season_and_trend`, that plus the mean change over
those seasons. The first among equals. Where the best is exact, its error under
a billionth of the training rows' standard deviation, the step has no skill
(null). A fold's score, and the headline, are the mean over the steps
that have one. The best configuration by the mean of its folds (`cv_skill`) is
used, the earlier in the models table among equals; where a simple guess is
exact on every fold and none has a skill, the one with the smallest error
(`cv_rmse`); where it cannot be fitted on the training rows, the next. Then:

- it is fitted on the training rows and scored on the holdout, once;
- it is fitted again on every row, and predicts from the last one
  (`refit_failed` when that cannot be done: the training fit predicts).

**The interval** is the middle 95% of 1,000 resamples of the holdout's
origins in blocks as long as the forecast or the cube root of their number,
the longer; none under 30 origins or four blocks (`no_interval`). With *b*
blocks in the origins (their number over the length, not rounded) each end is
moved away from the skill by the factor *t*(0.975, *b* − 1) / 1.96 ×
√(*b* / (*b* − 1)), *t* being Student's, and the high stops at 1 (D102). **The
verdict** `beats_simple_guess` is `yes` when the interval lies above 0, `no`
when a simple guess was used, or the skill is not above 0 or has no value,
else `unclear`.
**`low` and `high`** (D102) at step *h*, of the *m* origins' errors (actual
minus predicted) there. The *m* origins hold *m* / *h* stretches that are apart.
With ten or more, the forecast plus the errors ranked `floor(0.1 (m + 1))` and
`ceil(0.9 (m + 1))`. With fewer, the forecast less and plus *t*(0.9, the larger
of 1 and *m* / *h*) times the root of the errors' mean square. Either way the
range is moved out to hold the forecast itself. **`simple`** beside them is what
the best simple guess of that step (`steps`) says from the last row.

### 13.5 The configurations

In the order of the models table: the simple guesses; then each family named,
its settings on the past values, then, where the table has a feature, the same
settings with the columns (`linear-0`, ..., `linear-0-columns`, ...). These are
the settings of a family the caller set no parameter of (13.11).

| Family | Settings |
|---|---|
| `linear` | `alpha` 1, 0.01, 100 |
| `lasso` | `alpha` 0.01, 0.001, 0.1 (D109) |
| `tree` | scikit-learn's own |
| `forest` | `min_samples_leaf` 1, 5, a third of the inputs at each split |
| `boosting` | `max_leaf_nodes` 31, 7, learning rate 0.1, 100 trees |
| `svm` | `C` 1, `gamma` `"scale"`; `C` 10, `gamma` 0.01; at most 5,000 rows a fit (D109) |
| `network` | (32), `alpha` 0.01; (100), `alpha` 0.0001, trained as in 4.1 |
| `sarima` | with a season *m*: (0,1,1)(0,1,1), (2,0,1), (0,1,1), (1,1,1), (1,0,0)(0,1,1), (1,1,1)(0,1,1), (2,0,1)(0,1,1), (1,0,1)(1,0,1); without: (2,0,1), (0,1,1), (1,1,1), (1,0,0), (2,1,2), (0,2,2) |
| `predalpha` | one configuration, `predalpha-0`, with PredAlpha's own settings; it reads the past values alone (13.10) |

**A family that reads the past as a table** has one model for each step. Its
rows are the origins whose step lies before the end of the fit; its inputs the
latest value and the change to it from each of the values before it, 12 in
all, or the season and one more, or fewer where the first fold is short; its
target the change from the origin to the step. With the columns, their values
on the origin's row are prepared as in step 9, on the rows of the fit.

**`sarima`** is statsmodels' `SARIMAX`, with a constant only where nothing is
differenced unless `trend` says otherwise (13.11), on the target standardised over the rows of the fit. A fit reads
the latest 1,000 of its rows, or twelve seasons where the season is above 24,
and fails its configuration on fewer than its lags need. Its warnings do not
reach the caller.

**The leak screen** of step 8 reads each feature, over the training rows and the
folds, against (D100): the target of a later row; its change from the origin's
row to that one; its change of that one row; and, where every training target is
above zero, the two changes as shares of the value they start from. Each stands
beside what the target's own past says: a straight line, fitted on all the
training rows that have them, on the target's level, its latest changes (no more
of them than leaves two rows for each number fitted) and last season's; for
the later value, the best of that, the last value and the same time last season,
on the rows the folds validate on.
It is asked at every step up to twelve, and to five at least; beyond twelve at
twelve spread evenly, and for each numeric column at the two steps it follows
most closely, by its changes against the target's and by itself against the
target's change of one row. A column that rule 2 would exclude at any
step, in any series, is excluded from all (`suspected_leak`), or kept and
named where `roles` says so (`leak_screen_overridden`); one that rule 3 or the
order reading names is warned about (`strong_single_column`).

**`columns_decide`** (D100) is raised where the configuration used reads the
columns and its skill over the folds is 0.25 or more above that of the best one
that does not; it names the columns and asks whether each was known on the date
of its row. A column that holds a part of what comes later passes the screen and
is caught here.

### 13.6 Output

With an output folder, `forecast.json`, `forecast.csv` and `backtest.csv`; and
`how_far.csv` where the `predalpha` family measured it (13.10). Each record of
`series` holds `how_far`, null where it did not.

- **`forecast.csv`**: `series,step,time,forecast,low,high,simple`.
- **`backtest.csv`**: `series,origin_row,step,row,time,y_true,y_pred,y_simple`,
  one line for each origin and step of the holdout; the rows are zero-based
  positions in the table, `y_simple` the best simple guess at that step.
- **`forecast.json`**: `meta` (with `kind` `forecast`), `input` (with
  `time_zone`, `folds` as asked and `params` as they ran, `{}` where nothing was
  set), `rows` (the
  six counts add up to `loaded`), `columns`, `headline` (`metric`
  `skill_over_simple_guess`; `skill`, the mean of the series'; `n_series`;
  `n_beats_simple_guess`), `series`, `warnings` (as in 5.2, and the series),
  `limitations` (seven sentences). Each record of `series` holds its name (null
  for one series), counts, first and last times, spacing, season and how it
  was decided, `headline` (skill, interval, model, its inputs, the verdict),
  `steps` (skill, `rmse`, `mae`, the best simple guess and every guess's
  error), `forecast`, `cv` and `models`.

Every number follows from `backtest.csv`. No number is not finite (D44); on one
machine the same call gives the same files at any `n_jobs`, apart from
`meta.timing`, whether it is the first call of its process or a later one: the
libraries a run computes with are loaded before their threads are limited
(D97). Across machines a SARIMA's last digits can differ (13.9).

Warnings of `forecast()` alone: `rows_without_target`, `uneven_spacing`,
`season_not_used`, `older_rows_left_out`, `simple_guess_used`,
`no_better_than_simple`, `refit_failed`, `no_dates_ahead`, `columns_decide`,
`how_far_not_measured` (13.10), `fewer_folds` (13.3). `svm_rows_drawn` and
`not_converged` are as in 2.5, one of each for a series.
`near_perfect_headline` is raised where any step has a skill of 0.98. Whole-number
times are written as whole numbers.

### 13.7 The command line

```
predictable-professor forecast --data FILE.csv --target COLUMN --time-col COLUMN --out FOLDER
       [--steps N] [--season N | --no-season] [--group-col COLUMN]
       [--role COLUMN=ROLE]... [--models NAME[,NAME...]] [--max-iter N]
       [--folds N] [--param FAMILY.NAME=VALUES]... [--seed N] [--n-jobs N]
predictable-professor params --forecast [--family NAME]
```

`--param` and the values it takes are those of 2.2. For each series whose chosen
configuration is of a family the caller set parameters of, the summary has a line
`  setting:` after the one of its skill: the setting, a SARIMA's orders as
`(p, d, q)(P, D, Q)`, and out of how many. Exit codes as in 2.2.

### 13.8 The judge

`verify/forecast_check.py` holds the twenty-nine checks and the forty-one broken
copies (P1 to P41) that prove them; `--list` and `--matrix` print both. Its four
bands of the value were measured over 30 seeds (`docs/measurements/CP14/bands.txt`),
and its four of how far likewise (`docs/measurements/CP16/bands.txt`; D106).
**The seven checks of the fifteenth pass (D112)** assert no band. They ask that
the settings in the models table are those the caller gave, in order (P34); that
every configuration has as many fold scores as folds were asked for (P35); that
the forecast of a SARIMA of a given order is the one statsmodels makes of it, by
the judge's own fit (P36); that neither the holdout nor any verdict of the leak
screen moves with the number of folds (P37); that a setting of PredAlpha reaches
it, by the judge's own walk, and that `how_far` is of the setting whose sizes
came closest before the holdout (P38, P40); that a fit on drawn rows is named
(P39); and that `params` for a family that does not run stops the call (P41).
`verify/forecast_mutations.py` runs the forecast tests on those copies and on
fifty-eight more (Q1 to Q58). A test that fails on the good copy is left out of the
others, where it would seem to catch every fault.

### 13.9 Stated limits

- The holdout is scored with parameters fitted once, before it. A forecaster
  who fits again every month would do somewhat better.
- A column corrected or filled in after its date cannot be told from one that
  was known: the skill is then too high.
- A column that holds the target further ahead than the forecast goes, and than
  five rows, is not screened there.
- A column that holds a part of what comes later (a centred average, a sign of
  tomorrow's change, a later change with noise) passes the leak screen. The
  forecast that rests on it is questioned by `columns_decide`, but where it adds
  less than 0.25 of skill nothing names it.
- An honest column that repeats the past can be warned about by
  `strong_single_column` in a very smooth or steadily growing series. Measured on
  eleven honest columns, eight kinds of series and three lengths
  (`docs/measurements/CP15/leaks.txt`): one or two series in twenty of those two
  kinds, and none was excluded.
- Missing dates are not filled in: the rows on either side are neighbours.
- One season. A series with a daily and a weekly one has the one it is given.
- The low and the high come from one stretch of the past, with errors of
  neighbouring origins alike: they are rough. Measured where 80% is meant
  (`docs/measurements/CP15/ranges.txt`): 75% to 96% held, by the
  kind of series and the steps; on random walks 78% to 89%. A series
  that grows by a share of itself outgrows them: 59% to 90% held.
- The interval of the skill is approximate. Measured against the skill the
  chosen fit has on 12,000 further rows, where 95% is meant
  (`docs/measurements/CP15/intervals.txt`): 94% to 98% held, but for
  89% at 12 steps on a seasonal series of 300 rows and 83% at 12 steps on one of
  400 rows with no season, where the misses are of a true skill above the
  interval: the skill measured leans low where a holdout is short.
- Later times of rows that carry more than one offset, with no named zone, are
  on the last row's offset: right by the date, and an hour out where the clocks
  change in between.
- Five simple guesses are compared on the holdout and the best is the
  baseline: the skill leans low, more so on a short holdout.
- A SARIMA's fit can end at slightly different parameters on another processor.
  On the README's example, under five of OpenBLAS's kernels: the forecasts agree
  to about three parts in a million (182.193 and 182.192), and one setting that was
  not chosen has a fold skill of 0.092 under one and 0.108 under another. So a fit
  can be named by `not_converged` on one machine and not on another, and where two
  settings are nearly equal the folds could choose another one there.
- Columns known in advance (a holiday, a planned price) are read only on the
  starting row.
- The limits of the `predalpha` family are in 13.10, and those of `params`,
  `folds`, the lasso and the svm in 11: they hold here too. A forecast has fewer
  rows to choose on than a table has, and many settings are the easier to choose
  among by luck.

### 13.10 The `predalpha` family, and how far the next row moves (D103 to D106)

`predalpha` is [PredAlpha](https://pypi.org/project/predalpha/), a sixth pinned
library, imported only by a run that names it. It is a family of `forecast()` alone,
the last in the fixed order, and is in no default set: it runs where `models` names
it. `profile()` refuses the name.

**What it is handed.** Changes, not values: `percent` where every training row of
the series is above zero (the value over the one before, less 1), `difference`
otherwise. Under `percent` a later value of zero or below fails the family. Each
series is one market of its own; the other columns are not handed to it.

**One walk.** For each origin in turn PredAlpha says what it expects of the next
row, is then handed that row, and learns from it. What it says from an origin is
made from the rows up to that origin and no other. It goes on learning through the
holdout. The rows a fit ends at play no part.

**Its value** *h* steps after origin *t*, with *c* the change it expects of row
*t* + 1: the value at *t* times (1 + *c*) to the power *h* under `percent`, the
value at *t* plus *h* × *c* under `difference`. It is a candidate in the folds as
every configuration is.

**Where it cannot speak.** It says nothing until it has seen more than 120 changes
(the first origin it speaks from is row 121), nor where the series stands still. A
configuration asked of an origin it says nothing from fails: the first fold's first
origin must be row 121 or later, so a series with no long season needs 326 rows. Its
record is then `failed` with the reason, `model_failed` names it, `how_far` is null
and no `how_far.csv` is written for that series.

**`how_far`**, where a configuration of the family was fitted in the folds,
whichever configuration was used for the value. With several settings (13.11) it is
of the one whose expected sizes came closest, in mean squared error, to the sizes of
the changes from the first fold's end to the last training row, the first among
equals: the holdout has no part in that choice (D112). Every holdout row is predicted from the row before it,
whatever `steps` is. Where PredAlpha said nothing of some holdout row, or of the row
after the last, it is null all the same, with one `how_far_not_measured` warning.

| Key | Holds |
|---|---|
| `model`, `change`, `n_rows` | the configuration, `predalpha-0` unless several were tried; `percent` or `difference`; the holdout rows |
| `skill` | 1 minus the mean squared error of the size expected over that of the best simple guess of size on the same rows; null where that guess is exact |
| `skill_low`, `skill_high`, `interval_level`, `interval_reason` | the interval of 13.4, at one step |
| `beats_simple_guess` | `yes` where the interval lies above 0, `no` where the skill is not above 0 or has no value, else `unclear` |
| `rmse`, `simple_guess`, `simple_rmse`, `simple_rmses` | the root of each mean squared error; the guess used, the first among equals |
| `range_level`, `inside` | 0.9, what PredAlpha's low and high are made to hold; the share of the holdout rows whose change lay between them, the ends counting |
| `groups` | the holdout rows in five groups by the size expected, the smallest first, a row of rank *r* (from 0, equal sizes in row order) in group *r* × 5 // rows: `group`, `n_rows`, and the mean size `predicted` and `actual` |
| `next` | of the row after the last: `time`, `expected_change`, `size`, `low_change`, `high_change`, and `forecast`, `low`, `high`, the last value moved by each of those changes |
| `evidence` | `direction_pot` and `size_pot`: the highest value each of PredAlpha's two pots has stood at, over the whole series |
| `limitations` | three sentences |

**The size expected** of a row is the mean absolute change over the equally likely
changes PredAlpha gives for it. **The size that came** is the absolute change.

**The simple guesses of size,** each from the sizes of the changes before the row:
`last_change`, the one before; `last_20`, the mean of the latest 20; `last_250`, of
the latest 250, or of all where there are 60 to 249; `all_before`, of all, 60 at
least; `fading_average`. For that one the squares of the sizes are averaged with a
weight of 0.06 on the latest and 0.94 on the average so far, starting at the first
square; its root is a spread, and the guess is that spread times the mean, over the
earlier rows, of each row's size over the spread it stood beside, with 60 such rows
at least.

**`how_far.csv`**: `series,origin_row,row,time,y_true,change,expected_change,size,simple_size,low,high`,
one line for each holdout row: the rows are positions in the table, `change` the
change that led to the row, `size`, `low` and `high` what PredAlpha said from the
row before, `simple_size` the guess used. Every number of `how_far` but the evidence
follows from it and the series. `ForecastResult.how_far` is that table, empty where
nothing was measured. `meta.versions` holds `predalpha` where it was named.

**Stated limits.** The other families are fitted once before the holdout and
PredAlpha learns through it. How far is of the next row only. The size is measured
against simple guesses, not against a model of volatility such as GARCH. Which
simple guess is the best is picked on the holdout, so the skill leans low. On a
steady series its range is not tested by a storm. Several series are walked apart,
though PredAlpha can read markets together. The low and high of `forecast.csv` are
not PredAlpha's. It is early research and built for prices: nothing in a result is
investment advice.

### 13.11 The caller's parameters (D108, D110)

`params` is what it is for `profile()` (2.8): the same ways to give a value,
several or a range, the same order, the same limits of 200 values and 1,000
settings, the same errors. A forecast is always a regression, so the parameters
of the numbers' task are those there are: **for the seven families of 4.1 the
table of 4.1.1,** with one difference in what is not set, the network's
`hidden_layer_sizes` of (32) and `alpha` of 0.01, its first usual setting here.
A configuration is run on the past values and, where the table has a feature,
again with the columns.

**`sarima`:**

| Parameter | Default | Takes |
|---|---|---|
| `p` | 2, or 0 with a season | a whole number from 0 to 12 |
| `d` | 0, or 1 with a season | a whole number from 0 to 2 |
| `q` | 1 | a whole number from 0 to 12 |
| `P` | 0 | a whole number from 0 to 2 |
| `D` | 0, or 1 with a season | a whole number from 0 to 2 |
| `Q` | 0, or 1 with a season | a whole number from 0 to 2 |
| `trend` | auto | auto, n or c |
| `enforce_stationarity` | true | true or false |
| `enforce_invertibility` | true | true or false |

The season's length is the series' own (13.3), not a parameter. `trend` `"c"`
adds a constant, which on a series differenced once is a steady drift, and
`"n"` none; `"auto"` is `"c"` where nothing is differenced and `"n"` elsewhere.
A setting with a seasonal order on a series with no season fails, with the
reason, and one of zeros runs. `models[].params` holds `order`,
`seasonal_order` and what else was set. More lags cost time: on 500 hourly
rows, a season of 24 and two folds, (1,1,1)(0,1,1) took 7 seconds and
(2,1,2)(2,0,1) took 84 (`slow_sarima.txt`).

**`predalpha`:** the numbers among PredAlpha's own settings, each with the
library's default; their meaning is the library's
(`predictable_professor.model_params(ahead=True)` has a line on each). What a setting
does not allow PredAlpha itself refuses, and that configuration fails.

| Parameter | Default | Takes |
|---|---|---|
| `shrinkage`, `size_shrinkage` | 400, 100 | a number above 0 |
| `memory_half_lives`, `vol_half_lives` | 60, 250, 1000; 10, 60 | numbers above 0 joined by x |
| `extra_shrinkages`, `lasso_penalties` | 1600, 6400; 1, 2, 4, 8 | numbers above 0 joined by x |
| `drift_half_life`, `long_half_life`, `slow_half_life` | 1000, 1000, 250 | a number above 0 |
| `move_cap` | 3 | a number above 0 |
| `forecast_cap`, `published_cap` | 0.25, 1 | a number from 0 to 1, the ends left out; a number above 0 |
| `house_share`, `tax`, `date_cap` | 0.5, 0.0002, 0.75 | a number from 0 to 1, 1 left out, and 0 but for `tax` |
| `range_step` | 0.02 | a number above 0 |

Each setting is one more walk through the whole series.
