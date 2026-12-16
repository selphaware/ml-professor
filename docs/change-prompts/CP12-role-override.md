# CP12 — phase 1, pass 11: a caller's override of column roles

**What this file is.** Like CP11, a record and a contract, not a prompt that
started a loop session. Sections 1 to 9 are the contract of the pass: the
application, the reference and the tests were each built from them, apart
from one another. The last section says how the pass was run and what was
proven.

**Decisions:** D76 point 5 (the override is built after the hardening
passes), D90 (the rulings of this pass).

## 1. The invariant

A call that passes no `roles` (`roles=None`, `roles={}`, no `--role` on the
command line) produces what it produced before the pass, in every file and
every number, but for one new key: `input.roles`, an empty object.
`meta.schema_version` stays 1. The nine limitation sentences are unchanged.

## 2. The argument

```python
mlprofessor.profile(data, target, task="auto", time_col=None, gap=0,
                    profile="full", seed=0, out_dir=None, n_jobs=-1,
                    duplicates="error", group_col=None, roles=None)
```

`roles` is the twelfth parameter. It is `None` or a mapping (a `dict`, or
any `collections.abc.Mapping`) from a column's name to one of two texts:
`"feature"` or `"excluded"`. `None` and an empty mapping say nothing and are
the same call.

**An invalid `roles` is an `InputError`, before anything is loaded**, like
every invalid argument:

- `roles` is neither `None` nor a mapping (a list of pairs, a text, a number,
  `True`);
- a key is not a `str`;
- a value is not exactly `"feature"` or `"excluded"`: any other text
  (`"Feature"`, `"target"`, `"time"`, `"group"`, `""`), or a value that is
  not text;
- a key equals `target`; or equals `time_col` or `group_col` when that
  argument names a column. Those three roles are said by their own
  arguments.

**A key that is no column of the table is `column_not_found`**
(`ColumnNotFoundError`), raised where a `target` that is no column is: after
the table is loaded, among the errors of steps 1 to 4, with a statement
unsaid as with both made. The message holds every such key. When `target`,
`time_col` or `group_col` is no column either, which of them the message
names is open.

**The command line:** `--role COLUMN=ROLE`, any number of times.

```
python -m mlprofessor profile --data FILE.csv --target COLUMN --out FOLDER
       (--time-col COLUMN | --no-time-order)
       (--group-col COLUMN | --no-entities)
       [--task auto|classification|regression] [--gap N]
       [--profile full|fast] [--seed N] [--n-jobs N]
       [--duplicates error|keep|group]
       [--role COLUMN=ROLE ...]
```

The value is cut at its **last** equals sign: what stands before it is the
column's name, as it is, and what stands after it the role (`--role
a=b=feature` names the column `a=b`). Refused when the command line is
parsed, exit 2, as `--task` is: a value with no equals sign; an empty
column name; a role that is not `feature` or `excluded`; the same column
given twice with two different roles. The same column given twice with the
same role is one statement. Everything else is the function's: `--role
x=feature` where `x` is the target is the function's `InputError`, and a
column that is not in the file is `column_not_found`, exit 3.

## 3. Step 5: the roles that need no target

The override is applied in step 5, column by column. For a column that
`roles` does not name, nothing changes.

**`"excluded"`.**

- The rules of step 5 give the column the role `feature` (rule 6c or 8c):
  it gets the role `excluded` and the reason `excluded_by_caller`. Every
  other part of its record is what it would have been as a feature (`kind`,
  `dtype`, `n_missing`, `n_coerced`, `n_infinite`; `n_imputed` is 0 and
  `leak_rule` and the three keys of step 12a are null, as for any excluded
  column), and so are the step 5 warnings that name it (`values_coerced`,
  `infinite_values`). It reaches no model, the leak screen does not read
  it, it is not one of the columns the copies of step 8a and the sets of
  `duplicates="group"` are compared in, and its names are not among those
  the collision rule compares: in each of those it is an excluded column
  like any other.
- The rules exclude the column anyway: its record is unchanged, with the
  tool's own reason, and so are its warnings. A date column the caller also
  excludes is still `datetime` and is still named by
  `date_column_undeclared`.

**`"feature"`.** Three rules of step 5 are not asked for that column: 2a
(dates written as whole numbers), 6a (text, distinct values more than 95% of
the usable rows) and 8b (the whole-number identifier). The first of the
other rules that applies decides, in the same order.

- The outcome is `feature`: the column is a feature, of the kind the rule
  gives. A column of dates written `YYYYMMDD` as numbers is numeric by rule
  3 and 8c; as eight-digit text it is numeric with coercion by rule 5 and
  8c. A whole-number identifier is numeric by rule 8c.
- When rule 2a, 6a or 8b would have decided had it been asked (so the
  override changed the outcome), exactly one warning is raised: code
  `role_overridden`, `column` the column, the message holding the reason
  the rule would have given, `datetime` or `id_like`, and the word `roles`.
  When the rules would have made the column a feature anyway, the override
  changes nothing at this step and no warning is raised.
- The outcome is still `excluded` (rules 1, 2, 4, 4a, 6, 6b, 7, 8, 8a: all
  missing, a date type, text in a date form, numbers with separators,
  constant, free text, an unsupported type): **the run stops with
  `role_override_refused`**, class `RoleOverrideError`, exit code 3. The
  message names every such column, in file order, each as Python's `repr`
  writes a text, with its reason as `columns[].reason` spells it. Nothing
  is written. It is raised after the two statements are asked for
  (`time_order_undeclared`, `entities_undeclared`) and before
  `feature_name_collision` and every error of a later step.

**A text identifier cannot be forced in.** With rule 6a not asked, rule 6b
decides, and a column in which more than 95% of the usable rows are distinct
has more than 50% of its non-missing values distinct: it is refused with the
reason `free_text`. Phase 1 has no text features.

**What the statements' messages name: see section 11.2,** which replaces
what stood here (a column of date numbers forced in was not named by the
message of `time_order_undeclared` nor by a `date_column_undeclared`
warning; it now is, by both).

**The collision rule** compares the columns with the role `feature` after
the overrides.

## 4. Step 8: the leak screen

A column that `roles` names as `"feature"` is read by the screen exactly as
every feature is. Where rule 1 or rule 2 would exclude it, it is **not
excluded**:

- role `feature`, reason null, and `leak_rule` holds the rule that applied:
  `missing_by_class` or `predicts_target`, the first that applies, as for an
  excluded column;
- exactly one warning: code `leak_screen_overridden`, `column` the column,
  the message holding the rule's name and the word `roles`. No
  `suspected_leak` warning names it;
- none of the readings of the warning tier is asked for it (rule 3, the
  order reading, the class reading): it gets no `strong_single_column`
  warning. Those readings are for a column the screen keeps of its own
  accord;
- it reaches the models like any feature, and every later step treats it as
  one: step 8a, step 12a, the near-perfect warning;
- under `duplicates="group"`, the stop of D69 is for a column the screen
  excludes. A column kept by the override is not excluded, so it causes no
  such stop.

Where neither rule 1 nor rule 2 applies to it, the column is treated as any
feature is: `leak_rule` null, and the warning tier is asked as usual.

**Every column `roles` does not name as `"feature"` is screened as before.**
One override does not switch the screen off for another column.

## 5. Output

- `input.roles`: an object, always present. The mapping as passed, its keys
  in the order of the table's columns (file order), each value `"feature"`
  or `"excluded"`; `{}` when nothing was passed.
- `columns[].reason` gains the value `excluded_by_caller`.
- `columns[].leak_rule` is not null for a suspected leak and for a feature
  kept by the override of section 4, and null otherwise.
- Reconciliation (spec 5.3): the columns with role `excluded` and reason
  `suspected_leak` are exactly those with a `suspected_leak` warning; the
  columns with role `feature` and a `leak_rule` that is not null are exactly
  those with a `leak_screen_overridden` warning, and each is a key of
  `input.roles` with the value `"feature"`; every column with the reason
  `excluded_by_caller` is a key of `input.roles` with the value
  `"excluded"`.
- `no_features`: its message lists a caller-excluded column with the reason
  `excluded_by_caller`, like any other.
- The console summary is unchanged: the two new warning codes show in it as
  every warning code does.

## 6. The step function

`stages.column_roles(frame, target, time_col=None, group_col=None,
roles=None)` applies section 3. It raises `InputError` for an invalid
`roles`, `ColumnNotFoundError` for a key that is no column, and
`RoleOverrideError` for a refused override. It returns no warnings, as
before.

## 7. Names fixed by this pass

| Kind | Name |
|---|---|
| argument | `roles`; `--role COLUMN=ROLE` |
| role values | `feature`, `excluded` |
| reason | `excluded_by_caller` |
| error | `RoleOverrideError`, code `role_override_refused`, exit 3 |
| warnings | `role_overridden`, `leak_screen_overridden` |
| output key | `input.roles` |

## 8. Failure modes, gate checks and datasets

Four datasets, added last so that no seed of an older dataset moves. Every
run is under the fast profile with `--no-time-order --no-entities`. No check
of this pass asserts a band.

| Dataset | What it holds |
|---|---|
| `roles_signal` | 1,200 rows, regression. The target is `2 * f1` plus noise; `f2` to `f5` are noise. |
| `roles_signal_dropped` | The same table, the same rows and values, without the column `f1`. |
| `roles_leak` | 1,200 rows, regression. `f1` carries signal, `f2` and `f3` are noise; `copy_a` is `3 * target + 1` and `copy_b` is `-2 * target + 5`. |
| `roles_codes` | 1,200 rows, classification of two classes. `f1` carries signal, `f2` is noise; `batch` holds whole numbers that read as dates written `YYYYMMDD`, 400 distinct days, drawn independently of the target; `row_id` counts 1 to 1,200; `opened` is a date written as ISO 8601 text. |

| Run | Dataset | Extra arguments |
|---|---|---|
| `roles_excluded` | `roles_signal` | `--role f1=excluded` |
| `roles_dropped` | `roles_signal_dropped` | none |
| `roles_leak_kept` | `roles_leak` | `--role copy_a=feature` |
| `roles_codes_in` | `roles_codes` | `--role batch=feature --role row_id=feature` |
| `roles_refused` | `roles_codes` | `--role opened=feature` |
| `roles_unknown` | `roles_codes` | `--role f9=excluded` |

| Check | Catches | Asserts |
|---|---|---|
| `roles.excluded_reaches_no_model` | F43 | In `roles_excluded`, `f1` is `excluded`, `excluded_by_caller`; `input.roles` is `{"f1": "excluded"}`; and `predictions.csv`, `headline.score`, `headline.baseline_score` and `headline.model` are exactly those of `roles_dropped`. |
| `roles.leak_kept_and_named` | F44 | In `roles_leak_kept`, `copy_a` has role `feature`, reason null, `leak_rule` `predicts_target`; exactly one `leak_screen_overridden` warning, naming `copy_a`; no `suspected_leak` and no `strong_single_column` warning names `copy_a`. |
| `roles.screen_reads_the_others` | F45 | In `roles_leak_kept`, `copy_b` is `excluded`, `suspected_leak`, `predicts_target`, with its `suspected_leak` warning; `f1`, `f2` and `f3` are features with a null `leak_rule`. |
| `roles.codes_forced_in` | F46 | In `roles_codes_in`, `batch` and `row_id` are features of kind `numeric`; one `role_overridden` warning for each, the one for `batch` holding `datetime` and the one for `row_id` holding `id_like`; exactly one `date_column_undeclared` warning names `batch` (section 11.2); `opened` is still `excluded`, `datetime`, with its `date_column_undeclared` warning. |
| `roles.refused_stops` | F47 | `roles_refused` exits 3 with `role_override_refused`, the message naming `'opened'` and `datetime`; no `profile.json`. |
| `roles.unknown_column_stops` | F48 | `roles_unknown` exits 3 with `column_not_found`, the message naming `f9`; no `profile.json`. |

| Failure mode | The broken copy |
|---|---|
| F43 | `roles` is written to `input.roles` and to the column records, and the column a caller excluded still reaches the models. |
| F44 | A column kept by the override gets a null `leak_rule` and no warning: the screen's verdict is lost. |
| F45 | One `"feature"` override switches the leak screen off for every column. |
| F46 | A `"feature"` override is recorded and not applied at step 5: rules 2a and 8b are still asked, and the column stays excluded with no error. |
| F47 | A `"feature"` override is honoured whatever the other rules say: a date column in text becomes a categorical feature. |
| F48 | A key of `roles` that is no column is dropped in silence. |

## 9. Small faults the gate cannot see

Each has a broken copy of the reference (`BROKEN == "M.."`) and a guard test
named for it, in `tests/test_guard_roles.py` unless another file is given.

| Fault | Description |
|---|---|
| M82 | `input.roles` holds the keys in the order they were passed, not in the order of the table's columns. |
| M83 | A column the rules exclude anyway, named `"excluded"` by the caller, gets the reason `excluded_by_caller`: the tool's own reason is lost. |
| M84 | A whole-number identifier forced in gets no `role_overridden` warning. |
| M85 | For a column named `"feature"`, rule 6b is not asked either: a text identifier becomes a categorical feature, where the run must stop with `role_override_refused`. |
| M86 | `role_override_refused` is raised before the statements are asked for: with `time_col=None` the error is `role_override_refused`, not `time_order_undeclared`. |
| M87 | A key of `roles` that equals the target is dropped in silence, where it is an `InputError`. |
| M88 | The command line cuts `--role` at the first equals sign. |
| M89 | A column kept by the override also gets a `suspected_leak` warning. |
| M90 | Under `duplicates="group"`, a column kept by the override still causes the stop of D69. |
| M91 | The copies of step 8a are still compared in a column the caller excluded: rows that are copies in every feature are not counted when they differ in it. |
| M92 | A `role_overridden` warning is raised for every column named `"feature"`, whether or not the override changed its role. |
| M93 | A role is compared without regard to case: `"Feature"` is accepted. |

## 10. What stays as it is

- The rules of step 5 for a column `roles` does not name; rules 1, 2, 4, 4a,
  5, 6, 6b, 6c, 7, 8, 8a, 8c for one it does.
- The screen's cut-offs, readers and readings.
- The nine limitation sentences; `meta.schema_version`.
- `max_iter` and the neural network family (D75): the next pass.
- No override gives a column the role `target`, `time` or `group`, and none
  declares a kind (numeric as categorical, or the reverse).

## 11. Addendum after the independent review (D91)

The review of the pass as first built (verdict: fix first) found that the
override opened two ways to an inflated headline that the output did not
name. By the owner's ruling (D91) the first is now named by a warning and is
a stated limit, and the second is closed. **Where this section and sections
3, 4 or 8 disagree, this section stands.**

### 11.1 A column forced in can hide copies: the run goes ahead, and a warning says so (the owner's ruling, D91)

*This subsection was first built the other way (the copies rule left such a
column out, and the run still stopped). The owner chose this reading on
2026-12-15; what stood here is withdrawn.*

Call a feature that a `role_overridden` warning names an **overruled
column**: the caller made it a feature where rule 2a, 6a or 8b would have
excluded it. Such a column usually differs from row to row, so a row written
twice with two identifiers is, to every comparison of rows, two different
rows.

**Nothing is left out of any comparison.** The copies of step 8a, the sets
of `duplicates="group"`, the stop of D69 and rule 10 of spec 5.3 compare
every column with the role `feature`, overruled columns among them, exactly
as sections 3 and 4 have it. So a table that stops for copies can finish
once its identifier is forced in, and under `"group"` its rows can be split
one by one.

**The run says when that has happened.** Exactly one warning, code
`copies_rule_bypassed`, `column` null, is raised when all of these hold:

- there is no time column;
- at least one feature is an overruled column, and at least one feature is
  not;
- **the second count meets the rule of step 8a:** counted over the holdout
  rows and the training rows of the run as it was split, a holdout row has
  a copy when a training row equals it in the target and in every feature
  that is not an overruled column; and those holdout rows number more than
  1% of the holdout rows and at least 10;
- the count of step 8a itself, over every feature, does not meet that rule.

The message holds the second count as a whole number in digits, the name of
every overruled column, each as Python's `repr` writes a text, in file
order, and the word `duplicates`. It is raised under every value of
`duplicates`: under `"error"` the run would otherwise have stopped, under
`"keep"` it would have carried `holdout_copies_kept`, under `"group"` the
rows that agree would have been kept together. It changes nothing else: no
number, no row, no stop.

It is not raised when no feature is an overruled column, when every feature
is one (there is nothing else to compare), under a time column, or when the
count of step 8a meets the rule itself (then the stop or
`holdout_copies_kept` already says it).

`validation.n_holdout_copies`, its share, `n_rows_same_features` and every
other key are what sections 3 and 4 make them: no key is added for the
second count.

**A stated limit:** the headline of a run that carries
`copies_rule_bypassed` is, in part or in whole, the model's recall of rows
it has seen. The tool says so and goes ahead, because the caller overruled
the tool's reading of the column.

### 11.2 A date column forced in is still named as a date

Section 3's paragraph "What the statements' messages name follows the roles
as overridden" is withdrawn. **The tool's doubt about the caller's statement
follows the tool's own reading:**

- under `time_col=False`, a column forced in against rule 2a gets its
  `date_column_undeclared` warning, exactly one, beside its
  `role_overridden` warning. Its message holds what 5.4 pins (the column's
  name, `time_col=False`, the caveat of the scheme the run used) and does
  not hold the word `excluded`, since the column is a feature;
- the message of `time_order_undeclared` names such a column among the
  date columns, in file order with the others.

Under a declared time column no `date_column_undeclared` warning is raised
for any column, as before. An override never silences what the tool says
about the caller's own statement, in either direction.

### 11.3 `input.roles` holds plain text

Each key and each value of `input.roles`, in the result object as in the
file, is of the exact type `str`, whatever subclass of `str` the caller
passed (an `Enum` that is also a `str`, a numpy string).

### 11.4 The command line and a name that starts with a dash

`--role -x=excluded` is read by the command line as two options and exits 2.
A column whose name starts with a dash is written `--role=-x=excluded`.
Nothing is built for it; the spec and the README say so.

### 11.5 The judge, for this section

| Dataset | What it holds |
|---|---|
| `roles_dup_noise` | 600 rows of noise (three numeric features, `n1`, `n2` and `n3`, drawn N(0, 1), a yes or no target drawn apart from them), each written twice, 1,200 rows in shuffled order, and `row_id`, which counts 1 to 1,200 in file order. Added last. |

| Run | Dataset | Arguments |
|---|---|---|
| `roles_dup_forced` | `roles_dup_noise` | fast profile, `--no-time-order --no-entities --role row_id=feature` |

| Check | Catches | Asserts |
|---|---|---|
| `roles.copies_bypass_named` | F49 | `roles_dup_forced` finishes (exit 0). `row_id` is a numeric feature with its `role_overridden` warning; `validation.n_holdout_copies` is 0; exactly one `copies_rule_bypassed` warning, its message holding `'row_id'` and the gate's own second count, made from `predictions.csv` and the source over `n1`, `n2`, `n3` and the target. No band is asserted. |

In `roles.codes_forced_in` (section 8) the assertion about `batch` and
`date_column_undeclared` is reversed: exactly one `date_column_undeclared`
warning names `batch`. That run carries no `copies_rule_bypassed` warning.

| Failure mode | The broken copy |
|---|---|
| F49 | A forced-in identifier hides the copies and nothing says so: no `copies_rule_bypassed` warning is ever raised. A table with every row written twice finishes with recall reported as skill, in silence. |

| Fault | Description |
|---|---|
| M94 | Under `duplicates="group"` the sets are still formed with a column the caller excluded: rows that agree in every feature and differ in it are kept apart. |
| M95 | `copies_rule_bypassed` is raised whenever a feature is an overruled column, whether or not the second count meets the rule: a table with no repeated rows carries it. |
| M96 | A column of date numbers forced in gets no `date_column_undeclared` warning under `time_col=False`. |
| M97 | `input.roles` of the result object holds the caller's own objects: a value that is a `str` subclass stays one. |
| M98 | The second count is made without the target: holdout rows that agree with a training row in the features and differ in the target are counted as copies. |

Guards: `tests/test_guard_roles.py::test_m94_...` to `::test_m98_...`, two
routes each where a second exists; F49 is named by a test of
`tests/test_roles_screen.py` or a new `tests/test_roles_copies.py`.
Totals after this section: 74 checks, 58 failure modes, 74 pairs; 98 small
faults; 156 variants.

## 12. How the pass was run, and what was proven

**Session:** one cloud session on 2026-12-15, on a two-core Linux machine
with the pinned libraries (Python 3.12). A lead (Fable) wrote the contract
above and the rulings of D90 and D91; agents (Opus) built each part from it.
Like the tenth pass, it was **not** built through `loop/run_loop.py`. The
tasks T85 to T89 in `plan/tasks.json` record how the loop would build it, so
that the loop's ratchet holds the new gate checks and tests from now on.

1. The owner ruled on the five points of D90 (2026-12-15). The lead wrote
   sections 1 to 10 and fixed every name in advance.
2. **Three parties built from the contract, apart from one another:** the
   application; the reference with its broken copies and the gate; the
   tests. None read another's files. The tests were finished after the
   application was, so no guard was seen red for want of the behaviour: each
   was instead seen to fail on the broken copy of its fault (below).
3. The battery, the generated tables, `spec.md`, `CLAUDE.md`, the README,
   `PYPI.md`, the test plan and the tasks were brought into line.
4. **An independent review** of all of it, read-only, returned **fix first**
   (`docs/reviews/pass11-independent-review.md`): the override let a forced-in
   identifier switch off the copies rule, and let a forced-in date silence
   the date warning. Both implementations had conformed to the contract; the
   contract was wrong. The lead wrote section 11 and built it, by the same
   three parties in the same way, with the stricter reading of 11.1: the
   copies rule left a forced-in column out, and the run still stopped.
5. **The owner ruled on 11.1 (2026-12-15) and chose the other reading:** the
   run goes ahead, and a warning says so. Section 11.1 was rewritten and
   built again by the same three parties; the stricter reading is withdrawn
   everywhere (D91).
6. No second review was run after section 11 was built, in either form.

**Proven on the two-core machine, on the pass as it now stands:**

- `verify/smoke_test.py --list`: 74 checks; 58 failure modes; 74 pairs of a
  check and its mode.
- The gate with `--fast` passes on the application (72 checks, the two slow
  ones left out) and on the good reference.
- **The invariant:** each of the 49 fast run folders that existed before the
  pass, compared with a copy kept from the unchanged build, on each side:
  `predictions.csv` byte for byte and `profile.json` but for `meta.timing`
  and `input.roles`, which is `{}`. No difference. The reviewer found the
  same on nine tables of its own, the full profile among them, on the pass
  as first built.
- **Each of the seven new pairs by hand:** on each broken copy F43 to F49
  the check that names it fails (the self-test cannot run on two cores).
  F49's message begins: "0 `copies_rule_bypassed` warning(s) on
  `roles_dup_noise` under `--role row_id=feature`. The gate counts 228 of
  the 300 holdout rows with a training row equal in n1, n2, n3 and the
  target".
- **The mutation check in its short form:** the good reference and the 24
  new variants against the pass's six test files, 274 tests. The good
  reference fails none; each variant fails the tests named for it
  (`docs/measurements/CP12/reports/mini_mutation_new_variants.txt`).
- **The suite on the application,** the five judge-tools files left out:
  2,652 passed.
- **The battery,** for the six roles runs with every change and for
  `identifier_forced_in` on every run: 331 tool runs on each side, of which
  329 hold and 2 are the stated limits of D91; nothing is open. `--list`:
  2,098 tool runs in all, 9 stated limits.
- **The generated tables:** 200 of the eleventh pass's series and the old
  tables 0 to 99 agree with the reference.
- **On `roles_dup_noise`, the reference:** without `--role` the run stops,
  228 of the 300 holdout rows having a copy; with `--role row_id=feature`
  it finishes with a count of 0, a skill of 0.523 and the warning, which
  holds 228 and `'row_id'`.

**Run on GitHub's runners (D89) before the change was merged, and passed in
full** (2026-12-15, run 49651175143 on the final commit; all 19 jobs; the
verdict lines are in
`docs/measurements/CP12/reports/long_proofs_github.txt`). They were run by
the workflow `Long proofs`, which a pull request that changes the workflow
starts by itself (this one does: it leaves `tests/test_judge_tools_pass11.py`
out of the suite job):

- the full gate, with its two slow checks;
- the gate's self-test (58 broken copies, 74 pairs);
- the whole mutation check, of 156 variants;
- the whole battery (2,098 tool runs);
- the whole generated-table test (1,400 tables);
- the suite.

Not run anywhere in this pass: `loop/run_loop.py doctor`, which is about the
owner's machine, and nothing on Windows.

**Small things settled by the builders,** each within the contract: `roles`
is checked after every other argument and before `out_dir`; a key that is no
column is reported after a target, time or entity column that is none; a
`numpy.str_` or a `str` Enum is accepted as a role and written as plain
text; in a DataFrame whose column names are not text, a text key never
matches and is `column_not_found`; the refusal's message and the two
warnings' messages are the application's own wording, with the words the
contract pins.

**The package version** in `pyproject.toml` is raised to 0.1.0a3. Nothing is
published by this change: a release is the owner's.
