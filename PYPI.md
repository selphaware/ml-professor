# mlprofessor

`mlprofessor` measures how predictable one target column of one table is. You
give it a table and name a target column. It holds out a quarter of the rows,
fits a few standard model families on the rest, scores the chosen one on the
held-out rows, and reports that score against a simple baseline, with an
interval, a p-value, and an account of every row and column it used or set
aside.

It is a measuring tool, not a model-building tool: it does not produce a model
you should deploy. This is an early (alpha) release. It covers one table,
supervised learning, classification (two classes or more) and regression, and
random, grouped or time-ordered validation. A text target of three or more
values is a classification; a numeric target of 3 to 20 values stops until you
declare `task="classification"` or `task="regression"`. With three or more
classes the headline is the mean of each class's ROC AUC against the rest
(`roc_auc_ovr`), and each class's own score is reported beside it.

It also **predicts a column of numbers ahead in time**, a number of steps you
choose, with SARIMA among its models, and says whether such predictions have
been any better than a simple guess.

## Install

```
pip install mlprofessor
```

Python 3.12. It depends on pandas, numpy, scikit-learn, statsmodels,
threadpoolctl and predalpha.
Nothing needs the network at run time.

## Use

```python
from mlprofessor import profile

result = profile(
    "customers.csv",      # a CSV path, or a pandas DataFrame
    "churned",            # the target column
    time_col=False,       # required: a time column's name, or False
    group_col=False,      # required: an entity column's name, or False
)

print(result.headline)     # metric, score, baseline, skill, interval, p-value
print(result.warnings)     # code, column, message
print(result.columns)      # one row per input column, with its role
```

Every call says two things, and the tool assumes neither: whether the rows are
ordered in time (`time_col`) and whether rows belong together (`group_col`). A
call that leaves either out stops with a named error.

The tool decides each column's role from its values, and you can overrule it:
`roles={"batch": "feature", "age": "excluded"}` (`--role COLUMN=ROLE` on the
command line). A column you exclude reaches no model. A column you name as a
feature is kept where the rule for dates written as whole numbers, the
whole-number identifier rule, or the leak screen would exclude it, with a warning
that says so; any other exclusion stops the run with `role_override_refused`.
Such a column usually differs from row to row, so rows written twice no longer
look like copies and the run goes ahead where it would have stopped; one
`copies_rule_bypassed` warning then says so, and the headline is in part recall of
rows the model has seen.

By default each profile fits its own model families: `linear`, `forest` and
`boosting` under `profile="full"`, `linear` and `tree` under `profile="fast"`.
`models` names the families that run instead, from `linear`, `tree`, `forest`,
`boosting` and `network` (`--models linear,network` on the command line); they
always run in that order. `network`, scikit-learn's small feed-forward network
with fixed settings and a grid of six, runs only when named and under the full
profile only. The tool trains it pass by pass in its own loop, stopping on the log
loss (or squared error) of a tenth held out inside each fit, with a patience of 30
passes, and keeps the weights of the last pass that lowered the best loss by more than
0.0001; it reads the loss, not accuracy,
because accuracy does not move with a rare class. That tenth is drawn without
regard to time order or entities. On a rare class of about 100 rows or fewer the
network alone can still report far too little skill (never too much), because its
inner tenth then holds under ten of that class's rows: name `linear` beside
`network` on such a target. Under `duplicates="group"`, on rows written twice, the
network's fits run on, often to the cap, so the run is much slower and
`not_converged` may name them, though no number is inflated. A list that leaves out a default family gets a
`default_family_left_out` warning: such a headline measures fewer kinds of model,
and a low score from it says less. `max_iter` (`--max-iter`, 1000 by default) is
the iteration cap of the logistic regression and the network; boosting's own
`max_iter`, its number of trees, is not changed. A fit that does not converge is
named by one `not_converged` warning. `input.models` and `input.max_iter` record
both. The families' settings are fixed, and the network is slower than the
others. Compare families by naming them together in one run (`--models` is
given once), where the folds choose: the best headline of several runs with
different lists has been chosen on the holdout and is not an honest measurement.

From the command line:

```
mlprofessor profile --data customers.csv --target churned --out runs/customers --no-time-order --no-entities
```

## Predict ahead

```python
from mlprofessor import forecast

result = forecast(
    "sales.csv",          # one row for each month, day, hour ...
    "sales",              # the column to predict
    "month",              # the column that orders the rows
    steps=6,              # how many rows ahead: 1 to 60
)

print(result.forecast)     # step, time, forecast, low, high, simple
print(result.headline)     # skill against the best simple guess
print(result.steps)        # skill and typical error at each step
```

```
mlprofessor forecast --data sales.csv --target sales --time-col month --steps 6 --out runs/sales
```

No one model predicts ahead best, so several are tried on your series and
chosen inside the training rows: `linear`, `forest`, `boosting` and `sarima` by
default, `tree` and `network` when named in `models`. The latest quarter of the
series is held out and predicted from every row in it. Skill is against the best
of the simple guesses (the last value, a straight line on, the average, the same
time last season, and that plus the trend): 0 is no better, 1 is perfect. Where
no model beats them the result says so; many series, prices above all, are like
that.

For prices there is one more model, `predalpha`
([PredAlpha](https://pypi.org/project/predalpha/)), which runs only when named:
`models=["linear", "predalpha"]`. Which way a price goes next can hardly be
predicted; how far it goes often can, a little. With it, each series of the result
holds `how_far`: the size expected of the next change, set against the best of five
simple guesses of size on the held-out rows, its own range for nine rows in ten and
the share of rows that range held. It needs 326 rows, is measured for the next row
only, and is early research: nothing in a result is investment advice.

The season is worked out from the dates, or given as `season`. The other columns
of the table are used as they stand on the row a forecast starts from, and one
that already holds a later value or a later change of the target is excluded and
named. Dates are read and written on the table's own clock. A table is
one series unless `group_col` names the column that tells up to five apart.

## What it measures, and what it does not

It measures how well these model families did on this table, under this
validation scheme, on rows they had not seen, against a baseline. Low skill is
not proof that the target cannot be predicted. High skill is not proof of
cause.

Identical results are promised only on the library versions the project is
tested on (pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, threadpoolctl
3.8.0, statsmodels 0.15.0, predalpha 0.3.0). Every result records the versions that produced it.

## Documentation

The full documentation, with every validation scheme, warning and stated
limit, is in the repository:
https://github.com/selphaware/ml-professor/blob/main/README.md
