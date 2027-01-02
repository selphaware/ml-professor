"""Shared helpers of the fifteenth pass (CP17; D108 to D112): a caller's parameters for a
family (`params`), the number of folds (`folds`), and the `lasso` and `svm` families.
Builds on `mlp_helpers` and `cp13_helpers`; holds no test.

Nothing here adds anything to a call but the two statements (`SAID`) and one core, so a
test passes `models`, `params` and `folds` itself.

`Fits` watches the scikit-learn estimators the tool builds from the outside: at each `fit`
(a network's first `partial_fit`) it keeps the estimator's own `get_params()`, the matrix
and the target it was handed. A fit on one column is the leak screen's, not a model's.
"""
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd

import cp13_helpers as m
import mlp_helpers as h

SAID = m.SAID
FAMILIES = ("linear", "lasso", "tree", "forest", "boosting", "svm", "network")
CLF, REG = "classification", "regression"
THIRD = 1 / 3
# The signature of the pass, in order, with its defaults.
SIGNATURE = list(m.SIGNATURE) + [("folds", 5), ("params", None)]
# The usual settings of the two families of the pass (spec 4.1).
LASSO_C = [1.0, 0.01, 0.03, 0.1, 0.3, 10.0]
LASSO_ALPHA = [0.01, 0.0001, 0.001, 0.003, 0.03, 0.1]
SVM_GRID = [(1.0, "scale"), (10.0, "scale"), (10.0, 0.1), (10.0, 0.01), (100.0, 0.01),
            (100.0, 0.001)]
DRAWN = "svm_rows_drawn"

# Values a caller may hand over for a parameter by mistake: each is refused by name, or taken.
HUGE = 10 ** 400            # beyond the reach of a 64-bit float
ODD = {
    "a whole number beyond a float": HUGE, "one below every float": -HUGE,
    "one too long to be written out": 10 ** 5000, "one beyond 64 bits": 2 ** 64,
    "a fraction": Fraction(1, 3), "a fraction beyond a float": Fraction(HUGE),
    "a decimal": Decimal("0.1"), "a complex number": 1 + 0j,
    "a long double": np.longdouble("0.5"), "digits without end": "9" * 5000,
    "bytes": b"1", "a missing value": pd.NA, "no time": pd.NaT, "an object": object(),
    "a set": {1, 2}, "an iterator": iter([1, 2]), "a column": pd.Series([1, 2]),
    "an array of one number": np.array(5), "such an array in a list": [np.array(5)],
    "a table of numbers": np.array([[1, 2], [3, 4]]), "an empty array": np.array([]),
    "a tuple in a tuple": (1, (2, 3)), "a list in a list": [1, [2, 3]],
    "a tuple of one beyond a float": (HUGE,), "a list with one beyond a float": [1, HUGE],
    "a billion numbers": range(10 ** 9), "more than can be counted": range(10 ** 30),
    "a range to beyond a float": {"min": 1, "max": HUGE, "step": HUGE - 1},
    "a range beyond 64 bits": {"min": 1, "max": 10 ** 30, "step": 10 ** 29},
    "a range of fractions": {"min": Fraction(1, 3), "max": 1, "step": Fraction(1, 3)},
    "a range by one too long to be written out": {"min": 1, "max": 3, "times": 10 ** 5000},
    "a range of arrays": {"min": np.array([1, 2]), "max": 3, "step": 1},
}


def run(frame, target="y", **options):
    """`profile()` under the fast profile on one core, both statements said."""
    return m.run(frame, target, **{**SAID, **options})


def full(frame, target="y", **options):
    return run(frame, target, profile="full", **options)


def refused(frame, target="y", **options):
    """The message of the `InputError` the call ends in."""
    err = m.raised(frame, target, **{**SAID, **options})
    m.assert_input_error(err)
    return str(err)


def table(task=CLF, n=140, seed=0, classes=2):
    """`x1`, `x2` carry the target `y`, `z1` and `z2` do not."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    signal = 1.5 * x[:, 0] - x[:, 1] + 0.7 * rng.normal(size=n)
    frame = pd.DataFrame(x, columns=["x1", "x2", "z1", "z2"])
    if task == REG:
        frame["y"] = 40 + 6 * signal
    elif classes == 2:
        frame["y"] = np.where(signal > 0, "yes", "no")
    else:
        cuts = np.quantile(signal, np.arange(1, classes) / classes)
        frame["y"] = [f"c{k}" for k in np.digitize(signal, cuts)]
    return frame


def curved(n=240, seed=0):
    """A target a straight line cannot follow, far from zero."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return pd.DataFrame(x, columns=["a", "b", "c"]).assign(
        y=5000 + 300 * (np.cos(2 * x[:, 0]) + np.abs(x[:, 1])) + 60 * rng.normal(size=n))


def twice_unreadable():
    """A table that would itself stop the run once it is loaded: two columns of one name."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(size=(150, 3)), columns=["x1", "x1", "y"])


# ------------------------------------------------------------------ readers

def settings(result, family=None):
    """`models[].params`, of one family or of all."""
    return [r["params"] for r in m.models(result) if family in (None, r["family"])]


def input_of(result, key):
    return h.plain(result.to_dict()["input"][key])


def predicted(result):
    return result.predictions.sort_values("row").drop(columns=["row", "y_true"]).to_numpy(float)


def told(result, code):
    return [w["message"] for w in m.of_code(result, code)]


def rows_of(frame, result):
    """(training rows, holdout rows) as positions, both in file order: random scheme, no cap,
    every row usable."""
    held = np.sort(np.asarray(h.holdout_rows(result)))
    return np.setdiff1d(np.arange(len(frame)), held), held


def matrices(frame, fit_rows, rows, target="y"):
    """The matrix a fit on `fit_rows` is handed for each of the two row sets, by the build's
    own preprocessing (`stages.Preprocessor`); every column numeric."""
    from predictable_professor import stages

    names = [c for c in frame.columns if c != target]
    prep = stages.Preprocessor({name: "numeric" for name in names}).fit(frame.iloc[fit_rows][names])
    return [prep.transform(frame.iloc[part][names]).to_numpy(float) for part in (fit_rows, rows)]


def codes_of(frame, target="y"):
    values = frame[target].astype(str)
    return pd.Categorical(values, categories=sorted(set(values))).codes.astype(int)


# ------------------------------------------------------------------ recording

def _estimators():
    from sklearn import ensemble, linear_model, neural_network, svm, tree

    return {"linear": {CLF: linear_model.LogisticRegression, REG: linear_model.Ridge},
            "lasso": {CLF: linear_model.LogisticRegression, REG: linear_model.Lasso},
            "tree": {CLF: tree.DecisionTreeClassifier, REG: tree.DecisionTreeRegressor},
            "forest": {CLF: ensemble.RandomForestClassifier, REG: ensemble.RandomForestRegressor},
            "boosting": {CLF: ensemble.HistGradientBoostingClassifier,
                         REG: ensemble.HistGradientBoostingRegressor},
            "svm": {CLF: svm.SVC, REG: svm.SVR},
            "network": {CLF: neural_network.MLPClassifier, REG: neural_network.MLPRegressor}}


class Fits:
    """Every fit of a model of `family` during a run: `with fits.watched():`, then `fits.seen`,
    each a dict of `params`, `X`, `y` and `passes` (a network's)."""

    def __init__(self, family, task):
        self.cls, self.seen = _estimators()[family][task], []
        self.method = "partial_fit" if family == "network" else "fit"
        self._known = {}

    @contextmanager
    def watched(self):
        original, had = getattr(self.cls, self.method), self.method in vars(self.cls)
        before = vars(self.cls).get(self.method)
        record = self

        def watching(estimator, X, y, *args, **kwargs):
            matrix = np.asarray(X, dtype=float)
            if matrix.ndim == 2 and matrix.shape[1] > 1:
                seen = record._known.get(id(estimator))
                if seen is None or record.method == "fit":
                    seen = {"params": estimator.get_params(deep=False), "X": matrix.copy(),
                            "y": np.ravel(np.asarray(y)).copy(), "passes": 0,
                            "estimator": estimator}         # kept, so its id is not used again
                    record._known[id(estimator)] = seen
                    record.seen.append(seen)
                seen["passes"] += 1
            return original(estimator, X, y, *args, **kwargs)

        setattr(self.cls, self.method, watching)
        try:
            yield self
        finally:
            if had:
                setattr(self.cls, self.method, before)
            else:
                delattr(self.cls, self.method)


def watched(family, task, frame, **options):
    """`(result, the fits of the family's models)` of one full-profile run of it alone."""
    fits = Fits(family, task)
    with fits.watched():
        result = full(frame, models=[family], **options)
    return result, fits.seen


def signs_of(X, y, rows=12):
    """What tells one fit's rows from another's: the first rows of its matrix and target."""
    return tuple(np.round(X[:rows].ravel(), 9)), tuple(np.round(np.asarray(y[:rows], float), 9))
