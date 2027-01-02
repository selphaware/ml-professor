"""CP17: what a caller asks of the model families, read by the reference.

`params` maps a family to its parameters, and each parameter to one value, a list or a
range; every combination is a setting that runs. Whether a value is one the parameter takes
is asked of scikit-learn's own list of constraints for the estimator, and of `STRICTER`
where the contract takes less than scikit-learn does. The application holds bounds of its
own, so the two are compared wherever the judge hands both a value.
"""
from __future__ import annotations

import collections.abc
import fractions
import itertools
import math
import numbers

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils._param_validation import (InvalidParameterError,
                                             validate_parameter_constraints)

from . import errors as E
from ._variant import BROKEN

THIRD = 1.0 / 3.0
MOST_VALUES, MOST_SETTINGS = 200, 1000
FEWEST_FOLDS, MOST_FOLDS = 2, 20
TASKS = ("classification", "regression")

# The estimator behind each family, for a classification and for a regression.
BEHIND = {
    "linear": (LogisticRegression, Ridge), "lasso": (LogisticRegression, Lasso),
    "tree": (DecisionTreeClassifier, DecisionTreeRegressor),
    "forest": (RandomForestClassifier, RandomForestRegressor),
    "boosting": (HistGradientBoostingClassifier, HistGradientBoostingRegressor),
    "svm": (SVC, SVR), "network": (MLPClassifier, MLPRegressor),
}
_WEIGHT = {"class_weight": None}
_GROWN = {"min_samples_split": 2, "max_leaf_nodes": None}
_PRUNED = {"min_weight_fraction_leaf": 0.0, "min_impurity_decrease": 0.0, "ccp_alpha": 0.0}
_BOOST = {"l2_regularization": 0.0, "max_features": 1.0, "max_bins": 255}
_STOPS = {"interaction_cst": None, "early_stopping": False, "validation_fraction": 0.1,
          "n_iter_no_change": 10, "tol": 1e-7}
_SVM_REST = {"max_rows": 5000, "max_iter": 10**7, "tol": 0.001, "shrinking": True}
_NET = {"hidden_layer_sizes": (100,), "alpha": 0.0001, "learning_rate_init": 0.01,
        "activation": "relu", "solver": "adam", "batch_size": "auto", "n_iter_no_change": 30,
        "tol": 0.0001, "validation_fraction": 0.1, "shuffle": True, "beta_1": 0.9,
        "beta_2": 0.999, "epsilon": 1e-8, "learning_rate": "constant", "power_t": 0.5,
        "momentum": 0.9, "nesterovs_momentum": True}
# Every parameter a caller may set, in the fixed order, each with the tool's default.
KNOBS = {
    "linear": (
        {"C": 1.0, "l1_ratio": 0.0, "solver": "lbfgs", **_WEIGHT, "fit_intercept": True,
         "tol": 0.0001, "intercept_scaling": 1.0, "dual": False},
        {"alpha": 1.0, "solver": "auto", "fit_intercept": True, "positive": False,
         "tol": 0.0001}),
    "lasso": (
        {"C": 1.0, **_WEIGHT, "solver": "saga", "fit_intercept": True, "tol": 0.001,
         "intercept_scaling": 1.0},
        {"alpha": 0.01, "positive": False, "fit_intercept": True, "selection": "cyclic",
         "tol": 0.0001}),
    "tree": tuple(
        {"max_depth": None, "min_samples_leaf": 1, "max_features": None, **_GROWN,
         "criterion": criterion, "splitter": "best", **_PRUNED, **weight}
        for criterion, weight in (("gini", _WEIGHT), ("squared_error", {}))),
    "forest": tuple(
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": first,
         **_GROWN, "bootstrap": True, "max_samples": None, "criterion": criterion, **_PRUNED,
         **weight}
        for first, criterion, weight in (("sqrt", "gini", _WEIGHT),
                                         (THIRD, "squared_error", {}))),
    "boosting": tuple(
        {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "max_depth": None,
         "min_samples_leaf": 20, **_BOOST, **own, **_STOPS}
        for own in (_WEIGHT, {"loss": "squared_error", "quantile": None})),
    "svm": (
        {"C": 1.0, "kernel": "rbf", "gamma": "scale", "degree": 3, "coef0": 0.0, **_WEIGHT,
         **_SVM_REST},
        {"C": 1.0, "kernel": "rbf", "gamma": "scale", "epsilon": 0.1, "degree": 3,
         "coef0": 0.0, **_SVM_REST}),
    "network": (dict(_NET), dict(_NET)),
}


def _open_unit(v):
    return isinstance(v, int) or 0 < v < 1


# Where the contract takes less than scikit-learn: (family, name) -> what else must hold.
STRICTER = {
    ("linear", "l1_ratio"): lambda v: v is not None,
    ("lasso", "solver"): lambda v: v in ("saga", "liblinear"),
    ("svm", "kernel"): lambda v: v in ("rbf", "linear", "poly", "sigmoid"),
    ("svm", "gamma"): lambda v: isinstance(v, str) or v > 0,
    ("svm", "degree"): lambda v: v >= 1,
    ("forest", "max_samples"): lambda v: v is None or isinstance(v, int) or v <= 1,
    ("boosting", "early_stopping"): lambda v: isinstance(v, bool),
    ("boosting", "validation_fraction"): lambda v: v is not None and _open_unit(v),
    ("boosting", "quantile"): lambda v: v is None or 0 < v < 1,
    ("network", "solver"): lambda v: v in ("adam", "sgd"),
    ("network", "validation_fraction"): lambda v: 0 < v < 1,
}
# Whole numbers alone: a float that is whole is read as one (100.0 is 100).
WHOLE = {("tree", "max_depth"), ("tree", "max_leaf_nodes"), ("forest", "n_estimators"),
         ("forest", "max_depth"), ("forest", "max_leaf_nodes"), ("boosting", "max_iter"),
         ("boosting", "max_leaf_nodes"), ("boosting", "max_depth"),
         ("boosting", "min_samples_leaf"), ("boosting", "max_bins"),
         ("boosting", "n_iter_no_change"), ("svm", "degree"), ("svm", "max_rows"),
         ("svm", "max_iter"), ("network", "batch_size"), ("network", "n_iter_no_change")}
# A count when whole, a share when not: a whole number stays an int.
COUNT_OR_SHARE = {("tree", "min_samples_leaf"), ("tree", "min_samples_split"),
                  ("tree", "max_features"), ("forest", "min_samples_leaf"),
                  ("forest", "min_samples_split"), ("forest", "max_features"),
                  ("forest", "max_samples"), ("boosting", "validation_fraction")}


class NotTaken(ValueError):
    """The parameter does not take the value."""


def _number(v):
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _finite(v):
    """A number a 64-bit float can hold; 10 ** 400 is none."""
    try:
        return _number(v) and math.isfinite(float(v))
    except OverflowError:
        return False


def _told(v):
    """`v` in a message, cut short; Python itself refuses to write out 10 ** 5000."""
    try:
        return repr(v)[:300]
    except ValueError:
        return "a number too long to be written out"


def _layers(v):
    if isinstance(v, str):
        try:
            v = [float(part) for part in v.lower().split("x")]
        except ValueError:
            raise NotTaken from None
    elif _number(v):
        v = [v]
    elif not isinstance(v, (tuple, list, np.ndarray)) \
            or isinstance(v, np.ndarray) and v.ndim != 1:
        raise NotTaken
    if not 1 <= len(v) <= 10 or not all(_finite(n) and float(n).is_integer() and n >= 1
                                        for n in v):
        raise NotTaken
    return tuple(int(n) for n in v)


def one_value(family, task, name, v):
    """`v` as the estimator is handed it, or NotTaken. M116: anything at all is taken."""
    if (family, name) == ("network", "hidden_layer_sizes"):
        return _layers(v)
    if BROKEN == "M116":
        return v
    if v is not None and not isinstance(v, (bool, np.bool_, str)) and not _number(v):
        raise NotTaken
    if isinstance(v, np.bool_):
        v = bool(v)
    if isinstance(v, str):
        v = v[:]                            # plain text, of whatever kind of text it was
    if _number(v):
        if not _finite(v):
            raise NotTaken
        whole = isinstance(v, numbers.Integral)
        if (family, name) in WHOLE:
            if not float(v).is_integer():
                raise NotTaken
            v = int(v)
        elif (family, name) in COUNT_OR_SHARE and whole:
            v = int(v)
        else:
            v = float(v)
    if (family, name) == ("svm", "max_rows"):
        if not _number(v) or v < 100:
            raise NotTaken
        return v
    if (family, name) == ("svm", "max_iter"):
        if v is not None and (not _number(v) or v < 1):
            raise NotTaken
        return v
    known = BEHIND[family][TASKS.index(task)]._parameter_constraints[name]
    if isinstance(v, bool) and "boolean" not in known:
        raise NotTaken                      # scikit-learn takes True as the whole number 1
    try:
        validate_parameter_constraints({name: known}, {name: v}, caller_name=family)
    except InvalidParameterError:
        raise NotTaken from None
    if not STRICTER.get((family, name), lambda _: True)(v):
        raise NotTaken
    return v


def _exactly(v):
    return fractions.Fraction(int(v)) if isinstance(v, numbers.Integral) \
        else fractions.Fraction(repr(float(v)))


def _twelve_digits(product):
    """A product, exact, to twelve significant digits; a half goes to the even digit."""
    return float(round(product, 11 - math.floor(math.log10(product))))


def spread(said, where):
    """The values of a range: min, then up by `step` or times `times`, as long as they are
    not above max. F60: max itself is left out."""
    if set(said) not in ({"min", "max", "step"}, {"min", "max", "times"}) \
            or not all(_finite(v) for v in said.values()):
        raise E.InputError(f"{where}: a range is min, max and step, or min, max and times, each "
                           f"a number; not {_told(dict(said))}")
    low, high = _exactly(said["min"]), _exactly(said["max"])
    if low > high:
        raise E.InputError(f"{where}: min is above max in {_told(dict(said))}")
    by = _exactly(said.get("step", said.get("times")))
    if ("step" in said and by <= 0) or ("times" in said and (by <= 1 or low <= 0)):
        raise E.InputError(f"{where}: step must be above 0, and times above 1 with a min above "
                           f"0; not {_told(dict(said))}")
    whole = all(isinstance(v, numbers.Integral) for v in said.values())
    found, i = [], 0
    while len(found) <= MOST_VALUES:
        now = low + i * by if "step" in said else low * by ** i
        # a product is held to a billionth, for a min or a times that is no exact decimal
        above = now > high if whole or "step" in said \
            else now > high * (1 + fractions.Fraction(1, 10**9))
        if above or (BROKEN == "F60" and now >= high):
            break
        found.append(int(now) if whole and now.denominator == 1
                     else float(now) if "step" in said else _twelve_digits(now))
        i += 1
    return found


def values_of(family, task, name, said):
    """Every value given for one parameter, each once, in the order given."""
    where = f"params[{family!r}][{name!r}]"
    layers = (family, name) == ("network", "hidden_layer_sizes")
    if isinstance(said, collections.abc.Mapping):
        default = KNOBS[family][TASKS.index(task)][name]
        takes_numbers = (family, name) in WHOLE | COUNT_OR_SHARE or name in ("gamma", "quantile") \
            or isinstance(default, float)
        if layers or not takes_numbers:
            raise E.InputError(f"{where} takes no range")
        given = spread(said, where)
    elif isinstance(said, list) or not layers and (
            isinstance(said, (tuple, range)) or isinstance(said, np.ndarray) and said.ndim == 1):
        given = [v for v, _ in zip(said, range(MOST_VALUES + 1))]
    else:
        given = [said]
    if not given or len(given) > MOST_VALUES:
        raise E.InputError(f"{where}: give from 1 to {MOST_VALUES} values, not "
                           + ("none" if not given else "more"))
    kept = []
    for v in given:
        try:
            v = one_value(family, task, name, v)
        except NotTaken:
            raise E.InputError(f"{where} does not take {_told(v)}") from None
        # M125: a value given twice runs twice
        if BROKEN == "M125" or not any(v == k and type(v) is type(k) for k in kept):
            kept.append(v)
    return kept


def _for_task(params, families, task):
    """`{family: {name: values}}` for one task, both in the fixed order; or an InputError."""
    read, total = {}, 0
    for family in families:
        knobs = KNOBS[family][TASKS.index(task)]
        said = params.get(family) or {}
        unknown = [n for n in said if not isinstance(n, str) or n not in knobs]
        if unknown and BROKEN not in ("M115", "M119"):
            raise E.InputError(f"params: {family} has no parameter {_told(unknown[0])} in a "
                               f"{task}; it has {', '.join(knobs)}")
        if unknown and BROKEN == "M119" and any(n not in KNOBS[family][0] and
                                                n not in KNOBS[family][1] for n in unknown):
            raise E.InputError(f"params: {family} has no parameter {unknown[0]!r}")
        # M114: in the order the caller's mapping has them
        order = [n for n in said if n in knobs] if BROKEN == "M114" else [n for n in knobs
                                                                          if n in said]
        if order:
            read[family] = {n: values_of(family, task, n, said[n]) for n in order}
            total += math.prod(len(v) for v in read[family].values())
    if total > MOST_SETTINGS and BROKEN != "M126":
        raise E.InputError(f"params asks for {total} settings; one run takes at most "
                           f"{MOST_SETTINGS}")
    return read


def check_params(params, families, task):
    """`{task: what was read, or the InputError it would end in}` for each task the run may
    have. Stops here for what no task can take. F67: a family that does not run is dropped
    in silence."""
    tasks = TASKS if task == "auto" else (task,)
    if params is None:
        return {t: {} for t in tasks}
    if not isinstance(params, collections.abc.Mapping):
        raise E.InputError(f"params must be None or a mapping from a family to its parameters, "
                           f"not {_told(params)}")
    for family, said in params.items():
        if not isinstance(family, str) or family not in KNOBS:
            raise E.InputError(f"params names {_told(family)}, which is no family: the families "
                               "are " + ", ".join(KNOBS))
        if not isinstance(said, collections.abc.Mapping):
            raise E.InputError(f"params[{family!r}] must be a mapping from a parameter to its "
                               f"values, not {_told(said)}")
        if family not in families and BROKEN != "F67":
            raise E.InputError(f"params sets {family}, which does not run: this run has "
                               f"{', '.join(families)}. Name it in models too")
    read, stopped = {}, {}
    for t in tasks:
        try:
            read[t] = _for_task(params, families, t)
        except E.InputError as exc:
            read[t] = stopped[t] = exc
    if len(stopped) == len(tasks):
        raise stopped[tasks[0]]
    return read


def check_folds(folds):
    """A whole number from 2 to 20. M117: a bool and 1 are taken."""
    if BROKEN == "M117" and folds in (1, True):
        return 2
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) \
            or not FEWEST_FOLDS <= folds <= MOST_FOLDS:
        raise E.InputError(f"folds must be a whole number from {FEWEST_FOLDS} to {MOST_FOLDS}, "
                           f"not {_told(folds)}")
    return int(folds)


def settings_of(values):
    """Every combination, the first parameter changing slowest. M126: the first thousand."""
    rows = [dict(zip(values, row)) for row in itertools.product(*values.values())]
    return rows[:MOST_SETTINGS] if BROKEN == "M126" else rows


def as_written(value):
    return list(value) if isinstance(value, tuple) else value
