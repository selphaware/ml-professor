"""The parameters of each model family, and the settings a caller asks for (spec 4.1.1).

`PROFILE` and `FORECAST` are the catalogue: for each family, and for each task it runs, every
parameter a caller may set, with its default, the values it takes and one line on what it
does. A caller's `params` maps a family to its parameters, and each parameter to one value,
a list of values, or a range. The settings that run are every combination of them.
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Context, Decimal, localcontext
from itertools import islice, product
from numbers import Integral, Real

import numpy as np

from predictable_professor import errors

CLASSIFICATION, REGRESSION = "classification", "regression"
MAX_VALUES = 200            # values of one parameter
MAX_SETTINGS = 1000         # settings of one run, over every family in `params`
SVM_STEPS = 10_000_000      # libsvm's own limit on a fit's steps, which scikit-learn takes out
RANGE_KEYS = ("min", "max", "step", "times")
DIGITS = 12                 # a multiplied range that is not whole is written to so many digits
_EXACTLY = Context(prec=1000)   # a range's own arithmetic, whatever the caller's `decimal` holds
_SHOWN = 200                # characters of a value that a message shows


@dataclass(frozen=True)
class Param:
    """One parameter: its name, its default, what it does and the values it takes.

    `whole` and `number` are (least, most) or (low, high), None for no bound; `above` and
    `below` leave the low and the high of `number` out. With both, a whole number is a
    count and any other number a share. `words` are the texts it takes, `none` what None
    means where it is allowed, and `sequence` the lengths of a value that is itself a list.
    """

    name: str
    default: object
    what: str
    whole: tuple = None
    number: tuple = None
    above: bool = False
    below: bool = False
    words: tuple = ()
    none: str = None
    yes_no: bool = False
    sequence: tuple = None
    main: bool = False
    seasonal: object = None     # the default where a series has a season

    def takes(self):
        """The values it takes, in words."""
        said = []
        if self.sequence:
            what = "whole numbers of 1 or more" if self.whole else "numbers"
            said.append(f"{what} joined by x, such as {shown(self.default)}")
        elif self.whole:
            least, most = self.whole
            said.append(f"a whole number from {least} to {most}" if most is not None
                        else f"a whole number of {least} or more")
        if self.number and not self.sequence:
            low, high = self.number
            word = "a share" if self.whole else "a number"
            if low is None and high is None:
                said.append(word)
            elif high is None:
                said.append(f"{word} above {_short(low)}" if self.above
                            else f"{word} of {_short(low)} or more")
            else:
                ends = [end for end, out in ((low, self.above), (high, self.below)) if out]
                said.append(f"{word} from {_short(low)} to {_short(high)}"
                            + (", " + " and ".join(_short(e) for e in ends) + " left out"
                               if ends else ""))
        if self.yes_no:
            said.append("true or false")
        said += list(self.words)
        if self.none:
            said.append(f"none ({self.none})")
        return ", ".join(said[:-1]) + (" or " if len(said) > 1 else "") + said[-1]


def _short(number):
    return f"{number:g}"


def shown(value):
    """A value as the command line takes it: `none`, `true`, `64x32`, `0.1`."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (tuple, list)):
        return "x".join(_short(v) for v in value)
    return value if isinstance(value, str) else repr(value)


# ---------------------------------------------------------------- the catalogue

def _tol(default, what="How small the last step must be before the fit stops."):
    return Param("tol", default, what, number=(0, None))


INTERCEPT = Param("fit_intercept", True, "Whether the model has a constant term.", yes_no=True)
POSITIVE = Param("positive", False, "Allow no weight below zero.", yes_no=True)
SCALING = Param("intercept_scaling", 1.0, "For solver liblinear alone: the size of the "
                "constant column it adds.", number=(0, None), above=True)
CLASS_WEIGHT = Param("class_weight", None, "balanced makes every class count the same, however "
                     "few rows it has.", words=("balanced",), none="every row counts the same")
_NO_LIMIT = "no limit"

_LINEAR = {
    CLASSIFICATION: (
        Param("C", 1.0, "How weak the penalty on large weights is: smaller is a stronger "
              "penalty.", number=(0, None), above=True, main=True),
        Param("l1_ratio", 0.0, "0 is the ridge penalty, 1 the lasso's, and between them a mix. "
              "Above 0 it needs solver saga.", number=(0, 1)),
        Param("solver", "lbfgs", "How the weights are found. liblinear takes two classes only.",
              words=("lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga")),
        CLASS_WEIGHT, INTERCEPT, _tol(0.0001), SCALING,
        Param("dual", False, "For solver liblinear alone: solve the problem in its other form.",
              yes_no=True),
    ),
    REGRESSION: (
        Param("alpha", 1.0, "How strong the penalty on large weights is: larger is stronger, "
              "and 0 is none.", number=(0, None), main=True),
        Param("solver", "auto", "How the weights are found. lbfgs goes with positive alone.",
              words=("auto", "cholesky", "lbfgs", "lsqr", "sag", "saga", "sparse_cg", "svd")),
        INTERCEPT, replace(POSITIVE, what="Allow no weight below zero. It needs solver auto "
                                          "or lbfgs."), _tol(0.0001),
    ),
}
_LASSO = {
    CLASSIFICATION: (
        Param("C", 1.0, "How weak the penalty is: smaller is a stronger penalty, and leaves "
              "more columns out.", number=(0, None), above=True, main=True),
        CLASS_WEIGHT,
        Param("solver", "saga", "How the weights are found. liblinear takes two classes only.",
              words=("saga", "liblinear")),
        INTERCEPT, _tol(0.001), SCALING,
    ),
    REGRESSION: (
        Param("alpha", 0.01, "How strong the penalty is, for a target put on a spread of 1: "
              "larger leaves more columns out, and at 1 none is left.", number=(0, None),
              main=True),
        POSITIVE, INTERCEPT,
        Param("selection", "cyclic", "The order in which the weights are worked out.",
              words=("cyclic", "random")), _tol(0.0001),
    ),
}
_CRITERIA = {CLASSIFICATION: ("gini", ("gini", "entropy", "log_loss")),
             REGRESSION: ("squared_error", ("squared_error", "absolute_error", "poisson"))}


def _grown(task, max_features, leaf_main=True):
    """The parameters a tree and a forest share, in the order they are shown."""
    first, words = _CRITERIA[task]
    return {p.name: p for p in (
        Param("max_depth", None, "The most questions one after another.", whole=(1, None),
              none=_NO_LIMIT, main=True),
        Param("min_samples_leaf", 1, "The fewest rows at the end of a branch: a count, or a "
              "share of the rows.", whole=(1, None), number=(0, 1), above=True, below=True,
              main=leaf_main),
        Param("max_features", max_features, "How many columns are looked at for each question: "
              "a count, a share, sqrt or log2 of them.", whole=(1, None), number=(0, 1),
              above=True, words=("sqrt", "log2"), none="all of them", main=True),
        Param("min_samples_split", 2, "The fewest rows a branch must hold to be split again: a "
              "count, or a share of the rows.", whole=(2, None), number=(0, 1), above=True),
        Param("max_leaf_nodes", None, "The most ends of branches in one tree.",
              whole=(2, None), none=_NO_LIMIT),
        Param("criterion", first, "What makes a split a good one.", words=words),
        Param("min_weight_fraction_leaf", 0.0, "The smallest share of the rows' total weight at "
              "the end of a branch.", number=(0, 0.5)),
        Param("min_impurity_decrease", 0.0, "The least a split must gain.", number=(0, None)),
        Param("ccp_alpha", 0.0, "How hard the tree is pruned once it is grown: 0 is not at all.",
              number=(0, None)),
    )}


def _tree(task):
    grown = _grown(task, None)
    order = ["max_depth", "min_samples_leaf", "max_features", "min_samples_split",
             "max_leaf_nodes", "criterion"]
    splitter = Param("splitter", "best", "random tries one split drawn at random for each "
                     "column, and best tries them all.", words=("best", "random"))
    rest = ["min_weight_fraction_leaf", "min_impurity_decrease", "ccp_alpha"]
    return (*(grown[n] for n in order), splitter, *(grown[n] for n in rest),
            *((CLASS_WEIGHT,) if task == CLASSIFICATION else ()))


def _forest(task):
    grown = _grown(task, "sqrt" if task == CLASSIFICATION else 1 / 3)
    trees = Param("n_estimators", 100, "How many trees.", whole=(1, None), main=True)
    own = (
        Param("bootstrap", True, "Whether each tree is grown on rows drawn with replacement, "
              "and not on every row.", yes_no=True),
        Param("max_samples", None, "How many rows are drawn for each tree: a count, or a share "
              "of the rows.", whole=(1, None), number=(0, 1), above=True,
              none="as many as there are"),
    )
    weight = replace(CLASS_WEIGHT, words=("balanced", "balanced_subsample"),
                     what="balanced makes every class count the same, however few rows it has; "
                          "balanced_subsample does so within the rows of each tree.")
    first = ["max_depth", "min_samples_leaf", "max_features", "min_samples_split",
             "max_leaf_nodes"]
    rest = ["criterion", "min_weight_fraction_leaf", "min_impurity_decrease", "ccp_alpha"]
    return (trees, *(grown[n] for n in first), *own, *(grown[n] for n in rest),
            *((weight,) if task == CLASSIFICATION else ()))


def _boosting(task):
    own = ((CLASS_WEIGHT,) if task == CLASSIFICATION else (
        Param("loss", "squared_error", "What the trees make small. gamma takes targets above 0, "
              "and poisson targets of 0 or more.",
              words=("squared_error", "absolute_error", "gamma", "poisson", "quantile")),
        Param("quantile", None, "For loss quantile alone, which needs it: the quantile it "
              "predicts.", number=(0, 1), above=True, below=True, none="not used"),
    ))
    return (
        Param("learning_rate", 0.1, "How much of each tree is used: smaller learns more slowly "
              "and needs more trees.", number=(0, None), above=True, main=True),
        Param("max_iter", 100, "How many trees; with three or more classes, so many for each "
              "class.", whole=(1, None), main=True),
        Param("max_leaf_nodes", 31, "The most ends of branches in one tree.", whole=(2, None),
              none=_NO_LIMIT, main=True),
        Param("max_depth", None, "The most questions one after another.", whole=(1, None),
              none=_NO_LIMIT, main=True),
        Param("min_samples_leaf", 20, "The fewest rows at the end of a branch.",
              whole=(1, None), main=True),
        Param("l2_regularization", 0.0, "How strong the penalty on large steps is: 0 is none.",
              number=(0, None)),
        Param("max_features", 1.0, "The share of the columns looked at for each split.",
              number=(0, 1), above=True),
        Param("max_bins", 255, "How many steps a column's values are sorted into.",
              whole=(2, 255)),
        *own,
        Param("interaction_cst", None, "Which columns may be used together in one tree: "
              "pairwise, or no_interactions.", words=("pairwise", "no_interactions"),
              none="any of them"),
        Param("early_stopping", False, "Hold back some of the fit's rows, and stop adding trees "
              "when they are predicted no better.", yes_no=True),
        Param("validation_fraction", 0.1, "With early_stopping: the rows held back, a count or a "
              "share.", whole=(1, None), number=(0, 1), above=True, below=True),
        Param("n_iter_no_change", 10, "With early_stopping: how many trees may bring nothing "
              "before it stops.", whole=(1, None)),
        _tol(0.0000001, "With early_stopping: the least a tree must gain to count."),
    )


def _svm(task):
    own = ((CLASS_WEIGHT,) if task == CLASSIFICATION else (
        Param("epsilon", 0.1, "Errors smaller than this count as none, for a target put on a "
              "spread of 1.", number=(0, None), main=True),))
    main = own if task == REGRESSION else ()
    rest = own if task == CLASSIFICATION else ()
    return (
        Param("C", 1.0, "What a row on the wrong side costs: larger follows the training rows "
              "more closely, and takes longer.", number=(0, None), above=True, main=True),
        Param("kernel", "rbf", "The shape it can draw: rbf is curved, linear is straight.",
              words=("rbf", "linear", "poly", "sigmoid"), main=True),
        Param("gamma", "scale", "How near a row must be to matter: larger looks only at the "
              "nearest. scale is 1 / (columns x their variance), auto is 1 / columns. The "
              "linear kernel does not use it.", number=(0, None), above=True,
              words=("scale", "auto"), main=True),
        *main,
        Param("degree", 3, "For kernel poly alone: its degree.", whole=(1, None)),
        Param("coef0", 0.0, "For kernels poly and sigmoid alone: their constant.",
              number=(None, None)),
        *rest,
        Param("max_rows", 5000, "The most rows one fit uses. A fit handed more draws so many at "
              "random: its time grows with the square of the rows, or faster.",
              whole=(100, None), main=True),
        Param("max_iter", SVM_STEPS, "The most steps of one fit: most need thousands, and a "
              "large C with the linear kernel millions. A fit that reaches it is used as it "
              "is, and named.", whole=(1, None), none=_NO_LIMIT),
        replace(_tol(0.001), above=True),
        Param("shrinking", True, "A short cut in the search: it changes the time, and hardly "
              "the result.", yes_no=True),
    )


_NETWORK = (
    Param("hidden_layer_sizes", (100,), "The cells of each hidden layer: 100 is one layer, "
          "64x32 is two.", whole=(1, None), sequence=(1, 10), main=True),
    Param("alpha", 0.0001, "How strong the penalty on large weights is.", number=(0, None),
          main=True),
    Param("learning_rate_init", 0.01, "How large each step is.", number=(0, None), above=True,
          main=True),
    Param("activation", "relu", "What each cell does with what it is given.",
          words=("relu", "tanh", "logistic", "identity"), main=True),
    Param("solver", "adam", "How the weights are moved.", words=("adam", "sgd")),
    Param("batch_size", "auto", "How many rows each step reads. auto is 200, or every row "
          "where there are fewer.", whole=(1, None), words=("auto",)),
    Param("n_iter_no_change", 30, "How many passes may bring nothing before the fit stops.",
          whole=(1, None)),
    _tol(0.0001, "The least a pass must gain to count."),
    Param("validation_fraction", 0.1, "The share of the fit's rows held back to tell when to "
          "stop.", number=(0, 1), above=True, below=True),
    Param("shuffle", True, "Whether the rows are shuffled before each pass.", yes_no=True),
    Param("beta_1", 0.9, "For solver adam alone: how long it remembers the direction.",
          number=(0, 1), below=True),
    Param("beta_2", 0.999, "For solver adam alone: how long it remembers the size.",
          number=(0, 1), below=True),
    Param("epsilon", 1e-08, "For solver adam alone: keeps its steps finite.", number=(0, None),
          above=True),
    Param("learning_rate", "constant", "For solver sgd alone: how the steps shrink as it goes.",
          words=("constant", "invscaling", "adaptive")),
    Param("power_t", 0.5, "For solver sgd with invscaling alone: how fast the steps shrink.",
          number=(0, None)),
    Param("momentum", 0.9, "For solver sgd alone: how much of the last step is carried on.",
          number=(0, 1)),
    Param("nesterovs_momentum", True, "For solver sgd alone: look ahead along the last step.",
          yes_no=True),
)
_SARIMA = (
    Param("p", 2, "How many past values it reads.", whole=(0, 12), main=True, seasonal=0),
    Param("d", 0, "How many times the series is differenced.", whole=(0, 2), main=True,
          seasonal=1),
    Param("q", 1, "How many past errors it reads.", whole=(0, 12), main=True, seasonal=1),
    Param("P", 0, "The same as p, a season apart.", whole=(0, 2), main=True, seasonal=0),
    Param("D", 0, "The same as d, a season apart.", whole=(0, 2), main=True, seasonal=1),
    Param("Q", 0, "The same as q, a season apart.", whole=(0, 2), main=True, seasonal=1),
    Param("trend", "auto", "c is a constant, which is a steady drift where d is 1, and n is "
          "none. auto is c where nothing is differenced and n elsewhere.",
          words=("auto", "n", "c")),
    Param("enforce_stationarity", True, "Keep the past values' part from growing without end.",
          yes_no=True),
    Param("enforce_invertibility", True, "Keep the past errors' part from growing without end.",
          yes_no=True),
)


def _life(name, default, what, **more):
    return Param(name, default, what, number=(0, None), above=True, **more)


_PREDALPHA = (
    _life("shrinkage", 400.0, "How firmly each small regression on direction is held to zero.",
          main=True),
    _life("size_shrinkage", 100.0, "The same for the regressions on size.", main=True),
    _life("memory_half_lives", (60, 250, 1000), "How many rows back each regression half "
          "forgets.", sequence=(1, 10), main=True),
    _life("vol_half_lives", (10, 60), "How many rows back its two readings of the usual move "
          "half forget.", sequence=(2, 2), main=True),
    _life("extra_shrinkages", (1600, 6400), "The more cautious regressions beside them.",
          sequence=(1, 10)),
    Param("lasso_penalties", (1, 2, 4, 8), "The lassos beside them: a signal weaker than this "
          "many units of noise is left out.", number=(0, None), sequence=(1, 10)),
    _life("drift_half_life", 1000.0, "How many rows back the steady drift half forgets."),
    _life("long_half_life", 1000.0, "How many rows back the usual size half forgets."),
    _life("slow_half_life", 250.0, "How many rows back its slow averages half forget."),
    _life("move_cap", 3.0, "A move beyond this many usual moves counts as this many."),
    Param("forecast_cap", 0.25, "The largest bet on one row. move_cap x forecast_cap must stay "
          "below 1.", number=(0, 1), above=True, below=True),
    _life("published_cap", 1.0, "The largest forecast, no smaller than forecast_cap."),
    Param("house_share", 0.5, "The share of the pot that expects no change.", number=(0, 1),
          above=True, below=True),
    Param("tax", 1 / 5000, "What each stake gives back to the others on each row.",
          number=(0, 1), below=True),
    Param("date_cap", 0.75, "The most one row can add to or take from a stake.", number=(0, 1),
          above=True, below=True),
    _life("range_step", 0.02, "How fast its range is corrected."),
)

FAMILIES = ("linear", "lasso", "tree", "forest", "boosting", "svm", "network")
PROFILE = {
    "linear": _LINEAR, "lasso": _LASSO,
    "tree": {task: _tree(task) for task in (CLASSIFICATION, REGRESSION)},
    "forest": {task: _forest(task) for task in (CLASSIFICATION, REGRESSION)},
    "boosting": {task: _boosting(task) for task in (CLASSIFICATION, REGRESSION)},
    "svm": {task: _svm(task) for task in (CLASSIFICATION, REGRESSION)},
    "network": {CLASSIFICATION: _NETWORK, REGRESSION: _NETWORK},
}
# `forecast()` predicts numbers alone, and its network starts smaller.
_SMALL = {"hidden_layer_sizes": (32,), "alpha": 0.01}
FORECAST = {
    **{name: {REGRESSION: PROFILE[name][REGRESSION]} for name in FAMILIES},
    "network": {REGRESSION: tuple(replace(p, default=_SMALL.get(p.name, p.default))
                                  for p in _NETWORK)},
    "sarima": {REGRESSION: _SARIMA}, "predalpha": {REGRESSION: _PREDALPHA},
}


def defaults(family, task, catalogue=None):
    """`{name: default}` of every parameter of `family` in `task`."""
    return {p.name: p.default for p in (catalogue or PROFILE)[family][task]}


# ---------------------------------------------------------------- one value

class _Refused(ValueError):
    """A value the parameter does not take; the message says what it does."""


def _is_number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def _as_float(number):
    """`number` as a float, an infinite one where it is beyond the reach of any."""
    try:
        return float(number)
    except OverflowError:
        return np.inf if number > 0 else -np.inf


def _is_finite(value):
    return _is_number(value) and bool(np.isfinite(_as_float(value)))


def _is_row(value):
    """Whether `value` is an array of one dimension."""
    return isinstance(value, np.ndarray) and value.ndim == 1


def quoted(value):
    """`value` as a message shows it."""
    try:
        text = repr(value)
    except ValueError:          # Python writes out no whole number of more than 4,300 digits
        return "a number of thousands of digits"
    return text if len(text) <= _SHOWN else text[:_SHOWN] + "..."


def _in_number(spec, value):
    low, high = spec.number
    if low is not None and (value < low or (spec.above and value == low)):
        return False
    return not (high is not None and (value > high or (spec.below and value == high)))


def _in_whole(spec, value):
    least, most = spec.whole
    return value >= least and (most is None or value <= most)


def _sequence(spec, value):
    """A value that is itself a list: a tuple, one number, or text such as 64x32."""
    if isinstance(value, str):
        try:
            value = tuple(float(part) for part in value.lower().split("x"))
        except ValueError:
            raise _Refused from None
    elif _is_number(value):
        value = (value,)
    elif not isinstance(value, (tuple, list)) and not _is_row(value):
        raise _Refused
    if not (spec.sequence[0] <= len(value) <= spec.sequence[1]) or not all(
            _is_finite(v) for v in value):
        raise _Refused
    if spec.whole:
        if not all(float(v).is_integer() and _in_whole(spec, v) for v in value):
            raise _Refused
        return tuple(int(v) for v in value)
    if not all(_in_number(spec, float(v)) for v in value):
        raise _Refused
    return tuple(float(v) for v in value)


def read_value(spec, value):
    """`value` as the model is handed it, or `_Refused`."""
    if value is None:
        if spec.none is None:
            raise _Refused
        return None
    if spec.sequence:
        return _sequence(spec, value)
    if isinstance(value, (bool, np.bool_)):
        if not spec.yes_no:
            raise _Refused
        return bool(value)
    if isinstance(value, str):
        if value not in spec.words:
            raise _Refused
        return spec.words[spec.words.index(value)]
    if not _is_finite(value):
        raise _Refused
    if spec.whole and (isinstance(value, Integral)
                       or not spec.number and float(value).is_integer()):
        if not _in_whole(spec, value):
            raise _Refused
        return int(value)
    if not spec.number or not _in_number(spec, float(value)):
        raise _Refused
    return float(value)


def _exact(value):
    """A number as the decimal it is written as, so that 0.1 + 0.2 is 0.3."""
    return Decimal(int(value)) if isinstance(value, Integral) else Decimal(repr(float(value)))


def read_range(value, where):
    """The numbers of a range: from min by step, or times a number, up to max with max in."""
    asked = quoted(dict(value))
    if any(key not in RANGE_KEYS for key in value) or "min" not in value or (
            "max" not in value) or ("step" in value) == ("times" in value):
        raise errors.InputError(
            f"{where}: a range is {{'min': a, 'max': b, 'step': s}}, or 'times' in place of "
            f"'step' to multiply; got {asked}.")
    if not all(_is_finite(v) for v in value.values()):
        raise errors.InputError(f"{where}: the parts of a range are finite numbers; got {asked}.")
    whole = all(isinstance(v, Integral) for v in value.values())
    with localcontext(_EXACTLY):
        low, high = _exact(value["min"]), _exact(value["max"])
        if low > high:
            raise errors.InputError(f"{where}: min is above max in {asked}.")
        if "step" in value:
            by = _exact(value["step"])
            if by <= 0:
                raise errors.InputError(f"{where}: step must be above 0; got {asked}.")
            count = int((high - low) / by) + 1
        else:
            by = _exact(value["times"])
            if by <= 1 or low <= 0:
                raise errors.InputError(
                    f"{where}: times must be above 1, and min above 0; got {asked}.")
            count, reach = 0, low
            most = high if whole else high * (1 + Decimal(10) ** (3 - DIGITS))
            while reach <= most and count <= MAX_VALUES:
                count, reach = count + 1, reach * by
        if count > MAX_VALUES:
            raise errors.InputError(f"{where}: the range {asked} holds more than {MAX_VALUES} "
                                    "values; take larger steps.")
        if "step" in value:
            numbers = [low + i * by for i in range(count)]
        else:
            numbers = [low * by ** i for i in range(count)]
        if whole:
            return [int(v) for v in numbers]
        if "times" in value:
            numbers = [f"{v:.{DIGITS}g}" for v in numbers]
        return [float(v) for v in numbers]


def _values(spec, value, where):
    """Every value a caller gave for one parameter, read, each once, in the order given."""
    if isinstance(value, Mapping):
        if spec.sequence or not (spec.whole or spec.number):
            raise errors.InputError(f"{where} takes {spec.takes()}, and no range.")
        given = read_range(value, where)
    elif isinstance(value, list) or not spec.sequence and (
            isinstance(value, (tuple, range)) or _is_row(value)):
        given = list(islice(value, MAX_VALUES + 1))     # no more are looked at
    else:
        given = [value]
    if not given:
        raise errors.InputError(f"{where}: the list is empty; give at least one value.")
    if len(given) > MAX_VALUES:
        raise errors.InputError(f"{where}: more than {MAX_VALUES} values; one parameter takes at "
                                f"most {MAX_VALUES}.")
    read = []
    for one in given:
        try:
            got = read_value(spec, one)
        except _Refused:
            raise errors.InputError(f"{where} takes {spec.takes()}; got {quoted(one)}.") from None
        if not any(got == seen and type(got) is type(seen) for seen in read):
            read.append(got)
    return read


# ---------------------------------------------------------------- the argument

def _names(specs):
    return ", ".join(p.name for p in specs)


def _of(task):
    return f"a {task}"


def _read_family(family, asked, tasks, catalogue):
    """One family's parameters for the task(s) the run may have: `{task: {name: values} or
    the InputError that task would end in}`. A name or a value no task takes stops at once."""
    known = {task: {p.name: p for p in catalogue[family][task]} for task in tasks}
    read = {task: {} for task in tasks}
    for name, value in asked.items():
        if not isinstance(name, str) or not any(name in known[task] for task in tasks):
            has = "; ".join(f"in {_of(task)} it has {_names(catalogue[family][task])}"
                            for task in tasks)
            raise errors.InputError(
                f"params names {quoted(name)}, which {family} does not have: {has}.")
        where = f"params[{family!r}][{name!r}]"
        failed = None
        for task in tasks:
            if name not in known[task]:
                other = catalogue[family][task]
                got = errors.InputError(
                    f"params names {name!r} of {family}, which it does not have in "
                    f"{_of(task)}: there it has {_names(other)}.")
            else:
                try:
                    got = _values(known[task][name], value, where)
                except errors.InputError as exc:
                    got = failed = exc
            if isinstance(got, errors.InputError):
                if not isinstance(read[task], errors.InputError):
                    read[task] = got
            elif not isinstance(read[task], errors.InputError):
                read[task][name] = got
        if failed is not None and all(
                name not in known[task] or isinstance(read[task], errors.InputError)
                for task in tasks):
            raise failed
    for task in tasks:
        if isinstance(read[task], dict):
            read[task] = {p.name: read[task][p.name] for p in catalogue[family][task]
                          if p.name in read[task]}
    return read


def check(params, families, tasks, catalogue=None):
    """The `params` argument, read: `{task: {family: {name: values}} or an InputError}`.

    `families` are those that run, in order, and `tasks` those the run may turn out to have.
    What no task can take is an `InputError` here, before anything is loaded; what only the
    task decided later cannot take is held as the error that task ends in.
    """
    catalogue = PROFILE if catalogue is None else catalogue
    if params is None:
        return {task: {} for task in tasks}
    if not isinstance(params, Mapping):
        raise errors.InputError("params must be None or a mapping from a model family to its "
                                f"parameters, such as {{'forest': {{'max_depth': 5}}}}; got "
                                f"{quoted(params)}.")
    for family, asked in params.items():
        if not isinstance(family, str) or family not in catalogue:
            raise errors.InputError(f"params names {quoted(family)}, which is no model family; the "
                                    f"families are {', '.join(catalogue)} (the case counts).")
        if not isinstance(asked, Mapping):
            raise errors.InputError(f"params[{family!r}] must be a mapping from a parameter to "
                                    f"its value, a list of values or a range; got {quoted(asked)}.")
        if family not in families:
            raise errors.InputError(
                f"params sets {family}, which this run does not have: it has "
                f"{', '.join(families)}. Name {family} in models as well, or leave it out of "
                "params.")
    read = {task: {} for task in tasks}
    for family in families:
        if not params.get(family):
            continue
        for task, got in _read_family(family, params[family], tasks, catalogue).items():
            if isinstance(read[task], errors.InputError):
                continue
            if isinstance(got, errors.InputError):
                read[task] = got
            else:
                read[task][family] = got
    if all(isinstance(got, errors.InputError) for got in read.values()):
        raise read[tasks[0]]
    for task, got in read.items():
        if isinstance(got, dict):
            total = sum(n_settings(values) for values in got.values())
            if total > MAX_SETTINGS:
                read[task] = errors.InputError(
                    f"params asks for {total} settings (every combination of the values given); "
                    f"one run takes at most {MAX_SETTINGS}. Give fewer values.")
    if all(isinstance(got, errors.InputError) for got in read.values()):
        raise read[tasks[0]]
    return read


def n_settings(values):
    """How many settings `{name: values}` is: every combination."""
    count = 1
    for given in values.values():
        count *= len(given)
    return count


def settings(values):
    """Every combination of `{name: values}`, the first name changing slowest, as mappings."""
    return [dict(zip(values, row)) for row in product(*values.values())]


def read_text(text):
    """One `FAMILY.PARAMETER=VALUES` of the command line, as `(family, name, value)`; a
    `ValueError` says what is wrong with its form. VALUES is one value, several separated by
    commas, or a range: `100:500:100` goes up by 100, `0.001:10:x10` is multiplied by 10."""
    head, equals, values = text.partition("=")
    family, dot, name = head.partition(".")
    if not equals or not dot or not family or not name:
        raise ValueError(f"{text!r} is not FAMILY.PARAMETER=VALUES")
    if values == "":
        raise ValueError(f"{text!r} gives no value")
    if ":" in values:
        parts = values.split(":")
        by = "times" if len(parts) == 3 and parts[2].lower().startswith("x") else "step"
        if len(parts) != 3:
            raise ValueError(f"{values!r} is not a range; write MIN:MAX:STEP, or MIN:MAX:xTIMES")
        numbers = [_word(p) for p in (parts[0], parts[1], parts[2][by == "times":])]
        if not all(_is_number(n) for n in numbers):
            raise ValueError(f"{values!r} is not a range of numbers; write MIN:MAX:STEP, or "
                             "MIN:MAX:xTIMES")
        return family, name, dict(zip(("min", "max", by), numbers))
    items = values.split(",")
    if "" in items:
        raise ValueError(f"{values!r} holds an empty item; separate values by single commas, "
                         "with no spaces")
    read = [_word(item) for item in items]
    return family, name, read[0] if len(read) == 1 else read


def _word(text):
    """`none`, `true`, `false`, a number, or the text itself."""
    plain = {"none": None, "true": True, "false": False}
    if text.lower() in plain:
        return plain[text.lower()]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text


def plain_values(read):
    """`{family: {name: values}}` as the output writes it: a list for a value that is a list."""
    return {family: {name: [list(v) if isinstance(v, tuple) else v for v in given]
                     for name, given in values.items()} for family, values in read.items()}


__all__ = ["Param", "PROFILE", "FORECAST", "check", "settings", "n_settings", "defaults",
           "plain_values", "read_text", "shown", "quoted", "MAX_VALUES", "MAX_SETTINGS",
           "SVM_STEPS"]
