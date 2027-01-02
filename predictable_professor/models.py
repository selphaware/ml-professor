"""Model families (spec 4.1), predictions on a preprocessed matrix, and selection (step 9).

A family is a mapping `{"name", "grid", "make"}`; `make(task, params, seed, n_jobs)`
returns a new unfitted estimator. The same shape serves the built-in families
and those given through `extensions.use`.
"""
import warnings
from contextlib import contextmanager
from numbers import Integral

import numpy as np

from predictable_professor import errors, extensions
from predictable_professor import params as catalogue
from predictable_professor.svm import SupportVectors

CLASSIFICATION = "classification"
REGRESSION = "regression"

# The built-in families, in the order of the models table and of the tie-break (CP13, CP17).
FAMILY_NAMES = catalogue.FAMILIES
DEFAULT_FAMILIES = {"full": ("linear", "forest", "boosting"), "fast": ("linear", "tree")}
FAST_FAMILIES = ("linear", "tree")
DEFAULT_MAX_ITER = 1000
# scikit-learn's solvers of a ridge regression that go step by step, up to a cap.
STEPWISE_RIDGE = ("lbfgs", "lsqr", "sag", "saga", "sparse_cg")


class ScaledTarget:
    """A regression fitted on the target put on a mean of 0 and a spread of 1 over the rows of
    the fit, so that one setting means the same on every table; its predictions are turned
    back."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        values = np.asarray(y, dtype=float).reshape(-1)
        self.mean_ = float(np.mean(values))
        self.scale_ = float(np.std(values)) or 1.0
        self.estimator.fit(X, (values - self.mean_) / self.scale_)
        return self

    def predict(self, X):
        return np.asarray(self.estimator.predict(X), dtype=float) * self.scale_ + self.mean_


# Each `_make` is handed every parameter of the catalogue: the caller's, or its default.

def _make_linear(task, params, seed, n_jobs, max_iter):
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

    if task == CLASSIFICATION:
        return LogisticRegression(max_iter=max_iter, random_state=seed, **params)
    if params["alpha"] == 0:
        # No penalty. A category's columns add up to the constant, so many lines fit equally
        # well: this takes the smallest, where `Ridge` can end at weights of 1e14.
        return LinearRegression(fit_intercept=params["fit_intercept"],
                                positive=params["positive"])
    # Solved directly it has no cap; a solver the caller names that goes step by step has.
    stepwise = params["solver"] in STEPWISE_RIDGE or params["positive"]
    return Ridge(max_iter=max_iter if stepwise else None, random_state=seed, **params)


def _make_lasso(task, params, seed, n_jobs, max_iter):
    from sklearn.linear_model import Lasso, LogisticRegression

    if task == CLASSIFICATION:
        return LogisticRegression(l1_ratio=1.0, max_iter=max_iter, random_state=seed, **params)
    return ScaledTarget(Lasso(max_iter=max_iter, random_state=seed, **params))


def _make_tree(task, params, seed, n_jobs, max_iter):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if task == CLASSIFICATION:
        return DecisionTreeClassifier(random_state=seed, **params)
    return DecisionTreeRegressor(random_state=seed, **params)


def _make_forest(task, params, seed, n_jobs, max_iter):
    """A forest fitted with `n_jobs` threads and predicting on one."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    base = RandomForestClassifier if task == CLASSIFICATION else RandomForestRegressor

    class _Forest(base):
        def predict(self, X):
            self.n_jobs = 1
            return super().predict(X)

        def predict_proba(self, X):
            self.n_jobs = 1
            return super().predict_proba(X)

    return _Forest(random_state=seed, n_jobs=n_jobs, **params)


def _make_boosting(task, params, seed, n_jobs, max_iter):
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)

    cls = (HistGradientBoostingClassifier if task == CLASSIFICATION
           else HistGradientBoostingRegressor)
    return cls(random_state=seed, **params)


def _make_svm(task, params, seed, n_jobs, max_iter):
    return SupportVectors(task, params, seed)


# The parameters of the network that are the tool's own loop's, not scikit-learn's.
NETWORK_LOOP = ("n_iter_no_change", "tol", "validation_fraction")


class _Network:
    """scikit-learn's network trained one pass at a time by the tool's own loop, which
    stops on the loss of an inner tenth of the fit's rows (CP13 section 4, D93).

    In a regression the target is standardised over the rows of the fit and the
    predictions are turned back. `stopped_at_cap` says whether a fit made `max_iter`
    passes and patience had not ended it.
    """

    def __init__(self, task, params, seed, max_iter):
        self.task = task
        self.params = params
        self.seed = seed
        self.max_iter = max_iter

    def _estimator(self):
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        cls = MLPClassifier if self.task == CLASSIFICATION else MLPRegressor
        given = {name: value for name, value in self.params.items() if name not in NETWORK_LOOP}
        given["hidden_layer_sizes"] = tuple(int(n) for n in given["hidden_layer_sizes"])
        return cls(random_state=self.seed, **given)

    def fit(self, X, y):
        from sklearn.metrics import log_loss
        from sklearn.model_selection import train_test_split

        classify = self.task == CLASSIFICATION
        patience, least_gain, inner_share = (self.params[name] for name in NETWORK_LOOP)
        target = np.asarray(y)
        if not classify:
            values = np.asarray(target, dtype=float).reshape(-1)
            self.mean_ = float(np.mean(values))
            deviation = float(np.std(values))
            self.scale_ = 1.0 if deviation == 0 else deviation
            target = (values - self.mean_) / self.scale_
        x_train, x_inner, y_train, y_inner = train_test_split(
            X, target, test_size=inner_share, random_state=self.seed,
            stratify=target if classify else None)
        network = self._estimator()
        classes = np.unique(target) if classify else None
        best_loss, kept, waited, patience_ended = None, None, 0, False
        for _ in range(self.max_iter):
            if classify:
                network.partial_fit(x_train, y_train, classes=classes)
                loss = log_loss(y_inner, network.predict_proba(x_inner), labels=classes)
            else:
                network.partial_fit(x_train, y_train)
                loss = float(np.mean((network.predict(x_inner) - y_inner) ** 2))
            if np.isfinite(loss) and (best_loss is None or best_loss - loss > least_gain):
                best_loss = loss
                kept = ([c.copy() for c in network.coefs_],
                        [b.copy() for b in network.intercepts_])
                waited = 0
            else:
                waited += 1
                if waited == patience:
                    patience_ended = True
                    break
        if kept is None:
            raise ValueError("the network's loss on its inner rows was not finite on any pass")
        network.coefs_, network.intercepts_ = kept
        self.network_ = network
        self.stopped_at_cap = not patience_ended
        return self

    def predict_proba(self, X):
        return self.network_.predict_proba(X)

    def predict(self, X):
        if self.task == CLASSIFICATION:
            return self.network_.predict(X)
        standardised = np.asarray(self.network_.predict(X), dtype=float)
        return standardised * self.scale_ + self.mean_


def _make_network(task, params, seed, n_jobs, max_iter):
    """The network of CP13 section 4, trained by the tool's own loop."""
    return _Network(task, params, seed, max_iter)


BUILDERS = {"linear": _make_linear, "lasso": _make_lasso, "tree": _make_tree,
            "forest": _make_forest, "boosting": _make_boosting, "svm": _make_svm,
            "network": _make_network}


class Maker:
    """The `make` of a built-in family: the settings given, over the catalogue's defaults."""

    def __init__(self, family, max_iter, of=None):
        self.family = family
        self.max_iter = max_iter
        self.of = of or catalogue.PROFILE

    def __call__(self, task, params, seed, n_jobs):
        every = {**catalogue.defaults(self.family, task, self.of), **params}
        return BUILDERS[self.family](task, every, seed, n_jobs, self.max_iter)


def fits_side_by_side(make):
    """Whether the family's fits run beside one another: each takes one thread, and long."""
    return getattr(make, "family", None) == "svm"


def predicts_side_by_side(make):
    """Whether the family's predictions of the shuffled holdout run beside one another."""
    return getattr(make, "family", None) in ("forest", "svm")


# The usual settings of spec 4.1, index 0 (the family's default) first.
_LINEAR_GRID = {
    CLASSIFICATION: (("C",), [(1.0,), (0.001,), (0.01,), (0.1,), (10.0,), (100.0,)]),
    REGRESSION: (("alpha",), [(1.0,), (0.01,), (0.1,), (10.0,), (100.0,), (1000.0,)]),
}
_LASSO_GRID = {
    CLASSIFICATION: (("C",), [(1.0,), (0.01,), (0.03,), (0.1,), (0.3,), (10.0,)]),
    REGRESSION: (("alpha",), [(0.01,), (0.0001,), (0.001,), (0.003,), (0.03,), (0.1,)]),
}
_FOREST_GRID = {
    CLASSIFICATION: [(1, "sqrt"), (1, 1 / 3), (5, "sqrt"), (5, 1 / 3), (20, "sqrt"), (20, 1 / 3)],
    REGRESSION: [(1, 1 / 3), (1, "sqrt"), (5, 1 / 3), (5, "sqrt"), (20, 1 / 3), (20, "sqrt")],
}
_BOOSTING_GRID = [(31, 0.1, 100), (31, 0.05, 300), (7, 0.1, 100),
                  (7, 0.05, 300), (63, 0.1, 100), (63, 0.05, 300)]
_SVM_GRID = [(1.0, "scale"), (10.0, "scale"), (10.0, 0.1), (10.0, 0.01), (100.0, 0.01),
             (100.0, 0.001)]
# `hidden_layer_sizes` is held as a list of whole numbers, as `models[].params` writes it.
_NETWORK_GRID = [([100], 0.0001), ([100], 0.01), ([32], 0.0001), ([32], 0.01),
                 ([64, 32], 0.0001), ([64, 32], 0.01)]


def _grid(names, rows):
    """One params mapping per grid row."""
    return [dict(zip(names, row)) for row in rows]


def usual_settings(family, task, profile="full"):
    """The settings a family runs when the caller sets none of its parameters."""
    if family == "linear":
        rows = _grid(*_LINEAR_GRID[task])
        return rows[:1] if profile == "fast" else rows
    if family == "lasso":
        return _grid(*_LASSO_GRID[task])
    if family == "forest":
        return _grid(("min_samples_leaf", "max_features"), _FOREST_GRID[task])
    if family == "boosting":
        return _grid(("max_leaf_nodes", "learning_rate", "max_iter"), _BOOSTING_GRID)
    if family == "svm":
        return _grid(("C", "gamma"), _SVM_GRID)
    if family == "network":
        return [{"hidden_layer_sizes": list(sizes), "alpha": alpha}
                for sizes, alpha in _NETWORK_GRID]
    return [{}]


def written(setting):
    """One setting as the models table writes it: a value that is a list as a list."""
    return {name: list(value) if isinstance(value, tuple) else value
            for name, value in setting.items()}


def builtin_families(task, profile, names=None, max_iter=DEFAULT_MAX_ITER, asked=None):
    """The built-in families named by `names` (the profile's default set when None), in
    the fixed order of `FAMILY_NAMES`, whatever order `names` is in. A family in `asked`
    (`{family: {parameter: values}}`) runs every combination of those values, and the others
    their usual settings."""
    if profile not in DEFAULT_FAMILIES:
        raise NotImplementedError(f"the {profile!r} profile's families are not built yet")
    wanted = set(DEFAULT_FAMILIES[profile] if names is None else names)
    allowed = FAST_FAMILIES if profile == "fast" else FAMILY_NAMES
    asked = asked or {}
    return [{"name": name, "make": Maker(name, max_iter),
             "grid": ([written(s) for s in catalogue.settings(asked[name])] if name in asked
                      else usual_settings(name, task, profile))}
            for name in FAMILY_NAMES if name in wanted and name in allowed]


def seam_in_force():
    """Whether `extensions.use(families=...)` replaces the built-in families."""
    return extensions.current_overrides()["families"] is not None


def active_families(task, profile, names=None, max_iter=DEFAULT_MAX_ITER, asked=None):
    """The families in force: those of `extensions.use` when given, whatever `names` and
    `asked` hold; else the built-in families `names` chooses (the profile's when None)."""
    override = extensions.current_overrides()["families"]
    if override is not None:
        return [dict(family) for family in override]
    return builtin_families(task, profile, names, max_iter, asked)


def check_models(names, profile):
    """The `models` argument as a tuple of family names in the fixed order, or None;
    `InputError` for one outside CP13 section 2.1."""
    if names is None:
        return None
    if isinstance(names, str) or not isinstance(names, (list, tuple, set, frozenset)):
        raise errors.InputError(
            "models must be None or a list, tuple, set or frozenset of family names "
            f"({', '.join(FAMILY_NAMES)}); got {names!r}.")
    if len(names) == 0:
        raise errors.InputError(
            "models is empty; name at least one family of " + ", ".join(FAMILY_NAMES)
            + ", or pass None for the profile's default families.")
    for name in names:
        if not isinstance(name, str):
            raise errors.InputError(
                f"Every item of models must be a family name (text); got {name!r}.")
        if name not in FAMILY_NAMES:
            raise errors.InputError(
                f"models names {name!r}, which is no model family; the families are "
                + ", ".join(FAMILY_NAMES) + " (the case counts).")
    if profile == "fast":
        for name in FAMILY_NAMES:
            if name in names and name not in FAST_FAMILIES:
                raise errors.InputError(
                    f"models names {name!r}, which the fast profile does not have: the "
                    "fast profile is its two small models, linear and tree. Pass "
                    f"profile='full' to run {name}.")
    return tuple(name for name in FAMILY_NAMES if name in names)


def check_max_iter(max_iter):
    """`max_iter` as an int, or `InputError`: a whole number of at least 1, not a bool."""
    if (not isinstance(max_iter, Integral) or isinstance(max_iter, (bool, np.bool_))
            or max_iter < 1):
        raise errors.InputError(
            f"max_iter must be a whole number of at least 1; got {max_iter!r}.")
    return int(max_iter)


@contextmanager
def convergence_warnings_held_back():
    """No `ConvergenceWarning` reaches the caller's `warnings` inside the block. For fits on
    several threads, which cannot each hold back their own: the filters are the process's."""
    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        yield


def fit_reaching_cap(estimator, X, y):
    """Fit `estimator` on `(X, y)`. Returns whether the fit did not converge: for an
    estimator that says so itself (`stopped_at_cap`: the network, the svm) its own word;
    otherwise scikit-learn's `ConvergenceWarning`, at the iteration cap or, for a line
    search that fails, earlier. No `ConvergenceWarning` reaches the caller's
    `warnings`; every other warning goes where it went."""
    from sklearn.exceptions import ConvergenceWarning

    caught = []
    with warnings.catch_warnings():
        passed_on = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            if issubclass(category, ConvergenceWarning):
                caught.append(message)
            else:
                passed_on(message, category, filename, lineno, file, line)

        warnings.simplefilter("always", ConvergenceWarning)
        warnings.showwarning = show
        estimator.fit(X, y)
    own_count = getattr(estimator, "stopped_at_cap", None)
    if own_count is not None:
        # What the estimator says of itself decides; its warnings name nothing.
        return bool(own_count)
    return bool(caught)


def configurations(families):
    """One record per configuration, in family order then grid order."""
    configs = []
    for family in families:
        for index, params in enumerate(family["grid"]):
            configs.append({
                "config": f"{family['name']}-{index}",
                "family": family["name"],
                "params": dict(params),
                "make": family["make"],
            })
    return configs


def predict_values(estimator, matrix, task, n_classes=2):
    """Classification: with two classes the probability of the positive class, with
    `n_classes` of three or more the (rows, n_classes) probabilities, column i of
    class code i. Regression: the prediction.

    Raises `ValueError` when the estimator returns a wrong shape or a value
    that is not finite, so the configuration is recorded as failed.
    """
    if task == CLASSIFICATION:
        n_classes = int(n_classes)
        proba = np.asarray(estimator.predict_proba(matrix), dtype=float)
        if proba.ndim != 2 or proba.shape != (len(matrix), n_classes):
            raise ValueError(
                f"predict_proba returned shape {proba.shape}; expected "
                f"({len(matrix)}, {n_classes})")
        values = proba[:, 1].copy() if n_classes == 2 else proba.copy()
    else:
        values = np.asarray(estimator.predict(matrix), dtype=float).reshape(-1)
        if values.shape != (len(matrix),):
            raise ValueError(
                f"predict returned {values.size} values for {len(matrix)} rows")
    if not np.all(np.isfinite(values)):
        raise ValueError("the model predicted a value that is not finite")
    return values


def ranked_configurations(model_records, greater_is_better):
    """Indices of the fitted configurations, best `cv_mean` first; ties keep table order."""
    fitted = [i for i, record in enumerate(model_records)
              if record["status"] == "fitted" and record["cv_mean"] is not None]
    sign = -1.0 if greater_is_better else 1.0
    return sorted(fitted, key=lambda i: (sign * model_records[i]["cv_mean"], i))
