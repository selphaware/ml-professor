"""Model families (spec 4.1), predictions on a preprocessed matrix, and selection (step 9).

A family is a mapping `{"name", "grid", "make"}`; `make(task, params, seed, n_jobs)`
returns a new unfitted estimator. The same shape serves the built-in families
and those given through `extensions.use`.
"""
import warnings
from numbers import Integral

import numpy as np

from mlprofessor import errors, extensions

CLASSIFICATION = "classification"
REGRESSION = "regression"

# The built-in families, in the order of the models table and of the tie-break (CP13).
FAMILY_NAMES = ("linear", "tree", "forest", "boosting", "network")
DEFAULT_FAMILIES = {"full": ("linear", "forest", "boosting"), "fast": ("linear", "tree")}
FAST_FAMILIES = ("linear", "tree")
DEFAULT_MAX_ITER = 1000


class _CappedMaker:
    """The `make` of a built-in family that iterates up to a cap: hands on `max_iter`."""

    def __init__(self, build, max_iter):
        self.build = build
        self.max_iter = max_iter

    def __call__(self, task, params, seed, n_jobs):
        return self.build(task, params, seed, n_jobs, self.max_iter)


def _make_linear(task, params, seed, n_jobs, max_iter=DEFAULT_MAX_ITER):
    from sklearn.linear_model import LogisticRegression, Ridge

    if task == CLASSIFICATION:
        return LogisticRegression(max_iter=max_iter, **params)
    return Ridge(**params)


def _make_tree(task, params, seed, n_jobs):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if task == CLASSIFICATION:
        return DecisionTreeClassifier(random_state=seed, **params)
    return DecisionTreeRegressor(random_state=seed, **params)


def _make_forest(task, params, seed, n_jobs):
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

    return _Forest(n_estimators=100, random_state=seed, n_jobs=n_jobs, **params)


def forest_maker():
    """The `make` of the built-in forest family: its shuffles are predicted side by side."""
    return _make_forest


def _make_boosting(task, params, seed, n_jobs):
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)

    cls = (HistGradientBoostingClassifier if task == CLASSIFICATION
           else HistGradientBoostingRegressor)
    return cls(random_state=seed, early_stopping=False, **params)


NETWORK_PATIENCE = 30
NETWORK_MIN_IMPROVEMENT = 0.0001
NETWORK_INNER_SHARE = 0.1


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
        return cls(hidden_layer_sizes=tuple(int(n) for n in self.params["hidden_layer_sizes"]),
                   alpha=self.params["alpha"], solver="adam", activation="relu",
                   learning_rate_init=0.01, random_state=self.seed)

    def fit(self, X, y):
        from sklearn.metrics import log_loss
        from sklearn.model_selection import train_test_split

        classify = self.task == CLASSIFICATION
        target = np.asarray(y)
        if not classify:
            values = np.asarray(target, dtype=float).reshape(-1)
            self.mean_ = float(np.mean(values))
            deviation = float(np.std(values))
            self.scale_ = 1.0 if deviation == 0 else deviation
            target = (values - self.mean_) / self.scale_
        x_train, x_inner, y_train, y_inner = train_test_split(
            X, target, test_size=NETWORK_INNER_SHARE, random_state=self.seed,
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
            if np.isfinite(loss) and (best_loss is None
                                      or best_loss - loss > NETWORK_MIN_IMPROVEMENT):
                best_loss = loss
                kept = ([c.copy() for c in network.coefs_],
                        [b.copy() for b in network.intercepts_])
                waited = 0
            else:
                waited += 1
                if waited == NETWORK_PATIENCE:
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


def _make_network(task, params, seed, n_jobs, max_iter=DEFAULT_MAX_ITER):
    """The network of CP13 section 4, trained by the tool's own loop."""
    return _Network(task, params, seed, max_iter)


# The grids of spec 4.1, index 0 (the family's default) first.
_LINEAR_GRID = {
    CLASSIFICATION: (("C",), [(1.0,), (0.001,), (0.01,), (0.1,), (10.0,), (100.0,)]),
    REGRESSION: (("alpha",), [(1.0,), (0.01,), (0.1,), (10.0,), (100.0,), (1000.0,)]),
}
_FOREST_GRID = {
    CLASSIFICATION: [(1, "sqrt"), (1, 1 / 3), (5, "sqrt"), (5, 1 / 3), (20, "sqrt"), (20, 1 / 3)],
    REGRESSION: [(1, 1 / 3), (1, "sqrt"), (5, 1 / 3), (5, "sqrt"), (20, 1 / 3), (20, "sqrt")],
}
_BOOSTING_GRID = [(31, 0.1, 100), (31, 0.05, 300), (7, 0.1, 100),
                  (7, 0.05, 300), (63, 0.1, 100), (63, 0.05, 300)]
# `hidden_layer_sizes` is held as a list of whole numbers, as `models[].params` writes it.
_NETWORK_GRID = [([100], 0.0001), ([100], 0.01), ([32], 0.0001), ([32], 0.01),
                 ([64, 32], 0.0001), ([64, 32], 0.01)]


def _grid(names, rows):
    """One params mapping per grid row."""
    return [dict(zip(names, row)) for row in rows]


def builtin_families(task, profile, names=None, max_iter=DEFAULT_MAX_ITER):
    """The built-in families named by `names` (the profile's default set when None), in
    the fixed order of `FAMILY_NAMES`, whatever order `names` is in."""
    if profile not in DEFAULT_FAMILIES:
        raise NotImplementedError(f"the {profile!r} profile's families are not built yet")
    wanted = set(DEFAULT_FAMILIES[profile] if names is None else names)
    linear_make = _CappedMaker(_make_linear, max_iter)
    if profile == "fast":
        linear_default = {"C": 1.0} if task == CLASSIFICATION else {"alpha": 1.0}
        available = {
            "linear": {"name": "linear", "grid": [linear_default], "make": linear_make},
            "tree": {"name": "tree", "grid": [{}], "make": _make_tree},
        }
    else:
        available = {
            "linear": {"name": "linear", "grid": _grid(*_LINEAR_GRID[task]),
                       "make": linear_make},
            "tree": {"name": "tree", "grid": [{}], "make": _make_tree},
            "forest": {"name": "forest", "grid": _grid(("min_samples_leaf", "max_features"),
                                                       _FOREST_GRID[task]),
                       "make": _make_forest},
            "boosting": {"name": "boosting",
                         "grid": _grid(("max_leaf_nodes", "learning_rate", "max_iter"),
                                       _BOOSTING_GRID),
                         "make": _make_boosting},
            "network": {"name": "network",
                        "grid": [{"hidden_layer_sizes": list(sizes), "alpha": alpha}
                                 for sizes, alpha in _NETWORK_GRID],
                        "make": _CappedMaker(_make_network, max_iter)},
        }
    return [available[name] for name in FAMILY_NAMES if name in wanted and name in available]


def seam_in_force():
    """Whether `extensions.use(families=...)` replaces the built-in families."""
    return extensions.current_overrides()["families"] is not None


def active_families(task, profile, names=None, max_iter=DEFAULT_MAX_ITER):
    """The families in force: those of `extensions.use` when given, whatever `names`
    holds; else the built-in families `names` chooses (the profile's when None)."""
    override = extensions.current_overrides()["families"]
    if override is not None:
        return [dict(family) for family in override]
    return builtin_families(task, profile, names, max_iter)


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


def fit_reaching_cap(estimator, X, y):
    """Fit `estimator` on `(X, y)`. Returns whether the fit did not converge: for an
    estimator that keeps its own count (`stopped_at_cap`, the network) that count;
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
        # The network's own count of passes decides; its warnings name nothing.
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
