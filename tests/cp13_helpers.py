"""Shared helpers of the twelfth pass (CP13): the caller's list of model families, the
iteration cap, and a small neural network (D67, D75, D92). Builds on `mlp_helpers`,
`cp3_helpers`, `cp7_helpers` and `cp12_helpers`; holds no test.

As in `cp7_helpers` and `cp12_helpers`, nothing here adds anything to a call: `run`,
`full`, `raised` and `run_cli` call the application exactly as written, so a test passes
`time_col`, `group_col`, `models` and `max_iter` itself (D63).

The contract of the pass is `docs/change-prompts/CP13-models-and-network.md`; the section
numbers below are its sections.

`Recorder` watches the scikit-learn estimators the tool builds, from the outside: it wraps
`fit` of `MLPClassifier`/`MLPRegressor` (through their common base, which defines `fit`)
and of `LogisticRegression`, and `predict`/`predict_proba` of the two networks. At each
fit it reads the estimator's own `get_params()`, the rows' count, the `y` it was handed,
`n_iter_`, and whether scikit-learn said `ConvergenceWarning`; the warning is issued again
after it is read, so whatever the tool does with it is unchanged. Reading the parameters
at fit time, on the object that is fitted, is more robust than wrapping `__init__`:
scikit-learn's `clone` and any wrapper the tool builds call `__init__` too, and only the
fitted object says what was really used.

Nothing here imports `predictable_professor` at module level: each test imports the application
inside its own body.
"""
import itertools
import re
import warnings as _warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import cp3_helpers as c
import cp7_helpers as s
import cp12_helpers as r
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}

# Names fixed by the pass (contract section 6).
FAMILIES = ("linear", "tree", "forest", "boosting", "network")
DEFAULTS = {"full": ["linear", "forest", "boosting"], "fast": ["linear", "tree"]}
FAST_ONLY = ("linear", "tree")
LEFT_OUT = "default_family_left_out"
NOT_CONVERGED = "not_converged"

# The signature of contract section 2, in order, with its defaults.
SIGNATURE = list(r.SIGNATURE) + [("models", None), ("max_iter", 1000)]

# The grids of spec 4.1 and contract section 4, configuration by configuration.
LINEAR_C = [1.0, 0.001, 0.01, 0.1, 10.0, 100.0]
LINEAR_ALPHA = [1.0, 0.01, 0.1, 10.0, 100.0, 1000.0]
NETWORK_GRID = [((100,), 0.0001), ((100,), 0.01), ((32,), 0.0001), ((32,), 0.01),
                ((64, 32), 0.0001), ((64, 32), 0.01)]
NETWORK_FIXED = {"solver": "adam", "activation": "relu", "early_stopping": True,
                 "validation_fraction": 0.1, "n_iter_no_change": 30,
                 "learning_rate_init": 0.01, "tol": 1e-4}
NETWORK_NAMES = [f"network-{i}" for i in range(6)]
LINEAR_NAMES = [f"linear-{i}" for i in range(6)]
_THIRD = 1 / 3
FOREST = {"classification": [(1, "sqrt"), (1, _THIRD), (5, "sqrt"), (5, _THIRD),
                             (20, "sqrt"), (20, _THIRD)],
          "regression": [(1, _THIRD), (1, "sqrt"), (5, _THIRD), (5, "sqrt"),
                         (20, _THIRD), (20, "sqrt")]}
BOOSTING = [(31, 0.1, 100), (31, 0.05, 300), (7, 0.1, 100), (7, 0.05, 300),
            (63, 0.1, 100), (63, 0.05, 300)]


def expected_configs(families, task="classification", profile="full"):
    """`[(config, family, params)]` of the families named, in the fixed order (spec 4.1)."""
    out = []
    for family in FAMILIES:
        if family not in families:
            continue
        if family == "linear":
            if profile == "fast":
                grid = [{"C": 1.0}] if task == "classification" else [{"alpha": 1.0}]
            elif task == "classification":
                grid = [{"C": v} for v in LINEAR_C]
            else:
                grid = [{"alpha": v} for v in LINEAR_ALPHA]
        elif family == "tree":
            grid = [{}]
        elif family == "forest":
            grid = [{"min_samples_leaf": a, "max_features": b} for a, b in FOREST[task]]
        elif family == "boosting":
            grid = [{"max_leaf_nodes": a, "learning_rate": b, "max_iter": it}
                    for a, b, it in BOOSTING]
        else:
            grid = [{"hidden_layer_sizes": list(hl), "alpha": a} for hl, a in NETWORK_GRID]
        out.extend((f"{family}-{i}", family, p) for i, p in enumerate(grid))
    return out


def same_params(actual, expected):
    """Grid arguments equal, floats within 1e-12, lists element by element, no bool for
    a number."""
    if set(actual) != set(expected):
        return False
    for key, want in expected.items():
        got = actual[key]
        if isinstance(want, list):
            if not isinstance(got, list) or len(got) != len(want):
                return False
            if any(type(g) is not int or g != w for g, w in zip(got, want)):
                return False
        elif isinstance(want, float):
            if isinstance(got, (bool, str)) or abs(float(got) - want) > 1e-12:
                return False
        elif isinstance(want, int):
            if type(got) is not int or got != want:
                return False
        elif got != want:
            return False
    return True


# ------------------------------------------------------------------ running

def run(frame, target="y", *, time_col, group_col, families=None, steps=None, seed=0,
        **kw):
    """`profile()` exactly as called (fast profile, one core by default); both statements,
    `models` and `max_iter` are the caller's."""
    return s.run(frame, target, families=families, steps=steps, seed=seed,
                 time_col=time_col, group_col=group_col, **kw)


def full(frame, target="y", *, time_col, group_col, families=None, steps=None, seed=0,
         **kw):
    """The same under `profile="full"`, one core."""
    return run(frame, target, time_col=time_col, group_col=group_col, families=families,
               steps=steps, seed=seed, profile="full", **kw)


def raised(frame, target="y", families=None, steps=None, **kw):
    """The `ProfileError` of the call exactly as made (fast and one core unless given)."""
    return s.raised(frame, target, families=families, steps=steps, **kw)


def run_cli(tmp_path, frame, target="y", *flags, name="table", fast=True):
    """`cp12_helpers.run_cli`: the command line exactly as given, one core, seed 0, the
    output in `tmp_path/out_<name>`; `--profile fast` added only when `fast`."""
    if fast:
        return r.run_cli(tmp_path, frame, target, *flags, name=name, fast=True)
    return r.run_cli(tmp_path, frame, target, "--n-jobs", "1", "--seed", "0", *flags,
                     name=name, fast=False)


error_line = r.error_line


def assert_input_error(err):
    from predictable_professor import errors

    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"
    assert err.code == "input_error", err.code


# ------------------------------------------------------------------ readers

def models(result):
    return h.models_of(result)


def configs(result):
    return [m["config"] for m in models(result)]


def families_in_table(result):
    """The distinct values of `models[].family`, in table order."""
    out = []
    for m in models(result):
        if m["family"] not in out:
            out.append(m["family"])
    return out


def input_models(result):
    return h.plain(result.to_dict()["input"]["models"])


def input_max_iter(result):
    return result.to_dict()["input"]["max_iter"]


def of_code(result, code):
    return [w for w in r.warnings(result) if w["code"] == code]


def one_of_code(result, code):
    found = of_code(result, code)
    assert len(found) == 1, (code, found, h.warnings_of(result))
    assert found[0]["column"] is None, found[0]
    return found[0]


_CONFIG = re.compile(r"(?<![\w-])((?:linear|tree|forest|boosting|network)-\d+)(?![\w-])")


def configs_named(message):
    """The configuration names a message holds, each once, in the order they first
    appear."""
    out = []
    for name in _CONFIG.findall(str(message)):
        if name not in out:
            out.append(name)
    return out


def holds_whole_number(message, value):
    """`value` is written in `message` as a whole number in digits: not part of a longer
    number, of a name (`linear-1`), or of a decimal."""
    pattern = re.compile(rf"(?<![\w.\-]){int(value)}(?![\w])(?!\.\d)")
    return pattern.search(str(message)) is not None


def first_positions(message, names):
    text = str(message)
    return [text.find(n) for n in names]


def without_timing(result, *more):
    return r.without_timing(result, *more)


assert_same_run = r.assert_same_run
assert_files_match = r.assert_files_match


def assert_reconciles(result, passed_models, seam=False):
    """Contract section 5: `input.models` is the distinct families of the table in table
    order; `default_family_left_out` exactly when due; `not_converged` names only a
    `linear` configuration of a classification or a `network` one."""
    d = result.to_dict()
    assert h.plain(d["input"]["models"]) == families_in_table(result), (
        d["input"]["models"], families_in_table(result))
    assert type(d["input"]["max_iter"]) is int and d["input"]["max_iter"] >= 1
    profile = d["meta"]["profile"]
    due = (passed_models is not None and not seam
           and any(f not in d["input"]["models"] for f in DEFAULTS[profile]))
    assert len(of_code(result, LEFT_OUT)) == (1 if due else 0), h.warnings_of(result)
    task = d["task"]["type"]
    for w in of_code(result, NOT_CONVERGED):
        for name in configs_named(w["message"]):
            family = name.split("-")[0]
            assert family == "network" or (family == "linear" and task == "classification"), (
                name, w["message"])
    assert len(of_code(result, NOT_CONVERGED)) <= 1


# ------------------------------------------------------------------ recording

@contextmanager
def _patched(owner, name, wrapper):
    original = owner.__dict__[name]
    # `partial_fit` is a descriptor (`available_if`); the class attribute is the function.
    setattr(owner, name, wrapper(getattr(owner, name)))
    try:
        yield
    finally:
        setattr(owner, name, original)


class Recorder:
    """What the tool hands scikit-learn, watched from the outside (contract 4, D93).

    For each network (one estimator object is one fit, step 3 of contract 4): its
    `get_params()` at its first `partial_fit`, the matrix and target of that call,
    whether every later call was handed the same matrix and target, the `classes` it was
    given, and the number of calls (the passes). Every `predict`/`predict_proba` of a
    network is recorded in call order; one made on the matrix the fit first predicted
    after a pass is an inner prediction (the loop's loss), any other is scored. Calls of
    `fit` on a network are counted (the loop makes none). For the logistic regression,
    each `fit` with its parameters and whether scikit-learn said `ConvergenceWarning`
    (the warning is issued again after it is read).

    `fail` and `non_finite` are optional predicates on a network's parameters: its first
    `partial_fit` raises, or its predictions are not finite. `keep_weights` keeps a copy
    of the weights after every pass and at every scored prediction."""

    def __init__(self, fail=None, non_finite=None, keep_weights=False):
        self.nets = {}
        self.order = []
        self.fits = []
        self.network_fit_calls = 0
        self.fail = fail
        self.non_finite = non_finite
        self.keep_weights = keep_weights
        self._ids = itertools.count()

    def _oid(self, est):
        if "cp13_oid" not in vars(est):
            est.cp13_oid = next(self._ids)
        return est.cp13_oid

    @staticmethod
    def _weights(est):
        return ([np.array(c, copy=True) for c in est.coefs_],
                [np.array(i, copy=True) for i in est.intercepts_])

    def _partial_fit_wrapper(self, cls_name):
        rec = self

        def wrap(original):
            def partial_fit(est, X, y, *args, **kwargs):
                oid = rec._oid(est)
                Xa = np.asarray(X, dtype=float)
                ya = np.ravel(np.asarray(y)).copy()
                net = rec.nets.get(oid)
                if net is None:
                    params = est.get_params(deep=False)
                    net = {"oid": oid, "cls": cls_name, "params": params,
                           "X0": Xa.copy(), "y0": ya, "same": True, "passes": 0,
                           "classes": kwargs.get("classes", args[0] if args else None),
                           "inner_X": None, "inner_outs": [], "scored": [],
                           "weights": [], "raised": False}
                    rec.nets[oid] = net
                    rec.order.append(oid)
                    if rec.fail is not None and rec.fail(params):
                        net["raised"] = True
                        raise RuntimeError("deliberate failure of a network fit (cp13 test)")
                else:
                    if Xa.shape != net["X0"].shape or not np.array_equal(Xa, net["X0"]) \
                            or not np.array_equal(ya, net["y0"]):
                        net["same"] = False
                out = original(est, X, y, *args, **kwargs)
                net["passes"] += 1
                if rec.keep_weights:
                    net["weights"].append(rec._weights(est))
                return out
            return partial_fit
        return wrap

    def _fit_counter(self):
        rec = self

        def wrap(original):
            def fit(est, *args, **kwargs):
                rec.network_fit_calls += 1
                return original(est, *args, **kwargs)
            return fit
        return wrap

    def _predict_wrapper(self, method):
        rec = self

        def wrap(original):
            def predict(est, X, *args, **kwargs):
                out = np.asarray(original(est, X, *args, **kwargs), dtype=float)
                if rec.non_finite is not None and rec.non_finite(est.get_params(deep=False)):
                    out = np.full_like(out, np.nan)
                net = rec.nets.get(vars(est).get("cp13_oid"))
                if net is not None:
                    Xa = np.asarray(X, dtype=float)
                    if net["inner_X"] is None and net["passes"] > 0 and not net["scored"]:
                        net["inner_X"] = Xa.copy()
                    if net["inner_X"] is not None and Xa.shape == net["inner_X"].shape \
                            and np.array_equal(Xa, net["inner_X"]):
                        net["inner_outs"].append(out.copy())
                    else:
                        net["scored"].append({
                            "method": method, "X": Xa.copy(), "out": out.copy(),
                            "weights": rec._weights(est) if rec.keep_weights else None})
                return out
            return predict
        return wrap

    def _logistic_wrapper(self):
        from sklearn.exceptions import ConvergenceWarning

        rec = self

        def wrap(original):
            def fit(est, X, y, *args, **kwargs):
                entry = {"kind": "logistic", "params": est.get_params(deep=False),
                         "n": int(np.shape(X)[0]), "hit": False}
                rec.fits.append(entry)
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always")
                    out = original(est, X, y, *args, **kwargs)
                entry["hit"] = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                for w in caught:
                    _warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                return out
            return fit
        return wrap

    @contextmanager
    def active(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron

        with _patched(MLPClassifier, "partial_fit", self._partial_fit_wrapper("MLPClassifier")), \
                _patched(MLPRegressor, "partial_fit", self._partial_fit_wrapper("MLPRegressor")), \
                _patched(BaseMultilayerPerceptron, "fit", self._fit_counter()), \
                _patched(LogisticRegression, "fit", self._logistic_wrapper()), \
                _patched(MLPRegressor, "predict", self._predict_wrapper("predict")), \
                _patched(MLPClassifier, "predict_proba",
                         self._predict_wrapper("predict_proba")):
            yield self

    # readers
    def network_fits(self):
        """Every network fit, in the order its first pass was made."""
        return [self.nets[oid] for oid in self.order]

    def logistic_fits(self, max_iter=None):
        return [f for f in self.fits if f["kind"] == "logistic"
                and (max_iter is None or f["params"]["max_iter"] == max_iter)]


def network_config(params):
    """The configuration name of a network's parameters, by the grid of contract 4."""
    key = (tuple(int(v) for v in np.atleast_1d(params["hidden_layer_sizes"])),
           float(params["alpha"]))
    for i, (hl, a) in enumerate(NETWORK_GRID):
        if key == (hl, a):
            return f"network-{i}"
    raise AssertionError(f"a network fit with parameters off the grid: {key}")


def linear_config(params):
    """The configuration name of a logistic fit by its `C`, or None for a `C` off the
    grid (a fit that is not one of the models')."""
    for i, value in enumerate(LINEAR_C):
        if abs(float(params["C"]) - value) <= 1e-12:
            return f"linear-{i}"
    return None


# ------------------------------------------------------------------ the loop of contract 4

PATIENCE = 30
IMPROVEMENT = 1e-4


def stop_rule(losses, max_iter):
    """Contract 4 step 4 over a sequence of inner losses: `(passes, best, by_patience)`,
    the pass the loop ends on (1-based), the index of the best pass (0-based, None when
    no loss is finite) and whether patience ended it. Patience is asked first."""
    best, best_idx, count = None, None, 0
    for p, loss in enumerate(losses):
        if np.isfinite(loss) and (best is None or best - loss > IMPROVEMENT):
            best, best_idx, count = loss, p, 0
        else:
            count += 1
        if count >= PATIENCE:
            return p + 1, best_idx, True
        if p + 1 >= max_iter:
            return p + 1, best_idx, False
    return len(losses), best_idx, False


def inner_losses(net, y_inner, task, n_classes=None):
    """The inner loss of every recorded pass, from the loop's own inner predictions."""
    from sklearn.metrics import log_loss

    out = []
    for proba in net["inner_outs"]:
        if task == "classification":
            if not np.all(np.isfinite(proba)):
                out.append(np.nan)
                continue
            out.append(float(log_loss(y_inner, proba, labels=list(range(n_classes)))))
        else:
            out.append(float(np.mean((np.ravel(proba) - np.asarray(y_inner, float)) ** 2)))
    return out


def standardised(values):
    """Contract 4 step 1: `numpy.std` with no correction, a deviation of 0 read as 1."""
    values = np.asarray(values, dtype=float)
    sd = float(np.std(values))
    sd = sd if sd != 0.0 else 1.0
    mean = float(np.mean(values))
    return (values - mean) / sd, mean, sd


def is_standardised_from(handed, raw, tol=1e-9):
    """`handed` is `raw` standardised by contract 4 step 1. Returns 0 (the divisor) or
    None."""
    handed = np.asarray(handed, dtype=float)
    raw = np.asarray(raw, dtype=float)
    if handed.shape != raw.shape:
        return None
    return 0 if np.allclose(handed, standardised(raw)[0], rtol=0.0, atol=tol) else None


class Ctx:
    """What a test knows of a run, to find the rows of each network fit: the table, its
    feature columns (all numeric, all reaching the models), the target, the task, the
    seed, and the candidate row sets of the run's fits, each as positions in the pinned
    order (spec 2.6), taken from the build's own split functions."""

    def __init__(self, frame, features, task, candidates, holdout, target="y", seed=0):
        self.frame, self.features, self.task = frame, list(features), task
        self.candidates = [np.asarray(c, dtype=int) for c in candidates]
        self.holdout = np.asarray(holdout, dtype=int)
        self.target, self.seed = target, seed
        values = frame[target].to_numpy()
        if task == "classification":
            self.classes = sorted(set(values.tolist()))
            position = {v: i for i, v in enumerate(self.classes)}
            self.codes = np.array([position[v] for v in values.tolist()], dtype=int)
        else:
            self.classes = None
            self.codes = values.astype(float)

    def matrix(self, fit_rows, rows):
        """The preprocessed matrix of `rows`, the preprocessing fitted on `fit_rows`
        (`stages.Preprocessor`, which `profile()` uses: spec 2.7)."""
        from predictable_professor import stages

        kinds = {name: "numeric" for name in self.features}
        pre = stages.Preprocessor(kinds).fit(self.frame.iloc[fit_rows][self.features])
        out = pre.transform(self.frame.iloc[rows][self.features])
        return out[self.features].to_numpy(dtype=float)

    def split_of(self, rows, stratify=True):
        """Contract 4 steps 1 and 2 on `rows`: a dict of the fit's matrix and target and
        its inner split, or None when `train_test_split` raises."""
        from sklearn.model_selection import train_test_split

        X = self.matrix(rows, rows)
        mean = sd = None
        if self.task == "classification":
            y = self.codes[rows]
        else:
            y, mean, sd = standardised(self.codes[rows])
        idx = np.arange(len(rows))
        try:
            X_tr, X_in, y_tr, y_in, i_tr, i_in = train_test_split(
                X, y, idx, test_size=0.1, random_state=self.seed,
                stratify=y if (self.task == "classification" and stratify) else None)
        except ValueError:
            return None
        return {"rows": np.asarray(rows), "X": X, "y": y, "X_tr": X_tr, "X_in": X_in,
                "y_tr": y_tr, "y_in": y_in, "i_tr": i_tr, "i_in": i_in,
                "mean": mean, "sd": sd}

    def identify(self, net):
        """The candidate whose inner training rows, matrix and target, are exactly what
        the fit's first pass was handed; None when there is none."""
        n_fit = None
        for rows in self.candidates:
            n = len(rows)
            if n - int(np.ceil(0.1 * n)) != net["X0"].shape[0]:
                continue
            got = self.split_of(rows)
            if got is None:
                continue
            if np.allclose(got["X_tr"], net["X0"], rtol=0.0, atol=1e-12) and \
                    np.allclose(np.asarray(got["y_tr"], float), np.asarray(net["y0"], float),
                                rtol=0.0, atol=1e-12):
                return got
            n_fit = n
        return None

    def losses(self, net, got):
        return inner_losses(net, got["y_in"], self.task,
                            None if self.classes is None else len(self.classes))


def replay(ctx, got, config, max_iter):
    """Contract 4 steps 3 to 5, with scikit-learn directly, on a fit's split: the
    estimator with the kept weights, and the inner loss of every pass."""
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    sizes, alpha = NETWORK_GRID[int(config.split("-")[1])]
    cls = MLPClassifier if ctx.task == "classification" else MLPRegressor
    est = cls(hidden_layer_sizes=sizes, alpha=alpha, solver="adam", activation="relu",
              learning_rate_init=0.01, random_state=ctx.seed)
    classes = np.unique(got["y"]) if ctx.task == "classification" else None
    losses, kept = [], None
    best, count = None, 0
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        for _ in range(max_iter):
            if classes is not None:
                est.partial_fit(got["X_tr"], got["y_tr"], classes=classes)
                loss = float(log_loss(got["y_in"], est.predict_proba(got["X_in"]),
                                      labels=classes))
            else:
                est.partial_fit(got["X_tr"], got["y_tr"])
                loss = float(np.mean((est.predict(got["X_in"]) - got["y_in"]) ** 2))
            losses.append(loss)
            if np.isfinite(loss) and (best is None or best - loss > IMPROVEMENT):
                best, count = loss, 0
                kept = ([c.copy() for c in est.coefs_], [i.copy() for i in est.intercepts_])
            else:
                count += 1
            if count >= PATIENCE:
                break
    est.coefs_, est.intercepts_ = kept
    return est, losses


def net_hit(net, max_iter, losses=None):
    """Contract 3.2 for the network: the fit made `max_iter` passes and patience had not
    ended it. Below 30 passes patience cannot have ended it, so no loss is needed."""
    if net["passes"] != max_iter:
        return False
    if max_iter < PATIENCE:
        return True
    assert losses is not None, "the inner losses are needed for a cap of 30 or more"
    _, _, by_patience = stop_rule(losses, max_iter)
    return not by_patience


def hit_configs(recorder, max_iter, ctx=None):
    """The configurations, in table order, that `not_converged` must name: a logistic
    configuration of which some fit drew scikit-learn's `ConvergenceWarning` (fits with
    `max_iter` as their cap), and a network configuration of which some fit made
    `max_iter` passes without patience ending it."""
    hit = set()
    for f in recorder.logistic_fits(max_iter):
        if f["hit"] and linear_config(f["params"]) is not None:
            hit.add(linear_config(f["params"]))
    for net in recorder.network_fits():
        if net["raised"]:
            continue
        losses = None
        if max_iter >= PATIENCE and net["passes"] == max_iter:
            assert ctx is not None, "a context is needed to read the losses"
            got = ctx.identify(net)
            assert got is not None, "a network fit matches no fit of the run"
            losses = ctx.losses(net, got)
        if net_hit(net, max_iter, losses):
            hit.add(network_config(net["params"]))
    return [n for n in LINEAR_NAMES + NETWORK_NAMES if n in hit]


def random_ctx(frame, features, task, seed=0, groups=None, target="y"):
    """A `Ctx` for a run of the random scheme (or the grouped one with `groups`)."""
    from predictable_professor import stages

    classes = frame[target].to_numpy(dtype=object) if task == "classification" else None
    split = stages.split_random(len(frame), classes, seed, groups=groups)
    cands = [split["training"]] + [fold["training"] for fold in split["folds"]]
    return Ctx(frame, features, task, cands, split["holdout"], target=target, seed=seed), split


def time_ctx(frame, features, task, time_col="date", seed=0, target="y"):
    """A `Ctx` for a run under time order on a table already in time order."""
    from predictable_professor import stages

    keys, _ = stages.read_time(frame[time_col])
    split = stages.split_time(keys)
    order = np.argsort(np.asarray(keys), kind="stable")
    assert np.array_equal(order, np.arange(len(frame))), "the table is not in time order"
    cands = [split["training"]] + [fold["training"] for fold in split["folds"]]
    return Ctx(frame, features, task, cands, split["holdout"], target=target, seed=seed), split


# ------------------------------------------------------------------ tables

def xor_frame(per=75):
    """A noiseless XOR of two binary columns, each of the four points `per` times: no
    straight line can rank both positive points above both negative ones (their scores
    have the same sum), and a network can."""
    x1 = np.tile([0, 0, 1, 1], per)
    x2 = np.tile([0, 1, 0, 1], per)
    return pd.DataFrame({"x1": x1.astype(float), "x2": x2.astype(float),
                         "y": (x1 ^ x2).astype(int)})


def scaled_reg(n=300, seed=0, mean=1000.0, spread=250.0, n_noise=3):
    """A regression whose target has mean `mean` and spread `spread`: `f1` carries some
    signal, the rest noise; every target value distinct."""
    rng = np.random.default_rng(seed)
    f1 = rng.normal(size=n)
    frame = pd.DataFrame({"f1": f1})
    for k in range(n_noise):
        frame[f"z{k + 1}"] = rng.normal(size=n)
    frame["y"] = mean + spread * (0.6 * f1 + 0.8 * rng.normal(size=n))
    assert frame["y"].nunique() == n
    return frame


def trending_reg(n=300, seed=0, flat=0):
    """A daily regression under time order whose target rises with time (so a fold's
    training rows and the rest have very different means); the first `flat` rows hold
    one constant target. `date`, two noise columns."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    y = 500.0 + 10.0 * t + 20.0 * rng.normal(size=n)
    if flat:
        y[:flat] = 400.0
    return pd.DataFrame({"date": h.dates(n), "z1": rng.normal(size=n),
                         "z2": rng.normal(size=n), "y": y})


def separable_clf(n=300, seed=5):
    """Two classes with strong signal: a logistic regression with a large `C` needs many
    iterations, one with a small `C` few."""
    return h.clf_frame(n, seed=seed, signal=4.0)


def numbers_in(message):
    return c.numbers_in(str(message))


def out_files(out_dir):
    out_dir = Path(out_dir)
    return (h.load_json_strict(out_dir / "profile.json"),
            (out_dir / "predictions.csv").read_bytes())


# ------------------------------------------------------------------ shared runs

_SHARED = {}


def all_five_run():
    """One run of the session, shared by the files of the pass: every family named, as a
    frozenset (no order), under `profile="full"`, a cap of 1, on 120 rows of two classes,
    with the recorder on. `(frame, result, recorder)`. A cap of 1 keeps the network fits
    short; it also makes the logistic and network fits stop at the cap."""
    if "all_five" not in _SHARED:
        frame = h.clf_frame(120, seed=1301, n_noise=1)
        rec = Recorder()
        with rec.active():
            result = full(frame, models=frozenset(FAMILIES), max_iter=1, **SAID)
        _SHARED["all_five"] = (frame, result, rec)
    return _SHARED["all_five"]
