"""What a caller sets for a family is what its fits are made with, and the folds choose among
the settings (CP17; spec 2.8, 4.1, steps 9 and 10), task T99. F59 and F63 are here."""
import numpy as np
import pytest

import cp13_helpers as m
import cp17_helpers as t
import mlp_helpers as h

# Every parameter of each family but the network's three of the loop and the svm's two of the
# tool, each at a value that is not its default and that goes with the others.
_GROWN = {"max_depth": 5, "min_samples_leaf": 3, "max_features": 2, "min_samples_split": 7,
          "max_leaf_nodes": 9, "min_weight_fraction_leaf": 0.01, "min_impurity_decrease": 1e-05,
          "ccp_alpha": 1e-06}
_BOOSTED = {"learning_rate": 0.3, "max_iter": 7, "max_leaf_nodes": 5, "max_depth": 3,
            "min_samples_leaf": 11, "l2_regularization": 0.5, "max_features": 0.5, "max_bins": 32,
            "interaction_cst": "pairwise", "early_stopping": True, "validation_fraction": 0.2,
            "n_iter_no_change": 3, "tol": 1e-05}
_SVM = {"C": 2.5, "kernel": "poly", "gamma": 0.2, "degree": 2, "coef0": 1.5, "tol": 0.01,
        "shrinking": False}
_NET = {"hidden_layer_sizes": (7, 3), "alpha": 0.02, "learning_rate_init": 0.02,
        "activation": "tanh", "solver": "sgd", "batch_size": 16, "shuffle": False, "beta_1": 0.8,
        "beta_2": 0.9, "epsilon": 1e-07, "learning_rate": "invscaling", "power_t": 0.3,
        "momentum": 0.7, "nesterovs_momentum": False}
SET = {
    ("linear", t.CLF): {"C": 0.7, "l1_ratio": 0.0, "solver": "liblinear", "class_weight": "balanced",
                        "fit_intercept": True, "tol": 0.002, "intercept_scaling": 3.0, "dual": True},
    ("linear", t.REG): {"alpha": 2.5, "solver": "lbfgs", "fit_intercept": False, "positive": True,
                        "tol": 0.002},
    ("lasso", t.CLF): {"C": 0.7, "class_weight": "balanced", "solver": "liblinear",
                       "fit_intercept": False, "tol": 0.002, "intercept_scaling": 3.0},
    ("lasso", t.REG): {"alpha": 0.02, "positive": True, "fit_intercept": False,
                       "selection": "random", "tol": 0.002},
    ("tree", t.CLF): {**_GROWN, "criterion": "entropy", "splitter": "random", "class_weight": "balanced"},
    ("tree", t.REG): {**_GROWN, "criterion": "absolute_error", "splitter": "random"},
    ("forest", t.CLF): {**_GROWN, "n_estimators": 6, "bootstrap": True, "max_samples": 0.8,
                        "criterion": "log_loss", "class_weight": "balanced_subsample"},
    ("forest", t.REG): {**_GROWN, "n_estimators": 6, "max_samples": 40, "criterion": "poisson"},
    ("boosting", t.CLF): {**_BOOSTED, "class_weight": "balanced"},
    ("boosting", t.REG): {**_BOOSTED, "loss": "quantile", "quantile": 0.4},
    ("svm", t.CLF): {**_SVM, "class_weight": "balanced"}, ("svm", t.REG): {**_SVM, "epsilon": 0.05},
    ("network", t.CLF): _NET, ("network", t.REG): _NET,
}
# What the tool makes a fit with where nothing is said (spec 4.1), beside scikit-learn's own.
TOOLS = {"linear": {t.CLF: {"C": 1.0, "max_iter": 1000}, t.REG: {"alpha": 1.0}},
         "lasso": {t.CLF: {"C": 1.0, "l1_ratio": 1.0, "solver": "saga", "tol": 0.001, "max_iter": 1000},
                   t.REG: {"alpha": 0.01, "max_iter": 1000}},
         "tree": {t.CLF: {}, t.REG: {}},
         "forest": {t.CLF: {}, t.REG: {"max_features": t.THIRD}},
         "boosting": {t.CLF: {"early_stopping": False}, t.REG: {"early_stopping": False}},
         "svm": {t.CLF: {}, t.REG: {}},
         "network": {t.CLF: {"learning_rate_init": 0.01}, t.REG: {"learning_rate_init": 0.01}}}
OWN = {"random_state", "n_jobs", "verbose", "max_iter"}


@pytest.mark.parametrize("family, task", list(SET), ids=lambda v: str(v))
def test_f59_everything_set_reaches_every_fit_and_nothing_else_moves(family, task):
    chosen = SET[family, task]
    said = {k: list(v) if isinstance(v, tuple) else v for k, v in chosen.items()}
    if family == "network":
        said["hidden_layer_sizes"] = "7x3"
    result, fits = t.watched(family, task, t.table(task, n=130), params={family: said}, max_iter=25)
    records = m.models(result)
    assert len(records) == 1 and records[0]["status"] == "fitted", records
    assert set(records[0]["params"]) == set(chosen)
    assert len(fits) >= 6                                   # five folds and the final fit
    from sklearn.base import clone
    expected = {**clone(fits[0]["estimator"]).__class__().get_params(), **TOOLS[family][task], **chosen}
    for fit in fits:
        for name, value in fit["params"].items():
            if name in OWN and name not in chosen:
                continue
            wanted = expected[name]
            same = tuple(np.atleast_1d(value)) == tuple(np.atleast_1d(wanted)) \
                if isinstance(wanted, tuple) else value == wanted and type(value) is type(wanted)
            assert same, (family, name, value, wanted)


@pytest.mark.parametrize("family, task", list(SET), ids=lambda v: str(v))
def test_with_nothing_set_each_fit_is_made_as_it_always_was(family, task):
    """The first usual setting of each family is its default: said by an empty mapping, by
    nothing, or by one parameter at its default, the fits are the same."""
    frame = t.table(task, n=130)
    one = {"linear": {t.CLF: {"C": 1}, t.REG: {"alpha": 1}}, "lasso": {t.CLF: {"C": 1}, t.REG: {"alpha": 0.01}},
           "svm": {t.CLF: {"C": 1}, t.REG: {"C": 1}}}.get(family, {}).get(
        task, {"shuffle": True} if family == "network" else {"max_leaf_nodes": 31} if family == "boosting"
        else {"max_depth": None})
    _, fits = t.watched(family, task, frame, params={family: one}, max_iter=1000 if family != "network" else 20)
    from sklearn.base import clone
    expected = {**clone(fits[0]["estimator"]).__class__().get_params(), **TOOLS[family][task]}
    if family == "svm":                     # said as the word, or as the number it stands for
        X = fits[0]["X"]
        assert fits[0]["params"].pop("gamma") in ("scale", pytest.approx(1 / (X.shape[1] * X.var())))
    for name, value in fits[0]["params"].items():
        if name in OWN and name not in TOOLS[family][task]:
            continue
        assert value == expected[name], (family, name, value, expected[name])


def test_the_networks_loop_reads_its_three_parameters():
    """`n_iter_no_change` passes that gain less than `tol` end a fit, and
    `validation_fraction` of its rows are held back: a gain of a million is never made."""
    frame = t.table(n=160)
    _, fits = t.watched("network", t.CLF, frame, max_iter=50, params={"network": {
        "hidden_layer_sizes": 4, "n_iter_no_change": 3, "tol": 1e6, "validation_fraction": 0.4}})
    assert {f["passes"] for f in fits} == {4}               # the first counts, then three that do not
    training = 120
    assert {len(f["X"]) for f in fits} == {int(0.6 * 96), int(0.6 * training)}


def test_a_combination_scikit_learn_refuses_is_a_failed_configuration_and_the_rest_run():
    result = t.run(t.table(), models=["linear"], params={"linear": {
        "solver": ["lbfgs", "saga"], "l1_ratio": [0, 0.5]}})
    status = {(s["l1_ratio"], s["solver"]): r["status"] for s, r in
              zip(t.settings(result), m.models(result))}
    assert status == {(0.0, "lbfgs"): "fitted", (0.0, "saga"): "fitted",
                      (0.5, "lbfgs"): "failed", (0.5, "saga"): "fitted"}
    told = t.told(result, "model_failed")
    assert len(told) == 1 and m.configs(result)[2] in told[0], told


def test_when_no_setting_can_be_fitted_the_run_says_so():
    from predictable_professor import errors

    err = m.raised(t.table(), models=["linear"], params={"linear": {"solver": "lbfgs", "l1_ratio": 0.5}},
                   **t.SAID)
    assert isinstance(err, errors.AllModelsFailedError), err


@pytest.mark.parametrize("seed", range(4))
def test_f63_of_many_settings_the_folds_choose_never_the_holdout(seed):
    """Forty settings on noise: the chosen one has the best mean over the folds, the first of
    equals. The best of forty on the holdout is another one, nearly always."""
    rng = np.random.default_rng(seed)
    frame = t.table(n=220, seed=seed)
    frame["y"] = rng.integers(0, 2, len(frame))
    result = t.run(frame, models=["tree"], params={"tree": {
        "max_depth": {"min": 1, "max": 5, "step": 1}, "min_samples_leaf": {"min": 1, "max": 36, "step": 5}}})
    records = m.models(result)
    assert len(records) == 40
    best = max(r["cv_mean"] for r in records)
    assert result.headline["model"] == next(r["config"] for r in records if r["cv_mean"] == best)
    assert [r["config"] for r in records if r["chosen"]] == [result.headline["model"]]


def test_each_setting_is_scored_on_every_fold_and_only_the_chosen_one_after():
    frame = t.table(n=160)
    _, fits = t.watched("svm", t.CLF, frame, params={"svm": {"C": [0.5, 2], "gamma": ["scale", 0.1]}})
    rows = [len(f["X"]) for f in fits]
    assert len(rows) == 4 * 5 + 1 and rows.count(120) == 1
    assert h.auc_by_hand([0, 1], [0.1, 0.2]) == 1.0


def test_m130_a_line_with_no_penalty_is_the_least_squares_of_the_smallest_weights():
    """4.1.1: with `alpha` 0 a category's columns add up to the constant, so the weights are not
    determined by the rows. The predictions are those of the least squares, by hand, and a row
    with a level the fit has not seen gets one near the others, not 1e14 away."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        frame = t.table(t.REG, n=400, seed=seed)
        frame["town"] = np.array(["ash", "elm", "oak"])[rng.integers(0, 3, 400)]
        rare = rng.permutation(400)[:20]                # a level each: some only in the holdout
        frame.loc[rare, "town"] = [f"rare{i}" for i in range(20)]
        result = t.run(frame, models=["linear"], params={"linear": {"alpha": 0}})
        assert result.models["status"].tolist() == ["fitted"], result.models["error"].tolist()
        said = result.predictions
        held = said["row"].to_numpy()
        fitted = np.setdiff1d(np.arange(400), held)
        numbers = frame[["x1", "x2", "z1", "z2"]].to_numpy()
        levels = sorted(set(frame["town"].iloc[fitted]))
        matrix = np.column_stack([numbers] + [frame["town"] == name for name in levels])
        weights = np.linalg.lstsq(matrix[fitted], frame["y"].to_numpy()[fitted], rcond=None)[0]
        seen = frame["town"].iloc[held].isin(levels).to_numpy()
        assert seen.any() and not seen.all()
        np.testing.assert_allclose(said["y_pred"].to_numpy()[seen], (matrix[held] @ weights)[seen],
                                   rtol=0, atol=1e-6)
        assert (said["y_pred"] - frame["y"].mean()).abs().max() < 5 * frame["y"].std()


@pytest.mark.parametrize("said", [{"solver": "svd"}, {"solver": "lsqr"}, {"positive": True},
                                  {"fit_intercept": False}])
def test_a_line_with_no_penalty_whatever_else_is_set_of_it(said):
    """4.1.1: whatever the solver is; no weight below zero and no constant where asked for."""
    frame = t.table(t.REG, n=200, seed=9)
    numbers = frame[["x1", "x2", "z1", "z2"]].to_numpy()
    result = t.run(frame, models=["linear"], params={"linear": {"alpha": 0.0, **said}})
    pred = result.predictions
    held = pred["row"].to_numpy()
    fitted = np.setdiff1d(np.arange(200), held)
    mean, spread = numbers[fitted].mean(0), numbers[fitted].std(0)
    matrix, y = (numbers - mean) / spread, frame["y"].to_numpy()
    if said.get("positive"):
        from scipy.optimize import nnls

        base = y[fitted].mean()
        want = matrix[held] @ nnls(matrix[fitted], y[fitted] - base)[0] + base
    else:
        ones = [np.ones(200)] if said.get("fit_intercept", True) else []
        full = np.column_stack([matrix, *ones])
        want = full[held] @ np.linalg.lstsq(full[fitted], y[fitted], rcond=None)[0]
    np.testing.assert_allclose(pred["y_pred"], want, rtol=0, atol=1e-6)
