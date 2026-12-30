"""The `lasso` family (CP17; spec 4.1, D109), task T101: a penalty that leaves columns out. A
number target is read less its mean and over its spread; a class target by a logistic
regression with the same penalty. F64 is here."""
import warnings

import numpy as np
import pytest

import cp13_helpers as m
import cp17_helpers as t


def by_scikit_learn(frame, fit_rows, rows, task, **params):
    """The same fit made here, straight from scikit-learn."""
    from sklearn.linear_model import Lasso, LogisticRegression

    X, X_new = t.matrices(frame, fit_rows, rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task == t.CLF:
            model = LogisticRegression(l1_ratio=1.0, solver="saga", tol=0.001, max_iter=1000,
                                       random_state=0, **params)
            proba = model.fit(X, t.codes_of(frame)[fit_rows]).predict_proba(X_new)
            return proba if proba.shape[1] > 2 else proba[:, 1:]
        y = frame["y"].to_numpy(float)[fit_rows]
        mean, spread = y.mean(), y.std()
        model = Lasso(random_state=0, **params).fit(X, (y - mean) / spread)
        return (model.predict(X_new) * spread + mean)[:, None]


@pytest.mark.parametrize("task, classes, params", [
    (t.REG, None, {"alpha": 0.1}), (t.REG, None, {"alpha": 0.01}),
    (t.CLF, 2, {"C": 0.1}), (t.CLF, 3, {"C": 0.2})], ids=repr)
def test_the_scored_predictions_are_those_of_scikit_learns_own_fit(task, classes, params):
    frame = t.table(task, n=200, seed=2, classes=classes or 2)
    result = t.full(frame, models=["lasso"], params={"lasso": params})
    training, held = t.rows_of(frame, result)
    expected = by_scikit_learn(frame, training, held, task, **params)
    assert np.allclose(t.predicted(result), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("task", [t.CLF, t.REG])
def test_the_usual_settings_and_that_it_never_runs_unless_named(task):
    frame = t.table(task)
    result = t.full(frame, models=["lasso"])
    grid = [{"C": c} for c in t.LASSO_C] if task == t.CLF else [{"alpha": a} for a in t.LASSO_ALPHA]
    assert m.configs(result) == [f"lasso-{i}" for i in range(6)]
    for record, params in zip(m.models(result), grid):
        assert m.same_params(record["params"], params), record["params"]
        assert record["family"] == "lasso" and record["status"] == "fitted"
    assert t.input_of(result, "models") == ["lasso"]
    assert "lasso" not in m.families_in_table(t.full(frame))
    assert "lasso" in t.refused(frame, models=["lasso"])            # the fast profile has two


def test_it_stands_after_the_linear_family_in_the_fixed_order():
    result = t.full(t.table(), models=["svm", "tree", "lasso", "linear"], params={
        "svm": {"C": 1}, "lasso": {"C": 1}, "linear": {"C": 1}})
    assert m.configs(result) == ["linear-0", "lasso-0", "tree-0", "svm-0"]


@pytest.mark.parametrize("task", [t.CLF, t.REG])
def test_f64_a_column_it_leaves_out_moves_no_prediction(task):
    """With a strong penalty the two columns of noise get a weight of exactly 0: shuffling
    one changes nothing. Ridge, on the same call, gives each a little."""
    frame = t.table(task, n=300, seed=1)
    said = {t.CLF: {"C": 0.05}, t.REG: {"alpha": 0.15}}[task]
    result = t.full(frame, models=["lasso"], params={"lasso": said})
    falls = result.columns.set_index("name")["skill_fall"]
    assert abs(falls["z1"]) < 1e-12 and abs(falls["z2"]) < 1e-12, falls
    assert falls["x1"] > 0.05 and falls["x2"] > 0.02, falls
    ridge = t.full(frame, models=["linear"], params={"linear": {t.CLF: {"C": 0.05},
                                                                t.REG: {"alpha": 5}}[task]})
    assert max(abs(ridge.columns.set_index("name")["skill_fall"][["z1", "z2"]])) > 1e-9


def test_m120_what_alpha_means_does_not_depend_on_the_targets_unit():
    """The same table with its target in another unit and from another zero: the same settings
    lose the same, the same one is chosen, and the predictions are the same in that unit."""
    frame = t.table(t.REG, n=200, seed=5)
    other = frame.assign(y=frame["y"] * 1000 - 12345)
    a, b = (t.full(f, models=["lasso"]) for f in (frame, other))
    assert a.headline["model"] == b.headline["model"]
    assert a.headline["skill"] == pytest.approx(b.headline["skill"], rel=1e-7)
    assert np.allclose(t.predicted(a) * 1000 - 12345, t.predicted(b), rtol=1e-7)
    for x, y in zip(m.models(a), m.models(b)):
        assert np.allclose(np.multiply(x["fold_scores"], 1e6), y["fold_scores"], rtol=1e-6)


@pytest.mark.parametrize("task", [t.CLF, t.REG])
def test_m127_the_runs_cap_is_its_cap_and_a_fit_that_stops_at_it_is_named(task):
    frame = t.table(task, n=200, seed=3)
    frame["x3"] = frame["x1"] + 0.01 * frame["z1"]          # so the weights take their time
    said = {t.CLF: {"C": 10}, t.REG: {"alpha": 0.0001}}[task]
    result, fits = t.watched("lasso", task, frame, params={"lasso": said}, max_iter=2)
    assert {f["params"]["max_iter"] for f in fits} == {2}
    told = t.told(result, "not_converged")
    assert len(told) == 1 and "lasso-0" in told[0] and "2" in told[0] and "max_iter" in told[0], told
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # nor does Python hear of it
        t.full(frame, models=["lasso"], params={"lasso": said}, max_iter=2)
    assert t.told(t.full(frame, models=["lasso"], params={"lasso": said}, max_iter=100_000),
                  "not_converged") == []


def test_a_target_that_does_not_move_in_a_fit_is_predicted_as_it_is():
    """Under time order an early fold can hold one value of the target: its spread is read as
    1, and the prediction is that value."""
    frame = t.table(t.REG, n=240, seed=6)
    frame["day"] = np.arange(240)
    frame.loc[:29, "y"] = 7.0
    result = t.full(frame, models=["lasso"], params={"lasso": {"alpha": 0.01}}, time_col="day")
    assert m.models(result)[0]["status"] == "fitted"
    first = m.models(result)[0]["fold_scores"][0]
    assert first == pytest.approx(float(np.mean((frame["y"].to_numpy()[30:60] - 7.0) ** 2)))
