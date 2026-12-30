"""The `svm` family (CP17; spec 4.1, D109), task T101: scikit-learn's support vector machines,
on at most `max_rows` rows of a fit, a number target put on a spread of 1, and a class's
scores put between 0 and 1 in their own order. F65 and F66 are here."""
import warnings

import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import cp17_helpers as t
import mlp_helpers as h


def between_0_and_1(scores):
    """Spec 4.1: of two classes 1/2 (1 + d / (1 + |d|)); of more, each score's share of e^d."""
    if scores.ndim == 1:
        return (0.5 * (1 + scores / (1 + np.abs(scores))))[:, None]
    raised = np.exp(scores - scores.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)


def by_scikit_learn(frame, fit_rows, rows, task, **params):
    from sklearn.svm import SVC, SVR

    X, X_new = t.matrices(frame, fit_rows, rows)
    if task == t.CLF:
        model = SVC(**params).fit(X, t.codes_of(frame)[fit_rows])
        return between_0_and_1(model.decision_function(X_new))
    y = frame["y"].to_numpy(float)[fit_rows]
    model = SVR(**params).fit(X, (y - y.mean()) / y.std())
    return (model.predict(X_new) * y.std() + y.mean())[:, None]


@pytest.mark.parametrize("task, classes, params", [
    (t.CLF, 2, {}), (t.CLF, 2, {"kernel": "linear", "C": 0.3}),
    (t.CLF, 2, {"kernel": "poly", "degree": 2, "coef0": 1.0, "gamma": 0.4}),
    (t.CLF, 2, {"kernel": "sigmoid", "gamma": 0.05, "class_weight": "balanced"}),
    (t.CLF, 3, {"gamma": "auto"}), (t.CLF, 5, {"kernel": "poly", "C": 4.0}),
    (t.REG, None, {}), (t.REG, None, {"kernel": "linear", "epsilon": 0.0}),
    (t.REG, None, {"C": 10.0, "gamma": 0.1, "epsilon": 0.3})], ids=repr)
def test_f65_the_scored_predictions_are_those_of_scikit_learns_own_fit(task, classes, params):
    frame = t.curved(200) if task == t.REG else t.table(n=200, seed=2, classes=classes)
    result = t.full(frame, models=["svm"], params={"svm": params or {"C": 1}})
    training, held = t.rows_of(frame, result)
    expected = by_scikit_learn(frame, training, held, task, **params)
    assert np.allclose(t.predicted(result), expected, rtol=1e-9, atol=1e-12)
    if task == t.REG:
        assert 4500 < t.predicted(result).mean() < 6500


@pytest.mark.parametrize("task", [t.CLF, t.REG])
def test_the_usual_settings_and_that_it_never_runs_unless_named(task):
    frame = t.table(task)
    result = t.full(frame, models=["svm"])
    assert m.configs(result) == [f"svm-{i}" for i in range(6)]
    assert t.settings(result) == [{"C": c, "gamma": g} for c, g in t.SVM_GRID]
    assert all(r["status"] == "fitted" for r in m.models(result))
    assert t.input_of(result, "models") == ["svm"] and t.told(result, t.DRAWN) == []
    assert "svm" not in m.families_in_table(t.full(frame))
    assert "svm" in t.refused(frame, models=["linear", "svm"])      # the fast profile has two


def test_it_learns_what_a_straight_line_cannot():
    frame = t.curved(400)
    result = t.full(frame, models=["linear", "svm"], params={"linear": {"alpha": 1}, "svm": {"C": 10}})
    assert result.headline["model"] == "svm-0" and result.headline["skill"] > 0.6
    alone = t.full(frame, models=["linear"], params={"linear": {"alpha": 1}})
    assert alone.headline["skill"] < 0.2


# ------------------------------------------------------------ the rows of a fit

def _numbered(n, rare):
    """A table whose first column tells each row, `rare` of them of a rare class."""
    rng = np.random.default_rng(7)
    y = np.array(["often"] * n, dtype=object)
    y[rng.choice(n, rare, replace=False)] = "seldom"
    return pd.DataFrame({"at": rng.permutation(n) + 0.25 * rng.random(n), "z": rng.normal(size=n), "y": y})


@pytest.mark.parametrize("rare, of_the_rare", [(120, 25), (24, 10)])
def test_f66_a_fit_of_more_than_max_rows_uses_so_many_drawn_and_the_run_says_so(rare, of_the_rare):
    """480 rows, so 360 to train on. Each class keeps its share of 100, rounded down, and never
    fewer than ten: of 90 rare rows 25, of 18 ten."""
    frame = _numbered(480, rare)
    result, fits = t.watched("svm", t.CLF, frame, params={"svm": {"max_rows": 100}})
    training, _ = t.rows_of(frame, result)
    final = [f for f in fits if len(f["X"]) not in ()][-1]
    n_rare = int((frame["y"].to_numpy()[training] == "seldom").sum())
    kept_rare, kept_often = int((final["y"] == 1).sum()), int((final["y"] == 0).sum())
    assert kept_rare == max(100 * n_rare // 360, 10) == of_the_rare
    assert kept_often == 100 * (360 - n_rare) // 360
    for fit in fits[:-1]:                                   # each fold trains on 288 rows
        assert abs(int((fit["y"] == 1).sum()) - max(100 * rare * 0.6 // 288, 10)) <= 1
    # the rows are of the fit, in the order they were handed, and not its first ones
    whole, _ = t.matrices(frame, training, training)
    at = [int(np.flatnonzero(np.isclose(whole[:, 0], v, rtol=0, atol=1e-12))[0]) for v in final["X"][:, 0]]
    assert at == sorted(at) and len(set(at)) == len(at) and max(at) > 300
    told = t.told(result, t.DRAWN)
    assert len(told) == 1 and m.holds_whole_number(told[0], 360), told
    assert m.holds_whole_number(told[0], len(final["X"])) and "max_rows" in told[0], told


def test_m122_m123_the_draw_is_random_from_the_seed_and_a_regressions_too():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"at": np.arange(400) + rng.random(400) / 2, "z": rng.normal(size=400)})
    frame["y"] = 50 + 0.1 * frame["at"] + 8 * rng.normal(size=400)
    drawn = {}
    for seed in (0, 0, 1):
        result, fits = t.watched("svm", t.REG, frame, params={"svm": {"max_rows": 100}}, seed=seed)
        assert {len(f["X"]) for f in fits} == {100}
        drawn.setdefault(seed, []).append((fits[-1]["X"][:, 0].tolist(), t.predicted(result).tolist()))
        assert len(t.told(result, t.DRAWN)) == 1
    assert drawn[0][0] == drawn[0][1] and drawn[0][0] != drawn[1][0]
    column = np.asarray(drawn[0][0][0])
    assert (np.diff(column) > 0).all() and column.max() > 1.0           # not the first hundred


def test_exactly_max_rows_are_all_used_and_nothing_is_said():
    frame = t.table(n=200)
    result, fits = t.watched("svm", t.CLF, frame, params={"svm": {"max_rows": 150}})
    assert {len(f["X"]) for f in fits} == {120, 150} and t.told(result, t.DRAWN) == []


@pytest.mark.parametrize("task", [t.CLF, t.REG])
def test_the_same_at_any_number_of_cores(task):
    frame = t.table(task, n=260, seed=4)
    said = {"svm": {"C": [1, 10], "max_rows": [100, 5000], "gamma": [0.1, "scale"]}}
    one, four = (t.full(frame, models=["svm"], params=said, n_jobs=n) for n in (1, 4))
    a, b = one.to_dict(), four.to_dict()
    for doc in (a, b):
        doc["meta"].pop("timing"), doc["meta"].pop("n_jobs")
    assert a == b
    assert np.array_equal(t.predicted(one), t.predicted(four))


# ------------------------------------------------------------ what the scores become

def test_m124_rows_the_machine_tells_apart_are_never_tied():
    """Two classes a hair apart and spread wide: the scores run into the thousands. A
    logistic would make them 0 and 1; on the tool's scale each row keeps its own."""
    x = np.concatenate([np.linspace(-9, -0.01, 150), np.linspace(0.01, 9, 150)])
    frame = pd.DataFrame({"x": x, "y": np.where(x > 0, "up", "down")})
    result = t.full(frame, models=["svm"], params={"svm": {"kernel": "linear", "C": 1e6}},
                    roles={"x": "feature"})
    table = result.predictions.sort_values("row")
    assert table["y_pred"].nunique() == len(table) and table["y_pred"].is_monotonic_increasing
    assert table["y_pred"].min() < 0.01 and table["y_pred"].max() > 0.99
    assert ((table["y_pred"] > 0) & (table["y_pred"] < 1)).all()


def test_the_classes_of_more_than_two_add_up_to_1():
    result = t.full(t.table(n=240, classes=4), models=["svm"], params={"svm": {"C": 1}})
    shares = t.predicted(result)
    assert shares.shape[1] == 4 and np.allclose(shares.sum(axis=1), 1) and (shares > 0).all()
    assert result.headline["skill"] > 0.3


def test_m121_the_target_is_put_on_the_spread_of_the_rows_of_each_fit():
    """Under time order the target rises, so an early fold's rows have another mean and spread
    than the table's: every fit is handed a target of mean 0 and spread 1."""
    frame = m.trending_reg(240, seed=8)
    result, fits = t.watched("svm", t.REG, frame, params={"svm": {"C": 1}}, time_col="date")
    assert len(fits) == 6 and m.models(result)[0]["status"] == "fitted"
    for fit in fits:
        assert abs(fit["y"].mean()) < 1e-9 and fit["y"].std() == pytest.approx(1)
    a, b = (t.full(f, models=["svm"], params={"svm": {"C": 3}}, time_col="date")
            for f in (frame, frame.assign(y=frame["y"] * 100 + 7)))
    # the same but for where libsvm's search stops, a thousandth of a spread
    assert np.allclose(t.predicted(a) * 100 + 7, t.predicted(b), rtol=0, atol=0.3 * frame["y"].std())


def test_a_machine_that_needs_no_row_predicts_one_value():
    """No error is larger than an epsilon of a hundred spreads, so no row is held on to."""
    frame = t.table(t.REG, n=160)
    result = t.full(frame, models=["svm"], params={"svm": {"epsilon": 100}})
    training, _ = t.rows_of(frame, result)
    target = frame["y"].to_numpy()[training]
    assert np.ptp(t.predicted(result)) < 1e-9
    assert target.min() < t.predicted(result)[0, 0] < target.max()


# ------------------------------------------------------------ its caps

def test_its_own_cap_is_the_callers_and_a_fit_that_stops_at_it_is_named():
    frame = t.table(n=200, seed=9)
    result, fits = t.watched("svm", t.CLF, frame, params={"svm": {"C": 10, "max_iter": [3, None]}})
    assert {f["params"]["max_iter"] for f in fits} == {3, -1}
    told = t.told(result, "not_converged")
    assert len(told) == 1 and "svm-0" in told[0] and "svm-1" not in told[0], told
    assert "max_iter" in told[0] and "svm" in told[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t.full(frame, models=["svm"], params={"svm": {"max_iter": 3}})


def test_the_runs_cap_is_not_the_machines():
    result, fits = t.watched("svm", t.CLF, t.table(n=160), params={"svm": {"C": 1}}, max_iter=1)
    assert {f["params"]["max_iter"] for f in fits} == {10_000_000}, "libsvm's own"
    assert t.told(result, "not_converged") == []
    assert h.plain(result.to_dict()["input"]["max_iter"]) == 1


def test_a_fit_that_could_never_end_ends_at_ten_million_steps_and_is_named():
    """No sum of 64-bit numbers comes within 1e-300 of what it should be, so without a limit
    this fit looks for its last step for ever."""
    result, _ = t.watched("svm", t.CLF, t.table(n=100, seed=3), params={"svm": {"tol": 1e-300}},
                          folds=2)
    told = t.told(result, "not_converged")
    assert len(told) == 1 and "svm-0" in told[0] and "max_iter" in told[0], told
    assert np.isfinite(result.headline["skill"])
