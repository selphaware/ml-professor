"""The argument `params` of `profile()` (CP17; spec 2.8, D108, D110), task T99.

A family's parameters are one value, several, or a range; every combination runs. A `params`
that cannot be meant is an `InputError` before anything is loaded, and one that only the task
decides is an `InputError` as soon as the task is known. F58, F60 and F67 are here.
"""
import inspect
from decimal import ROUND_UP, Context, localcontext
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import cp17_helpers as t
import mlp_helpers as h

NAN, INF = float("nan"), float("inf")


# ------------------------------------------------------------ what cannot be meant

NOT_A_MAPPING = ["linear.C=1", ["linear"], 5, True, [("linear", {})]]
NOT_A_FAMILY = ["trees", "Linear", "svc", "ridge", "", 1, None, ("linear",)]
NOT_THE_FAMILYS = [3, None, "C", ["C"], [("C", 1)]]


@pytest.mark.parametrize("params", NOT_A_MAPPING + [{f: {}} for f in NOT_A_FAMILY]
                         + [{"linear": v} for v in NOT_THE_FAMILYS], ids=repr)
def test_a_params_of_another_form_is_refused_before_anything_is_loaded(params):
    assert "params" in t.refused(t.twice_unreadable(), params=params)


@pytest.mark.parametrize("params, holds", [
    ({"linear": {"c": 1}}, "C"), ({"linear": {"penalty": "l2"}}, "l1_ratio"),
    ({"tree": {"depth": 2}}, "max_depth"), ({"tree": {1: 2}}, "max_depth"),
    ({"linear": {"max_iter": 5}}, "tol"), ({"tree": {"random_state": 1}}, "max_depth")])
def test_a_parameter_the_family_does_not_have_is_named_with_those_it_has(params, holds):
    message = t.refused(t.twice_unreadable(), params=params)
    family, asked = next(iter(params)), next(iter(next(iter(params.values()))))
    assert family in message and str(asked) in message and holds in message, message


@pytest.mark.parametrize("models, params, named", [
    (["linear"], {"tree": {"max_depth": 2}}, "tree"), (["linear"], {"tree": {}}, "tree"),
    (None, {"svm": {"C": 1}}, "svm"), (None, {"network": {}}, "network"),
    (["svm"], {"svm": {"C": 1}, "lasso": {}}, "lasso")])
def test_f67_setting_a_family_that_does_not_run_stops_the_call(models, params, named):
    message = t.refused(t.twice_unreadable(), models=models, params=params, profile="full")
    assert named in message and "models" in message, message


REFUSED = {
    ("linear", t.CLF): {"C": [0, -1, "x", True, None, NAN, INF, [], {}, (1, "x")],
                        "solver": ["Lbfgs", "cholesky", 1, None], "l1_ratio": [-0.1, 1.1, None],
                        "class_weight": ["equal", 1], "fit_intercept": [0, "yes", None]},
    ("linear", t.REG): {"alpha": [-0.1, "1", None, True], "solver": ["lbfgs2", "newton-cg"]},
    ("lasso", t.CLF): {"C": [0], "solver": ["lbfgs"]},
    ("lasso", t.REG): {"alpha": [-1], "selection": ["best"], "positive": [1]},
    ("tree", t.REG): {"max_depth": [0, 1.5, "2", True, -1], "min_samples_leaf": [0, 1.0, 1.5],
                      "max_features": [0, 1.5, "all", 0.0], "min_samples_split": [1, 1.5, 0.0],
                      "min_weight_fraction_leaf": [0.6, -0.1], "criterion": ["gini"]},
    ("forest", t.CLF): {"n_estimators": [0, 2.5, None], "max_samples": [0, 1.5],
                        "class_weight": ["none"], "bootstrap": [1]},
    ("boosting", t.REG): {"learning_rate": [0, "auto"], "max_iter": [0], "max_bins": [1, 256],
                          "loss": ["huber"], "quantile": [0, 1, 1.5], "max_features": [3],
                          "early_stopping": ["auto", 1], "min_samples_leaf": [0, 0.5]},
    ("svm", t.CLF): {"kernel": ["precomputed", "gaussian", None], "gamma": [0, -1, "one"],
                     "degree": [0, 2.5], "max_rows": [99, 0, None, 150.5], "max_iter": [0, -1],
                     "tol": [0]},
    ("svm", t.REG): {"epsilon": [-0.1, None], "coef0": [NAN, "0"]},
    ("network", t.CLF): {"hidden_layer_sizes": [0, "8y4", "x", None, [[]], [(8, 0)], [2.5],
                                                [(1,) * 11], ""],
                         "activation": ["Relu"], "solver": ["lbfgs"], "momentum": [1.1],
                         "validation_fraction": [0, 1], "batch_size": [0, "all"]},
}


@pytest.mark.parametrize("family, task, name, value", [
    (family, task, name, value) for (family, task), given in REFUSED.items()
    for name, values in given.items() for value in values], ids=repr)
def test_a_value_the_parameter_does_not_take_is_refused_before_anything_is_loaded(
        family, task, name, value):
    message = t.refused(t.twice_unreadable(), models=[family], params={family: {name: value}},
                        task=task, profile="full")
    assert family in message and name in message, message


def test_one_wrong_value_among_right_ones_is_refused():
    message = t.refused(t.twice_unreadable(), models=["tree"],
                        params={"tree": {"max_depth": [1, 2, 0, 3]}})
    assert "max_depth" in message and "0" in message


@pytest.mark.parametrize("said", [
    {"min": 1, "max": 3}, {"min": 1, "step": 1}, {"max": 3, "step": 1}, {},
    {"min": 1, "max": 3, "step": 1, "times": 2}, {"min": 1, "max": 3, "by": 1},
    {"min": 3, "max": 1, "step": 1}, {"min": 1, "max": 3, "step": 0},
    {"min": 1, "max": 3, "step": -1}, {"min": 1, "max": 3, "times": 1},
    {"min": 1, "max": 3, "times": 0.5}, {"min": 0, "max": 3, "times": 2},
    {"min": "1", "max": 3, "step": 1}, {"min": 1, "max": INF, "step": 1},
    {"min": 1, "max": 3, "step": True}, {"min": None, "max": 3, "step": 1},
    {"min": 0, "max": 1, "step": 0.0001}], ids=repr)
def test_a_range_that_cannot_be_meant_is_refused(said):
    message = t.refused(t.twice_unreadable(), models=["linear"], task=t.REG,
                        params={"linear": {"alpha": said}})
    assert "alpha" in message, message


@pytest.mark.parametrize("family, name", [("svm", "kernel"), ("network", "hidden_layer_sizes"),
                                          ("network", "shuffle"), ("linear", "solver")])
def test_a_parameter_of_words_has_no_range(family, name):
    message = t.refused(t.twice_unreadable(), models=[family], task=t.CLF, profile="full",
                        params={family: {name: {"min": 1, "max": 3, "step": 1}}})
    assert name in message and "range" in message, message


def test_a_range_whose_values_the_parameter_does_not_take_is_refused():
    for said in ({"min": 0, "max": 2, "step": 1}, {"min": 1, "max": 2, "step": 0.5}):
        assert "max_depth" in t.refused(t.twice_unreadable(), models=["tree"],
                                        params={"tree": {"max_depth": said}})


PLACES = [("tree", t.CLF, "max_depth"), ("tree", t.REG, "max_features"), ("linear", t.REG, "alpha"),
          ("linear", t.CLF, "class_weight"), ("svm", t.CLF, "kernel"), ("svm", t.CLF, "gamma"),
          ("svm", t.REG, "coef0"), ("network", t.CLF, "hidden_layer_sizes"),
          ("network", t.REG, "shuffle")]


@pytest.mark.parametrize("said", t.ODD)
def test_whatever_a_value_is_no_error_is_without_a_name(said):
    """It is refused by name, or the call goes on and ends at the table it cannot read."""
    from predictable_professor import errors

    for family, task, name in PLACES:
        err = m.raised(t.twice_unreadable(), models=[family], task=task, profile="full",
                       params={family: {name: t.ODD[said]}}, **t.SAID)
        if not isinstance(err, errors.DuplicateColumnsError):
            m.assert_input_error(err)
            assert name in str(err), (family, name, str(err)[:200])


@pytest.mark.parametrize("said", [
    t.HUGE, -t.HUGE, Fraction(t.HUGE), [1, t.HUGE], (1, t.HUGE), {"min": 1, "max": t.HUGE, "step": t.HUGE - 1},
    {"min": -t.HUGE, "max": 1, "step": t.HUGE}, {"min": 1, "max": 3, "times": t.HUGE}],
    ids=["one", "below", "fraction", "list", "tuple", "max", "min", "times"])
def test_a_number_beyond_a_float_is_no_finite_number(said):
    for family, task, name in PLACES:
        if name not in ("class_weight", "kernel", "shuffle"):
            assert name in t.refused(t.twice_unreadable(), models=[family], task=task, profile="full",
                                     params={family: {name: said}})


def test_at_most_two_hundred_values_and_a_thousand_settings():
    """Exactly so many are taken: that call goes on, and ends at the table it cannot read."""
    from predictable_professor import errors

    def stops(**tree):
        return m.raised(t.twice_unreadable(), models=["tree"], params={"tree": tree}, **t.SAID)
    assert isinstance(stops(max_depth=list(range(1, 201)), min_samples_leaf=[1, 2, 3, 4, 5]),
                      errors.DuplicateColumnsError)
    m.assert_input_error(stops(max_depth=list(range(1, 202))))
    m.assert_input_error(stops(max_depth={"min": 1, "max": 201, "step": 1}))
    m.assert_input_error(stops(max_depth=list(range(1, 201)), min_samples_leaf=[1, 2, 3, 4, 5, 6]))


# ------------------------------------------------------------ what only the task decides

def test_a_parameter_of_the_other_task_stops_the_run_once_the_task_is_known():
    from predictable_professor import errors

    frame = t.table(t.CLF)
    message = t.refused(frame, models=["linear"], params={"linear": {"alpha": 1}})
    assert "alpha" in message and "classification" in message and "C" in message, message
    assert "C" in t.refused(t.table(t.REG), models=["linear"], params={"linear": {"C": 1}})
    # an error of the steps before the task comes first
    err = m.raised(frame, target="nope", models=["linear"], params={"linear": {"alpha": 1}},
                   **t.SAID)
    assert isinstance(err, errors.ColumnNotFoundError)
    # and one the task cannot be asked about does not
    err = m.raised(t.twice_unreadable(), models=["linear"], params={"linear": {"alpha": 1, "C": 1}},
                   **t.SAID)
    m.assert_input_error(err)


def test_a_declared_task_refuses_before_anything_is_loaded():
    message = t.refused(t.twice_unreadable(), models=["linear"], task=t.CLF,
                        params={"linear": {"alpha": 1}})
    assert "alpha" in message


# ------------------------------------------------------------ what runs

def test_f58_every_combination_runs_and_nothing_else():
    result = t.run(t.table(), models=["linear", "tree"], params={
        "tree": {"min_samples_leaf": [2, 9], "max_depth": [1, 2, None]}, "linear": {"C": [3, 0.5]}})
    assert m.configs(result) == ["linear-0", "linear-1"] + [f"tree-{i}" for i in range(6)]
    assert t.settings(result, "linear") == [{"C": 3.0}, {"C": 0.5}]
    # the first parameter in the fixed order changes slowest, whatever order was passed
    assert t.settings(result, "tree") == [{"max_depth": d, "min_samples_leaf": leaf}
                                          for d in (1, 2, None) for leaf in (2, 9)]
    assert result.to_dict()["cv"]["n_configurations"] == 8


def test_a_family_nothing_is_said_of_runs_its_usual_settings():
    frame = t.table()
    plain = t.full(frame, models=["linear", "tree"])
    said = t.full(frame, models=["linear", "tree"], params={"tree": {"max_depth": 2}, "linear": {}})
    assert t.settings(said, "linear") == t.settings(plain, "linear") == [{"C": c} for c in m.LINEAR_C]
    assert t.settings(said, "tree") == [{"max_depth": 2}]


@pytest.mark.parametrize("params", [None, {}, {"linear": {}}, {"tree": {}, "linear": {}}], ids=repr)
def test_nothing_said_is_the_call_as_it_was(params):
    frame = t.table()
    plain, said = t.run(frame), t.run(frame, params=params, folds=5)
    m.assert_same_run(plain, said)
    assert t.input_of(said, "params") == {} and t.input_of(said, "folds") == 5


def test_the_usual_setting_said_is_the_same_run_but_for_what_input_says():
    frame = t.table()
    plain, said = t.run(frame), t.run(frame, params={"linear": {"C": 1}})
    a, b = plain.to_dict(), said.to_dict()
    assert b["input"].pop("params") == {"linear": {"C": [1.0]}} and a["input"].pop("params") == {}
    for doc in (a, b):
        doc["meta"].pop("timing")
    assert a == b
    assert np.array_equal(t.predicted(plain), t.predicted(said))


RANGES = [
    ({"min": 0.1, "max": 0.5, "step": 0.1}, [0.1, 0.2, 0.3, 0.4, 0.5]),
    ({"min": 0.1, "max": 0.45, "step": 0.1}, [0.1, 0.2, 0.3, 0.4]),
    ({"min": 0, "max": 0.3, "step": 0.15}, [0.0, 0.15, 0.3]),
    ({"min": 0.001, "max": 1, "times": 10}, [0.001, 0.01, 0.1, 1.0]),
    ({"min": 0.001, "max": 0.02, "times": 2}, [0.001, 0.002, 0.004, 0.008, 0.016]),
    ({"min": 0.25, "max": 0.25, "step": 5}, [0.25]),
    ({"min": 1e-05, "max": 3e-05, "step": 1e-05}, [1e-05, 2e-05, 3e-05]),
]


@pytest.mark.parametrize("said, values", RANGES, ids=repr)
def test_f60_a_range_holds_its_ends_and_exact_decimals(said, values):
    result = t.run(t.table(t.REG), models=["tree"], params={"tree": {"ccp_alpha": said}})
    assert t.input_of(result, "params") == {"tree": {"ccp_alpha": values}}
    assert [s["ccp_alpha"] for s in t.settings(result)] == values


@pytest.mark.parametrize("said, values", [
    ({"min": 0.1234, "max": 0.1236, "step": 0.0001}, [0.1234, 0.1235, 0.1236]),
    ({"min": 0.001234, "max": 0.1234, "times": 10}, [0.001234, 0.01234, 0.1234])], ids=repr)
def test_a_ranges_values_do_not_follow_the_callers_own_decimals(said, values):
    """A program may have set Python's `decimal` to two digits, for reasons of its own."""
    with localcontext(Context(prec=2, rounding=ROUND_UP)):
        result = t.run(t.table(t.REG), models=["tree"], params={"tree": {"ccp_alpha": said}})
    assert [s["ccp_alpha"] for s in t.settings(result)] == values


def test_a_range_of_whole_numbers_is_whole_numbers():
    result = t.run(t.table(), models=["tree"], params={"tree": {
        "max_depth": {"min": 1, "max": 6, "step": 2}, "min_samples_leaf": {"min": 3, "max": 27, "times": 3}}})
    said = t.input_of(result, "params")["tree"]
    assert said == {"max_depth": [1, 3, 5], "min_samples_leaf": [3, 9, 27]}
    assert all(type(v) is int for values in said.values() for v in values)


@pytest.mark.parametrize("said, values", [
    ({"min": 2, "max": 187702574318686, "times": 623},
     [2, 1246, 776258, 483608734, 301288241282, 187702574318686]),
    ({"min": 100000, "max": 999999999999999, "times": 100000}, [100000, 10000000000])], ids=repr)
def test_a_product_of_whole_numbers_is_exact(said, values):
    result = t.run(t.table(), models=["tree"], params={"tree": {"max_depth": said}})
    assert [s["max_depth"] for s in t.settings(result)] == values


def test_a_count_and_a_share_are_told_apart():
    """1 row and all of a share, 20 and 0.2: a whole number is a count and stays one."""
    result = t.run(t.table(), models=["tree"], params={"tree": {
        "min_samples_leaf": [1, 0.2, 20], "max_features": [1, 1.0]}})
    assert [(repr(s["min_samples_leaf"]), repr(s["max_features"])) for s in t.settings(result)] == [
        (a, b) for a in ("1", "0.2", "20") for b in ("1", "1.0")]


@pytest.mark.parametrize("given, runs", [
    (7, [7]), ((3, 5), [3, 5]), (range(2, 5), [2, 3, 4]), (np.array([4, 6]), [4, 6]),
    (np.int64(9), [9]), ([2.0, np.int32(3)], [2, 3]), ([5, None, 5, 5.0, None], [5, None])], ids=repr)
def test_the_ways_to_give_values_and_each_runs_once(given, runs):
    result = t.run(t.table(), models=["tree"], params={"tree": {"max_depth": given}})
    ran = [s["max_depth"] for s in t.settings(result)]
    assert ran == runs and all(v is None or type(v) is int for v in ran)


def test_input_params_is_in_the_fixed_order_and_in_the_file(tmp_path):
    out = tmp_path / "out"
    result = t.full(t.table(), models=["network", "svm", "lasso"], max_iter=30, out_dir=out, params={
        "network": {"alpha": 1, "hidden_layer_sizes": ["6x3", 5, (4,)]}, "svm": {"gamma": "auto", "C": 2},
        "lasso": {}})
    said = result.to_dict()["input"]["params"]
    assert list(said) == ["svm", "network"]
    assert list(said["svm"]) == ["C", "gamma"]
    assert list(said["network"]) == ["hidden_layer_sizes", "alpha"]
    assert h.plain(said) == {"svm": {"C": [2.0], "gamma": ["auto"]},
                             "network": {"hidden_layer_sizes": [[6, 3], [5], [4]], "alpha": [1.0]}}
    on_disk = h.load_json_strict(out / "profile.json")
    assert on_disk["input"]["params"] == h.plain(said)
    assert [r["params"]["hidden_layer_sizes"] for r in on_disk["models"]
            if r["family"] == "network"] == [[6, 3], [5], [4]]
    m.assert_files_match(result, out)


def test_the_callers_own_mapping_is_left_as_it_was():
    params = {"tree": {"max_depth": [2, 2, 1], "min_samples_leaf": {"min": 1, "max": 3, "step": 1}}}
    before = repr(params)
    t.run(t.table(), models=["tree"], params=params)
    assert repr(params) == before


def test_under_the_seam_its_families_run_and_params_is_still_read():
    log = h.Log()
    result = t.run(t.table(), families=[h.family("rec", log)], params={"tree": {"max_depth": 2}})
    assert m.configs(result) == ["rec-0"]
    err = m.raised(t.table(), families=[h.family("rec", h.Log())], params={"tree": {"max_depth": 0}},
                   **t.SAID)
    m.assert_input_error(err)


def test_the_signature_is_exactly_the_sixteen_parameters():
    import predictable_professor

    params = inspect.signature(predictable_professor.profile).parameters
    assert [(name, p.default) for name, p in params.items()] == [
        (name, inspect.Parameter.empty if name in ("data", "target") else default)
        for name, default in t.SIGNATURE]


def test_input_gains_two_keys_and_nothing_else():
    d = t.run(t.table()).to_dict()
    assert set(d["input"]) == {
        "source", "kind", "target", "time_col", "task", "gap", "n_rows", "n_columns",
        "duplicate_rows", "duplicates", "group_col", "roles", "models", "max_iter", "folds", "params"}
    assert d["meta"]["schema_version"] == 1 and d["limitations"] == h.LIMITATIONS


def test_a_table_with_three_classes_takes_a_classifications_parameters():
    result = t.run(t.table(classes=3, n=180), models=["linear"], params={"linear": {"C": [0.1, 1]}})
    assert t.settings(result) == [{"C": 0.1}, {"C": 1.0}]
    assert result.headline["metric"] == "roc_auc_ovr"
    assert isinstance(result.models, pd.DataFrame)
