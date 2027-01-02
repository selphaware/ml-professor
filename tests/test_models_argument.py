"""CP13 contract sections 2.1, 2.2 and 5: the arguments `models` and `max_iter` of
`profile()` (D75, D92), task T90.

An invalid `models` or `max_iter` is an `InputError` before anything is loaded; the
families that run are those named, in the fixed order `linear`, `tree`, `forest`,
`boosting`, `network`, whatever order they were passed in; a name given twice is one
statement; `None` is the profile's default set; under the fast profile only `linear` and
`tree` may be named; the seam's families run whatever `models` holds; `input.models` and
`input.max_iter` are always present; the signature is the fourteen parameters. F50 and
F53 are here.
"""
import inspect

import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import mlp_helpers as h

SAID = m.SAID


def _table(n=200, seed=0):
    return h.clf_frame(n, seed=seed, n_noise=2)


def _duplicate_columns(n=150):
    """A table that would itself raise `duplicate_columns` on loading."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(size=(n, 3)), columns=["x1", "x1", "y"])


# ------------------------------------------------------------ invalid `models`

NOT_A_COLLECTION = {
    "text": "linear",
    "text_with_comma": "linear,tree",
    "bytes": b"linear",
    "number": 1,
    "true": True,
    "dict": {"linear": True},
    "generator": (name for name in ["linear"]),
    "range": range(1),
    "numpy_array": np.array(["linear"]),
    "series": pd.Series(["linear"]),
}

EMPTY = {"list": [], "tuple": (), "set": set(), "frozenset": frozenset()}

ITEM_NOT_TEXT = {
    "int": [1],
    "none": [None],
    "bytes": [b"linear"],
    "tuple": [("linear",)],
    "list": [["linear"]],
    "good_then_int": ["linear", 2],
}

NOT_A_NAME = {
    "Linear": ["Linear"],
    "LINEAR": ["LINEAR"],
    "Network": ["Network"],
    "leading_space": [" linear"],
    "trailing_space": ["linear "],
    "empty": [""],
    "two_in_one": ["linear,tree"],
    "neural": ["neural"],
    "mlp": ["mlp"],
    "ridge": ["ridge"],
    "logistic": ["logistic"],
    "trees": ["trees"],
    "good_then_unknown": ["linear", "nope"],
}


def _invalid_cases():
    cases = {}
    cases.update({f"type-{k}": v for k, v in NOT_A_COLLECTION.items()})
    cases.update({f"empty-{k}": v for k, v in EMPTY.items()})
    cases.update({f"item-{k}": v for k, v in ITEM_NOT_TEXT.items()})
    cases.update({f"name-{k}": v for k, v in NOT_A_NAME.items()})
    return cases


INVALID = _invalid_cases()


def _fresh(value):
    """A generator is used up by one call: make it again for each."""
    if inspect.isgenerator(value):
        return (name for name in ["linear"])
    return value


@pytest.mark.parametrize("case", list(INVALID))
@pytest.mark.parametrize("profile", ["fast", "full"])
def test_an_invalid_models_is_an_input_error(case, profile, tmp_path):
    """Section 2.1, each bullet, several values each; nothing is written."""
    out = tmp_path / "out"
    err = m.raised(_table(), models=_fresh(INVALID[case]), profile=profile, out_dir=out,
                   **SAID)
    m.assert_input_error(err)
    assert not out.exists(), "the output folder was created"


@pytest.mark.parametrize("case", list(INVALID))
def test_an_invalid_models_is_refused_before_anything_is_loaded(case):
    """A table that would itself raise on loading still gives the `InputError` of the
    argument (spec 2.1)."""
    err = m.raised(_duplicate_columns(), models=_fresh(INVALID[case]), **SAID)
    m.assert_input_error(err)


@pytest.mark.parametrize("name", ["forest", "boosting", "network"])
@pytest.mark.parametrize("container", [list, tuple, set, frozenset])
def test_a_family_the_fast_profile_does_not_have_is_an_input_error(name, container,
                                                                   tmp_path):
    """Section 2.1: under `profile="fast"` only `linear` and `tree` may be named; the
    message holds the name and the word `full`. Beside a valid name too."""
    out = tmp_path / "out"
    err = m.raised(_table(seed=1), models=container(["linear", name]), profile="fast",
                   out_dir=out, **SAID)
    m.assert_input_error(err)
    assert name in str(err) and "full" in str(err), str(err)
    assert not out.exists()


def test_f53_the_fast_profile_never_drops_a_family_in_silence(tmp_path):
    """F53: `network` under the fast profile stops the run, before loading, and writes
    nothing; it is never dropped while the run goes ahead without it."""
    for frame in (_table(seed=2), _duplicate_columns()):
        out = tmp_path / f"out{len(frame.columns)}"
        err = m.raised(frame, models=["linear", "network"], profile="fast", out_dir=out,
                       **SAID)
        m.assert_input_error(err)
        assert "network" in str(err) and "full" in str(err), str(err)
        assert h.files_in(out) == []


def test_before_loading_means_before_every_error_of_steps_1_to_5():
    """An invalid `models` beside a path that does not exist, a target that is no column,
    and both statements unsaid: the error is the argument's."""
    from predictable_professor import errors

    bad = ["linear", "nope"]
    err = m.raised("/nonexistent/folder/no_such_table.csv", models=bad, **SAID)
    m.assert_input_error(err)
    err = m.raised(_table(), target="nope", models=bad, **SAID)
    m.assert_input_error(err)
    assert not isinstance(err, errors.ColumnNotFoundError)
    err = m.raised(_table(), models=bad, time_col=None, group_col=None)
    m.assert_input_error(err)
    err = m.raised(_table(), models=["network"], profile="fast", time_col=None,
                   group_col=None)
    m.assert_input_error(err)


# ------------------------------------------------------------ invalid `max_iter`

BAD_MAX_ITER = {
    "zero": 0,
    "negative": -1,
    "float_whole": 1.0,
    "float": 1.5,
    "text": "100",
    "none": None,
    "true": True,
    "false": False,
    "numpy_float": np.float64(10.0),
    "numpy_bool": np.bool_(True),
    "numpy_zero": np.int64(0),
    "list": [10],
}


@pytest.mark.parametrize("case", list(BAD_MAX_ITER))
def test_an_invalid_max_iter_is_an_input_error(case, tmp_path):
    """Section 2.2: an `int` that is not a `bool`, or a numpy integer, of at least 1."""
    out = tmp_path / "out"
    err = m.raised(_table(), max_iter=BAD_MAX_ITER[case], out_dir=out, **SAID)
    m.assert_input_error(err)
    assert not out.exists()


@pytest.mark.parametrize("case", list(BAD_MAX_ITER))
def test_an_invalid_max_iter_is_refused_before_anything_is_loaded(case):
    err = m.raised(_duplicate_columns(), max_iter=BAD_MAX_ITER[case], **SAID)
    m.assert_input_error(err)


@pytest.mark.parametrize("value", [np.int64(5), np.int32(5), np.uint8(5), np.int16(5)],
                         ids=["int64", "int32", "uint8", "int16"])
def test_a_numpy_integer_is_a_valid_cap_and_is_written_as_a_whole_number(value, tmp_path):
    out = tmp_path / "out"
    result = m.run(_table(seed=3), max_iter=value, out_dir=out, **SAID)
    assert m.input_max_iter(result) == 5 and type(m.input_max_iter(result)) is int
    assert h.load_json_strict(out / "profile.json")["input"]["max_iter"] == 5


def test_a_large_cap_is_valid():
    result = m.run(_table(seed=4), max_iter=10 ** 9, **SAID)
    assert m.input_max_iter(result) == 10 ** 9


# ------------------------------------------------------------ the families that run

@pytest.mark.parametrize("passed", [
    ["tree", "linear"], ("tree", "linear"), {"tree", "linear"}, frozenset({"tree", "linear"}),
    ["linear", "tree"], ["linear", "tree", "linear", "tree"],
], ids=["list_reversed", "tuple_reversed", "set", "frozenset", "list", "repeated"])
def test_naming_the_fast_default_set_in_any_container_and_order_is_the_default_call(passed):
    """Section 2.1: the fixed order whatever order is passed; a repeated name is one
    statement; naming exactly the default set raises no warning, so the output is that
    of `models=None` but for `meta.timing`."""
    frame = _table(seed=5)
    plain = m.run(frame, **SAID)
    named = m.run(frame, models=passed, **SAID)
    m.assert_same_run(plain, named)
    assert m.input_models(named) == ["linear", "tree"]
    assert m.configs(named) == ["linear-0", "tree-0"]


def test_none_is_the_default_set_and_the_same_call_as_leaving_it_out():
    frame = _table(seed=6)
    left_out = m.run(frame, **SAID)
    none = m.run(frame, models=None, max_iter=1000, **SAID)
    m.assert_same_run(left_out, none)
    assert m.input_models(none) == ["linear", "tree"]
    assert m.input_max_iter(none) == 1000


def test_input_gains_two_keys_and_nothing_else():
    """Section 1: the two new keys of `input`; the schema version and the limitations are
    as they were."""
    result = m.run(_table(seed=7), **SAID)
    d = result.to_dict()
    # D59, D108, D111: the fifteenth pass adds `folds` and `params`.
    assert set(d["input"]) - {"folds", "params"} == {
        "source", "kind", "target", "time_col", "task", "gap", "n_rows", "n_columns",
        "duplicate_rows", "duplicates", "group_col", "roles", "models", "max_iter"}
    assert d["meta"]["schema_version"] == 1
    assert d["limitations"] == h.LIMITATIONS
    assert type(d["input"]["max_iter"]) is int and d["input"]["max_iter"] == 1000
    assert isinstance(d["input"]["models"], list)
    assert all(type(v) is str for v in d["input"]["models"])


def test_input_models_and_max_iter_are_in_the_file_too(tmp_path):
    out = tmp_path / "out"
    result = m.run(_table(seed=8), models=("tree",), max_iter=17, out_dir=out, **SAID)
    on_disk = h.load_json_strict(out / "profile.json")
    assert on_disk["input"]["models"] == ["tree"]
    assert on_disk["input"]["max_iter"] == 17
    m.assert_files_match(result, out)


def test_the_full_default_set_is_named_in_input_models(full_runs):
    """Section 5: with nothing passed, `input.models` is the default set under `full`."""
    for key in ("clf", "reg"):
        assert m.input_models(full_runs[key]) == m.DEFAULTS["full"]
        assert m.input_max_iter(full_runs[key]) == 1000


def test_naming_the_full_default_set_is_the_default_call(full_runs):
    """Section 2.1 under `full`: the default set named, in another order, gives the files
    of the call that passed nothing (the session's shared full run)."""
    frame = h.clf_frame(n=150, seed=11)
    named = m.full(frame, models=["boosting", "linear", "forest"], **SAID)
    m.assert_same_run(full_runs["clf"], named)
    assert m.of_code(named, m.LEFT_OUT) == []


@pytest.mark.parametrize("profile", ["fast", "full"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_f50_only_the_families_named_run_linear_alone(profile, task):
    """F50: `models=["linear"]` runs the linear family and nothing else."""
    frame = _table(seed=9) if task == "classification" else h.reg_frame(200, seed=9)
    result = m.run(frame, models=["linear"], profile=profile, **SAID)
    expected = m.expected_configs(["linear"], task, profile)
    assert m.configs(result) == [e[0] for e in expected]
    for record, (name, _, params) in zip(m.models(result), expected):
        assert record["family"] == "linear"
        assert m.same_params(record["params"], params), (name, record["params"])
    assert m.input_models(result) == ["linear"]
    assert result.to_dict()["cv"]["n_configurations"] == len(expected)
    assert result.headline["model"] in [e[0] for e in expected]
    m.assert_reconciles(result, ["linear"])


def test_f50_tree_alone_under_the_fast_profile():
    result = m.run(_table(seed=10), models=["tree"], **SAID)
    assert m.configs(result) == ["tree-0"]
    assert m.models(result)[0]["params"] == {}
    assert m.input_models(result) == ["tree"]
    assert result.to_dict()["cv"]["n_configurations"] == 1


@pytest.mark.parametrize("family", ["tree", "forest", "boosting", "network"])
def test_each_family_alone_under_the_full_profile(family):
    """Section 2.1: each of the five may be named alone under `full`; its configurations
    are those of spec 4.1, in grid order, and nothing else runs. `tree` under `full` is
    the single `tree-0`. (`linear` alone is in the F50 test above.)"""
    frame = h.clf_frame(120, seed=12, n_noise=1)
    result = m.full(frame, models=[family], max_iter=20, **SAID)
    expected = m.expected_configs([family], "classification", "full")
    assert m.configs(result) == [e[0] for e in expected]
    assert [r["family"] for r in m.models(result)] == [family] * len(expected)
    for record, (name, _, params) in zip(m.models(result), expected):
        assert m.same_params(record["params"], params), (name, record["params"])
    assert m.input_models(result) == [family]
    assert result.to_dict()["cv"]["n_configurations"] == len(expected)
    m.assert_reconciles(result, [family])


def test_all_five_under_the_full_profile():
    """Section 2.1: all five, passed as a frozenset: 25 configurations in the fixed order,
    the grids of spec 4.1; `tree` the single `tree-0`; boosting's own `max_iter` stays
    on its grid (100 or 300) whatever the cap; `input.models` the five in order and
    `input.max_iter` the cap."""
    _, result, _ = m.all_five_run()
    expected = m.expected_configs(m.FAMILIES, "classification", "full")
    assert len(expected) == 25
    assert m.configs(result) == [e[0] for e in expected]
    assert [r["family"] for r in m.models(result)] == [e[1] for e in expected]
    for record, (name, _, params) in zip(m.models(result), expected):
        assert m.same_params(record["params"], params), (name, record["params"])
    assert [r["params"]["max_iter"] for r in m.models(result) if r["family"] == "boosting"] \
        == [100, 300, 100, 300, 100, 300]
    assert m.input_models(result) == list(m.FAMILIES)
    assert m.input_max_iter(result) == 1
    d = result.to_dict()
    assert d["cv"]["n_configurations"] == 25
    for record in m.models(result):
        assert len(record["fold_scores"]) == 5, record["config"]
    m.assert_reconciles(result, m.FAMILIES)


def test_a_network_configuration_writes_its_params_as_the_contract_says():
    """Section 4: `params` holds exactly `hidden_layer_sizes`, a list of whole numbers, and
    `alpha`."""
    _, result, _ = m.all_five_run()
    nets = [r for r in m.models(result) if r["family"] == "network"]
    assert [r["config"] for r in nets] == m.NETWORK_NAMES
    for record, (sizes, alpha) in zip(nets, m.NETWORK_GRID):
        assert set(record["params"]) == {"hidden_layer_sizes", "alpha"}, record["params"]
        got = record["params"]["hidden_layer_sizes"]
        assert isinstance(got, list) and all(type(v) is int for v in got), got
        assert got == list(sizes)
        assert abs(record["params"]["alpha"] - alpha) <= 1e-15


def test_the_network_never_runs_unless_named(full_runs):
    """Section 1: no family is added to a default set."""
    for key in ("clf", "reg"):
        assert "network" not in {r["family"] for r in m.models(full_runs[key])}
        assert "tree" not in {r["family"] for r in m.models(full_runs[key])}
    fast = m.run(_table(seed=13), **SAID)
    assert {r["family"] for r in m.models(fast)} == {"linear", "tree"}


# ------------------------------------------------------------ the seam

def _seam(log):
    return [h.family("rec", log), h.family("other", log)]


@pytest.mark.parametrize("profile", ["fast", "full"])
@pytest.mark.parametrize("models", [None, ["linear"], ["tree", "linear"]],
                         ids=["none", "linear", "two"])
def test_under_the_seam_its_families_run_whatever_models_holds(profile, models):
    """Section 2.1, the seam: its families run, and `input.models` holds their names."""
    log = h.Log()
    result = m.run(_table(seed=14), families=_seam(log), models=models, profile=profile,
                   **SAID)
    assert m.configs(result) == ["rec-0", "other-0"]
    assert m.input_models(result) == ["rec", "other"]
    m.assert_reconciles(result, models, seam=True)


@pytest.mark.parametrize("bad", [["nope"], "linear", [], ["linear", 3]],
                         ids=["unknown", "text", "empty", "not_text"])
def test_under_the_seam_models_is_still_validated(bad):
    err = m.raised(_table(seed=15), families=_seam(h.Log()), models=bad, **SAID)
    m.assert_input_error(err)


def test_under_the_seam_the_fast_profile_still_refuses_a_family_it_does_not_have():
    err = m.raised(_table(seed=16), families=_seam(h.Log()), models=["network"],
                   profile="fast", **SAID)
    m.assert_input_error(err)
    assert "network" in str(err) and "full" in str(err)


def test_under_the_seam_max_iter_is_recorded():
    result = m.run(_table(seed=17), families=_seam(h.Log()), max_iter=3, **SAID)
    assert m.input_max_iter(result) == 3
    assert m.of_code(result, m.NOT_CONVERGED) == []


# ------------------------------------------------------------ the signature

def test_the_signature_is_exactly_the_fourteen_parameters():
    """Section 2: `models` and `max_iter` after `roles`, defaults `None` and 1000."""
    import predictable_professor

    params = inspect.signature(predictable_professor.profile).parameters
    # D59, D108, D111: the fifteenth pass adds `folds` (5) and `params` (None) after them.
    known = m.SIGNATURE + ([("folds", 5), ("params", None)] if len(params) == 16 else [])
    assert list(params) == [name for name, _ in known]
    for name, default in known:
        if name in ("data", "target"):
            assert params[name].default is inspect.Parameter.empty, name
        else:
            assert params[name].default == default, name
            assert type(params[name].default) is type(default), name
