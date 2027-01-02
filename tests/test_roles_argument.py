"""CP12 contract section 2: the argument `roles` of `profile()` (D90 point 1).

An invalid `roles` is an `InputError` before anything is loaded; a key that is no column
is `column_not_found`, raised where a `target` that is no column is; `None` and an empty
mapping are the same call; any `collections.abc.Mapping` is accepted; the signature is
the twelve parameters of the contract. F48 is here.
"""
import collections.abc
import inspect
import types

import numpy as np
import pandas as pd
import pytest

import cp12_helpers as r
import mlp_helpers as h

SAID = r.SAID


def _table(n=200, seed=0):
    return r.signal_reg(n, seed=seed, n_noise=2)


def _duplicate_columns(n=150):
    """A table that would itself raise `duplicate_columns` on loading."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=["f1", "f1", "y"])
    return frame


class _Roles(collections.abc.Mapping):
    """A mapping that is not a `dict`."""

    def __init__(self, items):
        self._items = dict(items)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)


NOT_A_MAPPING = {
    "list_of_pairs": [("f1", "excluded")],
    "tuple_of_pairs": (("f1", "excluded"),),
    "text": "f1=excluded",
    "number": 1,
    "float": 0.0,
    "true": True,
    "false": False,
    "set": {"f1"},
}

KEY_NOT_TEXT = {
    "int": {1: "excluded"},
    "none": {None: "excluded"},
    "tuple": {("f1",): "excluded"},
    "bytes": {b"f1": "excluded"},
}

BAD_VALUE = {
    "Feature": "Feature",
    "FEATURE": "FEATURE",
    "Excluded": "Excluded",
    "target": "target",
    "time": "time",
    "group": "group",
    "empty": "",
    "leading_space": " feature",
    "trailing_space": "excluded ",
    "none": None,
    "one": 1,
    "true": True,
    "list": ["feature"],
    "bytes": b"feature",
}

TARGET_KEY = {
    "target_feature": {"y": "feature"},
    "target_excluded": {"y": "excluded"},
    "target_beside_valid": {"f1": "excluded", "y": "excluded"},
}

ONE_BAD_AMONG_GOOD = {
    "bad_value_second": {"f1": "excluded", "f2": "Feature"},
    "bad_key_second": {"f1": "excluded", 2: "feature"},
}


def _invalid_cases():
    cases = {}
    cases.update({f"not_mapping-{k}": v for k, v in NOT_A_MAPPING.items()})
    cases.update({f"key-{k}": v for k, v in KEY_NOT_TEXT.items()})
    cases.update({f"value-{k}": {"f1": v} for k, v in BAD_VALUE.items()})
    cases.update(TARGET_KEY)
    cases.update(ONE_BAD_AMONG_GOOD)
    return cases


INVALID = _invalid_cases()


def _assert_input_error(err):
    from predictable_professor import errors

    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"
    assert err.code == "input_error", err.code


@pytest.mark.parametrize("case", list(INVALID))
def test_an_invalid_roles_is_an_input_error(case, tmp_path):
    """Section 2: each bullet, several values each; nothing is written."""
    out = tmp_path / "out"
    err = r.raised(_table(), roles=INVALID[case], out_dir=out, **SAID)
    _assert_input_error(err)
    assert not out.exists(), "the output folder was created"


@pytest.mark.parametrize("case", list(INVALID))
def test_an_invalid_roles_is_refused_before_anything_is_loaded(case):
    """Section 2 and spec 2.1: a table that would itself raise on loading (duplicate column
    names) still gives the `InputError` of the argument."""
    err = r.raised(_duplicate_columns(), roles=INVALID[case], **SAID)
    _assert_input_error(err)


def test_before_loading_means_before_every_error_of_steps_1_to_5():
    """An invalid `roles` beside a path that does not exist, a target that is no column,
    and both statements unsaid: the error is the argument's."""
    from predictable_professor import errors

    bad = {"f1": "Feature"}
    err = r.raised("/nonexistent/folder/no_such_table.csv", roles=bad, **SAID)
    _assert_input_error(err)

    err = r.raised(_table(), target="nope", roles=bad, **SAID)
    _assert_input_error(err)
    assert not isinstance(err, errors.ColumnNotFoundError)

    err = r.raised(_table(), roles=bad, time_col=None, group_col=None)
    _assert_input_error(err)
    assert err.code != "time_order_undeclared"

    err = r.raised(_table(), target="nope", roles={"nope": "feature"}, **SAID)
    _assert_input_error(err)


@pytest.mark.parametrize("role", ["feature", "excluded"])
def test_a_key_that_is_the_time_column_or_the_entity_column_is_an_input_error(role):
    """Section 2: those roles are said by their own arguments."""
    n = 240
    frame = _table(n, seed=3)
    frame.insert(0, "date", h.dates(n))
    frame.insert(1, "who", r.text([f"e{k % 40:02d}" for k in range(n)]))

    err = r.raised(frame, roles={"date": role}, time_col="date", group_col=False)
    _assert_input_error(err)
    err = r.raised(frame, roles={"who": role}, time_col=False, group_col="who")
    _assert_input_error(err)
    err = r.raised(frame, roles={"who": role}, time_col="date", group_col="who")
    _assert_input_error(err)


def test_a_key_that_names_a_column_beside_false_statements_is_no_error():
    """`time_col=False` and `group_col=False` name no column: a key that is a date column or
    an entity-like column is then an ordinary key."""
    n = 240
    frame = _table(n, seed=4)
    frame.insert(0, "date", h.dates(n))
    result = r.run(frame, roles={"date": "excluded"}, **SAID)
    assert r.input_roles(result) == {"date": "excluded"}


def test_none_and_an_empty_mapping_are_the_same_call():
    """Section 1 and 2: no `roles`, `None` and `{}` give the same output, `input.roles`
    being `{}` in each."""
    frame = _table(seed=5)
    plain = r.run(frame, **SAID)
    none = r.run(frame, roles=None, **SAID)
    empty = r.run(frame, roles={}, **SAID)
    proxy = r.run(frame, roles=types.MappingProxyType({}), **SAID)
    for other in (none, empty, proxy):
        r.assert_same_run(plain, other)
    for result in (plain, none, empty, proxy):
        assert r.input_roles(result) == {}


def test_input_gains_one_key_and_nothing_else():
    """Section 1: the one new key of `input` is `roles`."""
    result = r.run(_table(seed=6), **SAID)
    # D59, D92: the twelfth pass adds `models` and `max_iter` to `input`.
    eleventh = {"source", "kind", "target", "time_col", "task", "gap", "n_rows",
                "n_columns", "duplicate_rows", "duplicates", "group_col", "roles"}
    # D59, D108, D111: the fifteenth adds `folds` and `params`.
    twelfth = eleventh | {"models", "max_iter"}
    assert set(result.to_dict()["input"]) in (eleventh, twelfth, twelfth | {"folds", "params"})
    assert result.to_dict()["meta"]["schema_version"] == 1
    assert result.to_dict()["limitations"] == h.LIMITATIONS


@pytest.mark.parametrize("kind", ["mapping_proxy", "abc_mapping", "ordered_dict"])
def test_a_mapping_that_is_not_a_dict_is_accepted(kind):
    """Section 2: a `dict`, or any `collections.abc.Mapping`."""
    items = [("f2", "excluded"), ("f1", "feature")]
    passed = {
        "mapping_proxy": types.MappingProxyType(dict(items)),
        "abc_mapping": _Roles(items),
        "ordered_dict": collections.OrderedDict(items),
    }[kind]
    frame = _table(seed=7)
    as_dict = r.run(frame, roles=dict(items), **SAID)
    other = r.run(frame, roles=passed, **SAID)
    r.assert_same_run(as_dict, other)
    assert r.input_roles(other) == {"f1": "feature", "f2": "excluded"}
    assert list(r.input_roles(other)) == ["f1", "f2"]
    assert r.record(other, "f2")["reason"] == r.BY_CALLER


def test_a_key_that_is_no_column_is_column_not_found():
    """Section 2: `ColumnNotFoundError`, the message holding the key."""
    from predictable_professor import errors

    err = r.raised(_table(), roles={"f9": "excluded"}, **SAID)
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"
    assert err.code == "column_not_found"
    assert "f9" in str(err), str(err)


def test_the_message_holds_every_key_that_is_no_column():
    from predictable_professor import errors

    err = r.raised(_table(), roles={"f1": "excluded", "f9": "excluded", "g8": "feature"},
                   **SAID)
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"
    assert "f9" in str(err) and "g8" in str(err), str(err)


def test_a_key_is_a_column_name_exactly():
    from predictable_professor import errors

    err = r.raised(_table(), roles={"F1": "excluded"}, **SAID)
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"
    assert "F1" in str(err), str(err)


@pytest.mark.parametrize("said", [
    {"time_col": None, "group_col": None},
    {"time_col": False, "group_col": None},
    {"time_col": False, "group_col": False},
], ids=["both_unsaid", "entities_unsaid", "both_said"])
def test_column_not_found_comes_with_a_statement_unsaid_as_with_both_made(said):
    """Section 2: raised among the errors of steps 1 to 4, before the statements."""
    from predictable_professor import errors

    err = r.raised(_table(), roles={"f9": "excluded"}, **said)
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"


def test_f48_a_key_that_is_no_column_stops_and_writes_nothing(tmp_path):
    """F48: a key of `roles` that is no column is never dropped in silence."""
    from predictable_professor import errors

    frame = _table(seed=8)
    out = tmp_path / "out"
    err = r.raised(frame, roles={"f9": "excluded"}, out_dir=out, **SAID)
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"
    assert "f9" in str(err), str(err)
    assert h.files_in(out) == []


def test_the_signature_is_exactly_the_twelve_parameters():
    """Section 2: `roles` is the twelfth parameter, default `None`."""
    import predictable_professor

    params = inspect.signature(predictable_professor.profile).parameters
    # D59, D92: the twelfth pass adds `models` (None) and `max_iter` (1000) after `roles`.
    twelfth = r.SIGNATURE + [("models", None), ("max_iter", 1000)]
    # D59, D108, D111: the fifteenth adds `folds` (5) and `params` (None) after `max_iter`.
    forms = [r.SIGNATURE, twelfth, twelfth + [("folds", 5), ("params", None)]]
    known = next((f for f in forms if [name for name, _ in f] == list(params)), None)
    assert known is not None, list(params)
    for name, default in known:
        if name in ("data", "target"):
            assert params[name].default is inspect.Parameter.empty, name
        else:
            assert params[name].default == default, name
            assert type(params[name].default) is type(default), name


# ------------------------------------------------- section 11.3: plain text

def _exact_text(result, out_dir):
    for where, roles in (("result", result.to_dict()["input"]["roles"]),
                         ("file", h.load_json_strict(out_dir / "profile.json")["input"]["roles"])):
        for key, value in roles.items():
            assert type(key) is str and type(value) is str, (where, type(key), type(value))


def test_an_enum_value_is_written_as_plain_text(tmp_path):
    """Section 11.3 (D91): a `str` Enum value is held as the exact type `str`."""
    import enum

    class Role(str, enum.Enum):
        FEATURE = "feature"
        EXCLUDED = "excluded"

    result = r.run(_table(seed=9), roles={"f2": Role.EXCLUDED}, out_dir=tmp_path / "out",
                   **SAID)
    assert r.input_roles(result) == {"f2": "excluded"}
    assert r.record(result, "f2")["reason"] == r.BY_CALLER
    _exact_text(result, tmp_path / "out")


def test_a_numpy_string_key_and_value_are_written_as_plain_text(tmp_path):
    result = r.run(_table(seed=10), roles={np.str_("f2"): np.str_("excluded")},
                   out_dir=tmp_path / "out", **SAID)
    assert r.input_roles(result) == {"f2": "excluded"}
    _exact_text(result, tmp_path / "out")
