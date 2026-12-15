"""CP12 contract section 11.1 (D91): a column forced in against rule 2a, 6a or 8b (an
"overruled column", one a `role_overridden` warning names) is not compared when copies
are looked for. F49 is here.

The compared columns are the features that are not overruled columns. Step 8a, the sets
of `duplicates="group"`, the stop of D69 and spec 5.3 rule 10 all read them. With no
`roles`, or a `roles` that raises no `role_overridden`, nothing changes.

The split depends on the number of rows, the classes and the seed (spec 2.7): every
split-dependent precondition is computed from the build's own `stages.split_random` or
from the holdout rows of the run, and fails with a message that names it.
"""
import numpy as np
import pandas as pd
import pytest

import cp12_helpers as r
import cp5_helpers as p
import cp7_helpers as s
import cp8_helpers as e
import mlp_helpers as h

SAID = r.SAID
NOISE = ["n1", "n2", "n3"]
COPIES = "holdout_copies_in_training"
KEPT = "holdout_copies_kept"
GROUPED = "same_features_grouped"


def _twins(n=300, seed=0):
    """Noise (`n1` to `n3`, a 0/1 target `y` drawn apart from them), every row written
    twice, in shuffled order."""
    base = p.noise_frame(n, seed=seed, n_columns=3)
    both = pd.concat([base, base], ignore_index=True)
    order = np.random.default_rng(seed + 1).permutation(len(both))
    return both.iloc[order].reset_index(drop=True)


def _with_code(frame, kind, seed=0):
    """`frame` with `code` before the target: a whole-number identifier counting 1 to n in
    file order (rule 8b), or dates written YYYYMMDD drawn row by row (rule 2a)."""
    out = frame.copy()
    n = len(out)
    if kind == "identifier":
        values = np.arange(1, n + 1, dtype=np.int64)
    else:
        values = r.day_numbers(n, n_days=900, seed=seed)
    out.insert(list(out.columns).index("y"), "code", values)
    return out


KINDS = {"identifier": "id_like", "date_numbers": "datetime"}


def _copies_by_hand(frame, holdout, columns):
    keys = [tuple(row) for row in frame[columns].itertuples(index=False)]
    held = set(holdout)
    training = {keys[i] for i in range(len(frame)) if i not in held}
    return sum(keys[i] in training for i in holdout)


def _precondition_copies_stop(frame, columns, seed=0):
    """On the build's own random split, at least 10 and more than 1% of the holdout rows
    have a copy in `columns`."""
    from mlprofessor import stages

    split = stages.split_random(len(frame), classes=frame["y"].to_numpy(), seed=seed)
    holdout = [int(i) for i in split["holdout"]]
    count = _copies_by_hand(frame, holdout, columns)
    assert count >= 10 and count > 0.01 * len(holdout), (
        "precondition: on the build's split at least 10 and more than 1% of the holdout "
        f"rows have a copy ({count} of {len(holdout)})")


def _assert_rule_10(result, frame, columns):
    """Spec 5.3 rule 10 as section 11.1 restates it: no combination of the compared columns
    is held by a holdout row and by a training row."""
    keys = [tuple(row) for row in frame[columns].itertuples(index=False)]
    holdout = set(h.holdout_rows(result))
    held = {keys[i] for i in holdout}
    rest = {keys[i] for i in range(len(frame)) if i not in holdout}
    assert not held & rest, sorted(held & rest)[:5]


# --------------------------------------------------------------------- step 8a

@pytest.mark.parametrize("kind", list(KINDS))
def test_the_table_is_what_the_tests_take_it_to_be(kind):
    frame = _with_code(_twins(seed=201), kind, seed=201)
    result = r.run(frame, duplicates="keep", **SAID)
    rec = r.record(result, "code")
    assert (rec["role"], rec["reason"]) == ("excluded", KINDS[kind]), rec
    assert len(r.of_code(result, KEPT)) == 1


def test_f49_copies_still_stop_the_run_when_the_identifier_is_forced_in(tmp_path):
    """F49: every row written twice with a whole-number identifier; without `roles` and
    with the identifier named `"feature"` the run stops with
    `holdout_copies_in_training`, and nothing is written."""
    from mlprofessor import errors

    frame = _with_code(_twins(seed=202), "identifier")
    _precondition_copies_stop(frame, NOISE + ["y"])
    assert r.raised(frame, **SAID).code == COPIES
    out = tmp_path / "out"
    err = r.raised(frame, roles={"code": "feature"}, out_dir=out, **SAID)
    assert isinstance(err, errors.HoldoutCopiesError), f"{type(err).__name__}: {err}"
    assert h.files_in(out) == []


def test_copies_still_stop_the_run_when_date_numbers_are_forced_in():
    frame = _with_code(_twins(seed=203), "date_numbers", seed=203)
    _precondition_copies_stop(frame, NOISE + ["y"])
    assert r.raised(frame, **SAID).code == COPIES
    err = r.raised(frame, roles={"code": "feature"}, **SAID)
    assert err.code == COPIES, f"{type(err).__name__}: {err}"


@pytest.mark.parametrize("kind", list(KINDS))
def test_under_keep_the_count_is_made_on_the_compared_columns(kind):
    """Section 11.1: with the column forced in and `duplicates="keep"`, the run finishes
    with `holdout_copies_kept`; the count is the test's own on the compared columns, and
    the count of the same table with no such column at all (the split is the same: spec
    2.7)."""
    twins = _twins(seed=204)
    frame = _with_code(twins, kind, seed=204)
    result = r.run(frame, roles={"code": "feature"}, duplicates="keep", **SAID)
    assert r.record(result, "code")["role"] == "feature"
    assert len(r.naming(result, "code", r.ROLE_OVERRIDDEN)) == 1
    count = result.to_dict()["validation"]["n_holdout_copies"]
    assert count == _copies_by_hand(frame, h.holdout_rows(result), NOISE + ["y"])
    assert count > 0, "precondition: on the build's split some holdout row has its twin"
    assert len(r.of_code(result, KEPT)) == 1
    without = r.run(twins, duplicates="keep", **SAID)
    assert h.holdout_rows(without) == h.holdout_rows(result)
    assert without.to_dict()["validation"]["n_holdout_copies"] == count
    r.assert_reconciles(result, frame)


@pytest.mark.parametrize("kind", list(KINDS))
def test_under_group_the_sets_are_those_of_the_table_without_the_column(kind):
    """Section 11.1: the sets are formed on the compared columns; `n_rows_same_features`
    and `same_features_grouped` follow, and rule 10 holds on the compared columns."""
    twins = _twins(seed=205)
    frame = _with_code(twins, kind, seed=205)
    result = r.run(frame, roles={"code": "feature"}, duplicates="group", **SAID)
    without = r.run(twins, duplicates="group", **SAID)
    v, w = result.to_dict()["validation"], without.to_dict()["validation"]
    assert v["scheme"] == "grouped" == w["scheme"]
    assert v["n_rows_same_features"] == w["n_rows_same_features"] == len(frame)
    assert len(r.of_code(result, GROUPED)) == 1
    assert h.holdout_rows(result) == h.holdout_rows(without)
    _assert_rule_10(result, frame, NOISE)
    r.assert_reconciles(result, frame)


def test_with_only_overruled_columns_nothing_is_compared():
    """Section 11.1: when every feature is an overruled column the count is 0, and under
    `"group"` no two rows agree."""
    twins = _twins(seed=206)
    frame = pd.DataFrame({"row_id": np.arange(1, len(twins) + 1, dtype=np.int64),
                          "batch": r.day_numbers(len(twins), n_days=900, seed=206),
                          "y": twins["y"].to_numpy()})
    assert r.raised(frame, **SAID).code == "no_features"
    roles = {"row_id": "feature", "batch": "feature"}

    result = r.run(frame, roles=roles, **SAID)
    assert len(r.of_code(result, r.ROLE_OVERRIDDEN)) == 2
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    assert r.of_code(result, KEPT) == []

    grouped = r.run(frame, roles=roles, duplicates="group", **SAID)
    v = grouped.to_dict()["validation"]
    assert v["n_rows_same_features"] == 0, v
    assert v["scheme"] == "random", v["scheme"]


# --------------------------------------------------------------- kept leaks

def _twins_with_leak(seed):
    """Twins where `kept` is the class times 10 plus 0 in one copy and 1 in the other: a
    leak by rule 2, not an identifier or a date."""
    base = p.noise_frame(200, seed=seed, n_columns=3)
    both = pd.concat([base, base], ignore_index=True)
    both.insert(3, "kept", both["y"].to_numpy() * 10 + np.repeat([0, 1], 200))
    order = np.random.default_rng(seed + 1).permutation(len(both))
    return both.iloc[order].reset_index(drop=True)


def test_a_kept_leak_that_is_not_overruled_is_compared():
    """Section 11.1: compared like any feature: the twins differ in it, so no copies."""
    frame = _twins_with_leak(207)
    _precondition_copies_stop(frame, NOISE + ["y"])
    result = r.run(frame, roles={"kept": "feature"}, **SAID)
    rec = r.record(result, "kept")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec
    assert r.naming(result, "kept", r.ROLE_OVERRIDDEN) == []
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0


def test_a_kept_leak_that_is_also_overruled_is_not_compared():
    """Section 11.1: `ordinal` counts 1 to n in file order (rule 8b) in a table sorted by
    the class, so it also gives the class away (rule 2). Forced in, it is a kept leak and
    an overruled column: not compared, and the twins are copies."""
    twins = _twins(seed=208)
    frame = twins.sort_values("y", kind="stable").reset_index(drop=True)
    frame.insert(3, "ordinal", np.arange(1, len(frame) + 1, dtype=np.int64))
    result = r.run(frame, roles={"ordinal": "feature"}, duplicates="keep", **SAID)
    rec = r.record(result, "ordinal")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec
    assert len(r.naming(result, "ordinal", r.ROLE_OVERRIDDEN)) == 1
    assert len(r.naming(result, "ordinal", r.LEAK_OVERRIDDEN)) == 1
    count = result.to_dict()["validation"]["n_holdout_copies"]
    assert count == _copies_by_hand(frame, h.holdout_rows(result), NOISE + ["y"])
    assert count > 0, "precondition: on the build's split some holdout row has its twin"
    assert len(r.of_code(result, KEPT)) == 1


# ------------------------------------------------------- the stop of D69

def test_the_stop_of_d69_with_an_overruled_column_present():
    """Section 11.1: under `"group"`, after the screen excludes `echo`, a holdout row that
    agrees with a training row in every compared column left (`c1`, `c2`; not the
    identifier forced in) stops the run."""
    from mlprofessor import errors, stages

    frame = r.unique_copy(e.with_copy_of_target(
        s.few_valued(600, (4, 4), seed=209), name="status"), name="echo")
    frame = frame.drop(columns=["status"])
    frame.insert(0, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    keys = [tuple(row) for row in frame[["c1", "c2"]].itertuples(index=False)]
    for groups in (None, np.arange(len(frame))):
        split = stages.split_random(len(frame), classes=frame["y"].to_numpy(), seed=0,
                                    groups=groups)
        training = {keys[i] for i in split["training"]}
        assert any(keys[i] in training for i in split["holdout"]), (
            "precondition: on the build's split some holdout row agrees with a training "
            "row in c1 and c2")
    err = r.raised(frame, roles={"row_id": "feature"}, duplicates="group", **SAID)
    assert isinstance(err, errors.HoldoutCopiesError), f"{type(err).__name__}: {err}"
    assert "echo" in str(err), str(err)


# ------------------------------------------ roles that raise no role_overridden

@pytest.mark.parametrize("roles", [{"n1": "feature"}, {"n1": "excluded"},
                                   {"code": "excluded"}],
                         ids=["feature_named_feature", "forced_out", "excluded_anyway"])
def test_with_no_role_overridden_the_count_is_as_with_no_roles(roles):
    """Section 11.1: with a `roles` that raises no `role_overridden` warning the compared
    columns are the features; the twins agree in every one of them, so the count is that
    of the call with no `roles`."""
    frame = _with_code(_twins(seed=210), "identifier")
    plain = r.run(frame, duplicates="keep", **SAID)
    result = r.run(frame, roles=roles, duplicates="keep", **SAID)
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []
    features = [rec["name"] for rec in r.records(result) if rec["role"] == "feature"]
    count = result.to_dict()["validation"]["n_holdout_copies"]
    assert count == plain.to_dict()["validation"]["n_holdout_copies"]
    assert count == _copies_by_hand(frame, h.holdout_rows(result), features + ["y"])
