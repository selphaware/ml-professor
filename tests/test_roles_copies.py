"""CP12 contract section 11.1, as the owner ruled it (D91): a column forced in can hide
copies; the run goes ahead, and `copies_rule_bypassed` says so. F49 is here.

An overruled column is a feature that a `role_overridden` warning names. Nothing is left
out of any comparison: step 8a, the sets of `duplicates="group"`, the stop of D69 and
spec 5.3 rule 10 compare every feature, overruled columns among them. One
`copies_rule_bypassed` warning, `column` null, is raised when there is no time column, at
least one feature is overruled and at least one is not, the second count (holdout rows
with a training row equal in the target and in every feature that is not overruled)
meets the rule of step 8a (at least 10 and more than 1% of the holdout rows), and the
count of step 8a over every feature does not. Its message holds the second count, every
overruled column's name as `repr` writes it in file order, and the word `duplicates`.

The second count is the test's own, from the run's holdout rows and the source. Tables
whose counts must be exact are built on the build's own `stages.split_random` (the
random split depends on the number of rows, the classes and the seed: spec 2.7), and
every split-dependent precondition is checked with a message that names it.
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
BYPASSED = "copies_rule_bypassed"


# ------------------------------------------------------------------ tables

def _twins(n=300, seed=0):
    """Noise (`n1` to `n3`, a 0/1 target `y` drawn apart from them), every row written
    twice, in shuffled order."""
    base = p.noise_frame(n, seed=seed, n_columns=3)
    both = pd.concat([base, base], ignore_index=True)
    order = np.random.default_rng(seed + 1).permutation(len(both))
    return both.iloc[order].reset_index(drop=True)


def _code_values(n, kind, seed=0):
    if kind == "identifier":
        return np.arange(1, n + 1, dtype=np.int64)
    return r.day_numbers(n, n_days=900, seed=seed)


def _with_code(frame, kind, seed=0, name="code"):
    """`frame` with `name` before the target: a whole-number identifier counting 1 to n in
    file order (rule 8b), or dates written YYYYMMDD drawn row by row (rule 2a)."""
    out = frame.copy()
    out.insert(list(out.columns).index("y"), name, _code_values(len(out), kind, seed=seed))
    return out


KINDS = {"identifier": "id_like", "date_numbers": "datetime"}


def planted(n, k, share_id=False, same_target=True, seed=0, also=0):
    """`n` rows of noise with `row_id` counting 1 to n, in which exactly `k` holdout rows
    (of the build's own `split_random(n, classes, seed=0)`) are given the features `n1` to
    `n3` of a distinct training row: of the same class when `same_target`, of the other
    class otherwise; with `share_id` its `row_id` too. `also` more holdout rows are given
    the features of a training row of the other class. No row's class changes, so the
    split is the one computed here. Returns (frame, holdout rows)."""
    from predictable_professor import stages

    base = p.noise_frame(n, seed=seed, n_columns=3)
    base.insert(3, "row_id", np.arange(1, n + 1, dtype=np.int64))
    y = base["y"].to_numpy()
    split = stages.split_random(n, classes=y, seed=0)
    holdout = [int(i) for i in split["holdout"]]
    training = [int(i) for i in split["training"]]
    used = set()
    out = base.copy()
    plan = [(row, same_target, share_id) for row in holdout[:k]]
    plan += [(row, False, False) for row in holdout[k:k + also]]
    for row, same, share in plan:
        source = next(t for t in training if t not in used and (y[t] == y[row]) == same)
        used.add(source)
        for col in NOISE:
            out.at[row, col] = base.at[source, col]
        if share:
            out.at[row, "row_id"] = base.at[source, "row_id"]
    return out, holdout


# ------------------------------------------------------------------ counting

def count_copies(frame, holdout, columns):
    """Holdout rows with a training row equal in every column of `columns`."""
    keys = [tuple(row) for row in frame[columns].itertuples(index=False)]
    held = set(holdout)
    training = {keys[i] for i in range(len(frame)) if i not in held}
    return sum(keys[i] in training for i in holdout)


def second_count(result, frame):
    """The test's own second count: over the run's own holdout rows, a training row equal
    in the target and in every feature that is not an overruled column."""
    overruled = {w["column"] for w in r.of_code(result, r.ROLE_OVERRIDDEN)}
    compared = [rec["name"] for rec in r.records(result)
                if rec["role"] == "feature" and rec["name"] not in overruled]
    return count_copies(frame, h.holdout_rows(result), compared + ["y"])


def meets_rule(count, n_holdout):
    return count >= 10 and count > 0.01 * n_holdout


def _precondition_copies_stop(frame, columns, seed=0):
    from predictable_professor import stages

    split = stages.split_random(len(frame), classes=frame["y"].to_numpy(), seed=seed)
    holdout = [int(i) for i in split["holdout"]]
    count = count_copies(frame, holdout, columns)
    assert meets_rule(count, len(holdout)), (
        "precondition: on the build's split at least 10 and more than 1% of the holdout "
        f"rows have a copy ({count} of {len(holdout)})")


def bypassed(result):
    return r.of_code(result, BYPASSED)


def assert_bypass_named(result, frame, overruled):
    """One `copies_rule_bypassed` warning, `column` null, holding the test's own second
    count, the overruled columns as `repr` in file order, and `duplicates`."""
    found = bypassed(result)
    assert len(found) == 1, r.warnings(result)
    assert found[0]["column"] is None, found
    message = str(found[0]["message"])
    count = second_count(result, frame)
    assert meets_rule(count, len(h.holdout_rows(result))), (
        "precondition: the second count meets the rule", count)
    assert count in e.whole_numbers_in(message), (count, message)
    places = [message.find(repr(name)) for name in overruled]
    assert all(place >= 0 for place in places), (overruled, message)
    assert places == sorted(places), (overruled, message)
    assert "duplicates" in message, message
    return count


# --------------------------------------------------------- the run goes ahead

@pytest.mark.parametrize("kind", list(KINDS))
def test_without_roles_the_copies_stop_the_run(kind):
    """The precondition of this file: the column is excluded by its rule, and the twins
    stop the run."""
    frame = _with_code(_twins(seed=301), kind, seed=301)
    _precondition_copies_stop(frame, NOISE + ["y"])
    assert r.raised(frame, **SAID).code == COPIES
    result = r.run(frame, duplicates="keep", **SAID)
    rec = r.record(result, "code")
    assert (rec["role"], rec["reason"]) == ("excluded", KINDS[kind]), rec
    assert bypassed(result) == []


@pytest.mark.parametrize("kind", list(KINDS))
def test_f49_a_column_forced_in_lets_the_run_finish_and_the_bypass_is_named(kind):
    """F49: with the column named `"feature"` the run finishes; the count of step 8a,
    over every feature, is 0; and exactly one `copies_rule_bypassed` warning says what
    the column hid."""
    frame = _with_code(_twins(seed=302), kind, seed=302)
    _precondition_copies_stop(frame, NOISE + ["y"])
    result = r.run(frame, roles={"code": "feature"}, **SAID)
    rec = r.record(result, "code")
    assert (rec["role"], rec["kind"]) == ("feature", "numeric"), rec
    assert len(r.naming(result, "code", r.ROLE_OVERRIDDEN)) == 1
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    assert count_copies(frame, h.holdout_rows(result), NOISE + ["code", "y"]) == 0
    assert_bypass_named(result, frame, ["code"])
    assert r.of_code(result, KEPT) == []
    r.assert_reconciles(result, frame)


def test_two_overruled_columns_are_named_in_file_order():
    twins = _twins(seed=303)
    frame = _with_code(_with_code(twins, "date_numbers", seed=303, name="batch"),
                       "identifier", name="row_id")
    result = r.run(frame, roles={"row_id": "feature", "batch": "feature"}, **SAID)
    assert len(r.of_code(result, r.ROLE_OVERRIDDEN)) == 2
    assert_bypass_named(result, frame, ["batch", "row_id"])


def test_under_keep_the_run_finishes_with_the_bypass_warning():
    frame = _with_code(_twins(seed=304), "identifier")
    result = r.run(frame, roles={"code": "feature"}, duplicates="keep", **SAID)
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    assert r.of_code(result, KEPT) == []
    assert_bypass_named(result, frame, ["code"])


def test_under_group_the_rows_are_split_one_by_one_and_the_bypass_is_named():
    """Section 11.1: the sets compare every feature, the identifier among them, so no two
    rows agree: the random scheme, `n_rows_same_features` 0, no `same_features_grouped`."""
    frame = _with_code(_twins(seed=305), "identifier")
    result = r.run(frame, roles={"code": "feature"}, duplicates="group", **SAID)
    v = result.to_dict()["validation"]
    assert v["scheme"] == "random", v["scheme"]
    assert v["n_rows_same_features"] == 0, v
    assert r.of_code(result, GROUPED) == []
    assert_bypass_named(result, frame, ["code"])


def test_no_key_is_added_for_the_second_count():
    """Section 11.1: every key is what sections 3 and 4 make it."""
    twins = _twins(seed=306)
    frame = _with_code(twins, "identifier")
    result = r.run(frame, roles={"code": "feature"}, **SAID)
    plain = r.run(twins, duplicates="keep", **SAID)
    a, b = result.to_dict(), plain.to_dict()
    assert set(a) == set(b)
    for part in a:
        if isinstance(a[part], dict):
            assert set(a[part]) == set(b[part]), part
    assert set(a["columns"][0]) == set(b["columns"][0])
    assert all(set(w) == {"code", "column", "message"} for w in a["warnings"])


# --------------------------------------------------- the boundary of the rule

@pytest.mark.parametrize("n,k,raised", [
    (600, 9, False), (600, 10, True), (4000, 10, False), (4000, 11, True)],
    ids=["9_of_150", "10_of_150", "10_of_1000", "11_of_1000"])
def test_the_second_count_must_meet_the_rule_of_step_8a(n, k, raised):
    """At least 10, and more than 1% of the holdout rows: 9 of 150 is not enough, 10 of
    150 is; 10 of 1,000 is exactly 1% and not above it, 11 of 1,000 is. The 4,000-row
    tables run under the full profile (no cap) with one flat seam family."""
    frame, holdout = planted(n, k, seed=307 + n + k)
    extra = {} if n <= 2000 else {"profile": "full",
                                  "families": p.flat_family(h.Log(), n)}
    result = r.run(frame, roles={"row_id": "feature"}, **SAID, **extra)
    assert h.holdout_rows(result) == holdout, "precondition: the build's own split"
    assert second_count(result, frame) == k
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    if raised:
        assert_bypass_named(result, frame, ["row_id"])
    else:
        assert bypassed(result) == [], r.warnings(result)


def test_copies_that_differ_in_the_target_are_not_counted():
    """12 holdout rows take the features of a training row of the other class: the
    second count is 0 and nothing is named. M98 is guarded in `test_guard_roles.py`."""
    frame, holdout = planted(600, 0, seed=308, also=12)
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    assert h.holdout_rows(result) == holdout
    assert count_copies(frame, holdout, NOISE) == 12
    assert second_count(result, frame) == 0
    assert bypassed(result) == []


# ---------------------------------------------------- where it is not raised

def test_not_raised_without_repeated_rows():
    frame = _with_code(p.noise_frame(600, seed=309, n_columns=3), "identifier")
    result = r.run(frame, roles={"code": "feature"}, **SAID)
    assert len(r.naming(result, "code", r.ROLE_OVERRIDDEN)) == 1
    assert bypassed(result) == []


def test_not_raised_when_every_feature_is_an_overruled_column():
    twins = _twins(seed=310)
    frame = pd.DataFrame({"row_id": np.arange(1, len(twins) + 1, dtype=np.int64),
                          "batch": r.day_numbers(len(twins), n_days=900, seed=310),
                          "y": twins["y"].to_numpy()})
    assert r.raised(frame, **SAID).code == "no_features"
    result = r.run(frame, roles={"row_id": "feature", "batch": "feature"}, **SAID)
    assert len(r.of_code(result, r.ROLE_OVERRIDDEN)) == 2
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    assert bypassed(result) == []


def test_not_raised_under_a_time_column():
    frame = _with_code(_twins(seed=311), "identifier")
    frame.insert(0, "date", h.dates(len(frame)))
    result = r.run(frame, roles={"code": "feature"}, time_col="date", group_col=False)
    assert len(r.naming(result, "code", r.ROLE_OVERRIDDEN)) == 1
    assert result.to_dict()["validation"]["n_holdout_copies"] is None
    assert bypassed(result) == []


@pytest.mark.parametrize("roles", [{"n1": "feature"}, {"n1": "excluded"},
                                   {"code": "excluded"}],
                         ids=["feature_named_feature", "forced_out", "excluded_anyway"])
def test_not_raised_with_a_roles_that_raises_no_role_overridden(roles):
    """The copies stop the run as with no `roles`; under `"keep"` the run carries
    `holdout_copies_kept`, the count that of no `roles`, and no bypass warning."""
    frame = _with_code(_twins(seed=312), "identifier")
    _precondition_copies_stop(frame, NOISE + ["y"])
    assert r.raised(frame, roles=roles, **SAID).code == COPIES
    plain = r.run(frame, duplicates="keep", **SAID)
    result = r.run(frame, roles=roles, duplicates="keep", **SAID)
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []
    assert len(r.of_code(result, KEPT)) == 1
    assert bypassed(result) == []
    features = [rec["name"] for rec in r.records(result) if rec["role"] == "feature"]
    count = result.to_dict()["validation"]["n_holdout_copies"]
    assert count == plain.to_dict()["validation"]["n_holdout_copies"]
    assert count == count_copies(frame, h.holdout_rows(result), features + ["y"])


def test_not_raised_when_the_count_over_every_feature_meets_the_rule_itself():
    """Repeats that share the identifier's value are copies in every feature: the run
    stops, and under `"keep"` it carries `holdout_copies_kept` and no bypass warning. The
    identifier stays one: 588 of 600 values distinct, 98%."""
    frame, holdout = planted(600, 12, share_id=True, seed=313)
    assert r.record(r.run(frame, duplicates="keep", **SAID), "row_id")["reason"] == "id_like"
    assert count_copies(frame, holdout, NOISE + ["row_id", "y"]) == 12
    err = r.raised(frame, roles={"row_id": "feature"}, **SAID)
    assert err.code == COPIES, f"{type(err).__name__}: {err}"
    result = r.run(frame, roles={"row_id": "feature"}, duplicates="keep", **SAID)
    assert h.holdout_rows(result) == holdout
    assert result.to_dict()["validation"]["n_holdout_copies"] == 12
    assert len(r.of_code(result, KEPT)) == 1
    assert bypassed(result) == []


# --------------------------------------------------------------- kept leaks

def test_a_kept_leak_that_is_not_overruled_is_compared_and_names_no_bypass():
    """`kept` is the class times 10 plus 0 in one copy and 1 in the other: a leak by rule
    2, not an overruled column. Kept, it is compared like any feature: the twins differ
    in it, no copies, and no bypass warning (no feature is overruled)."""
    base = p.noise_frame(200, seed=314, n_columns=3)
    both = pd.concat([base, base], ignore_index=True)
    both.insert(3, "kept", both["y"].to_numpy() * 10 + np.repeat([0, 1], 200))
    order = np.random.default_rng(315).permutation(len(both))
    frame = both.iloc[order].reset_index(drop=True)
    _precondition_copies_stop(frame, NOISE + ["y"])
    result = r.run(frame, roles={"kept": "feature"}, **SAID)
    rec = r.record(result, "kept")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    assert bypassed(result) == []


# ------------------------------------------------------- the stop of D69

def test_the_stop_of_d69_compares_an_overruled_column_too():
    """Section 11.1: under `"group"` the stop of D69 compares every feature left once the
    screen has excluded `echo`, the identifier forced in among them. Without `roles` the
    run stops naming `echo`; with the identifier forced in no holdout row agrees with a
    training row in `c1`, `c2` and the identifier, so the run finishes, and the bypass
    warning names the identifier."""
    from predictable_professor import errors, stages

    frame = r.unique_copy(s.few_valued(600, (4, 4), seed=316), name="echo")
    frame.insert(0, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    keys = [tuple(row) for row in frame[["c1", "c2"]].itertuples(index=False)]
    split = stages.split_random(len(frame), classes=frame["y"].to_numpy(), seed=0)
    training = {keys[i] for i in split["training"]}
    assert any(keys[i] in training for i in split["holdout"]), (
        "precondition: on the build's split some holdout row agrees with a training row "
        "in c1 and c2")
    err = r.raised(frame, duplicates="group", **SAID)
    assert isinstance(err, errors.HoldoutCopiesError), f"{type(err).__name__}: {err}"
    assert "echo" in str(err), str(err)

    result = r.run(frame, roles={"row_id": "feature"}, duplicates="group", **SAID)
    assert r.record(result, "echo")["reason"] == "suspected_leak"
    assert result.to_dict()["validation"]["n_rows_same_features"] == 0
    assert_bypass_named(result, frame, ["row_id"])
