"""CP12 contract sections 4 and 5: the leak screen with a column forced in, and the output
(D90 point 3; F44, F45).

A column that `roles` names as `"feature"` is read by the screen as every feature is.
Where rule 1 or rule 2 would exclude it, it stays a feature, `leak_rule` holds the rule,
one `leak_screen_overridden` warning names it, and no reading of the warning tier is asked
for it. Every other column is screened as before.
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp12_helpers as r
import cp5_helpers as p
import cp8_helpers as e
import mlp_helpers as h

SAID = r.SAID
REGION_CODE = {"north": 2, "east": 7, "west": 4}
REGION_CODE_2 = {"north": 12, "east": 5, "west": 9}


def _binary(seed, kind):
    frame = h.clf_frame(300, seed=seed)
    y = frame["y"].to_numpy()
    rng = np.random.default_rng(seed + 1)
    if kind == "copy":
        frame.insert(3, "kept", y * 7 + 2)
        frame.insert(4, "other", y * -3 + 1)
    else:
        frame.insert(3, "kept", np.where(y == 1, rng.uniform(1, 9, size=len(y)), np.nan))
        frame.insert(4, "other", np.where(y == 0, rng.uniform(1, 9, size=len(y)), np.nan))
    return frame


def _multi(seed, kind):
    frame = m.kclass_frame(600, seed=seed)
    y = frame.pop("y").to_numpy()
    rng = np.random.default_rng(seed + 1)
    if kind == "copy":
        frame["kept"] = [REGION_CODE[v] for v in y]
        frame["other"] = [REGION_CODE_2[v] for v in y]
    else:
        frame["kept"] = np.where(y == "west", rng.uniform(10, 500, size=len(y)), np.nan)
        frame["other"] = np.where(y == "east", np.nan, rng.normal(size=len(y)))
    frame["y"] = pd.Series(y, dtype=object)
    return frame


def _regression(seed, time_order=False):
    frame = r.leak_reg(300, seed=seed).rename(columns={"copy_a": "kept", "copy_b": "other"})
    if time_order:
        frame.insert(0, "date", h.dates(len(frame)))
    return frame


def _grouped(seed):
    """The regression with an entity column `who`: 60 entities of 5 rows, rows shuffled."""
    frame = _regression(seed)
    who = np.repeat([f"e{k:02d}" for k in range(len(frame) // 5)], 5)
    frame.insert(0, "who", np.random.default_rng(seed).permutation(who))
    return frame


def _panel(seed):
    """The regression as a panel: 5 entities `who` on each of 60 dates."""
    frame = _regression(seed)
    n = len(frame)
    frame.insert(0, "date", np.repeat(h.dates(n // 5).strftime("%Y-%m-%d").to_numpy(), 5))
    frame.insert(1, "who", np.tile([f"s{k}" for k in range(5)], n // 5))
    return frame


CASES = {
    "regression": (lambda: _regression(71), SAID, "predicts_target"),
    "grouped": (lambda: _grouped(87), {"time_col": False, "group_col": "who"},
                "predicts_target"),
    "time_order_entities": (lambda: _panel(88), {"time_col": "date", "group_col": "who"},
                            "predicts_target"),
    "time_order": (lambda: _regression(72, time_order=True),
                   {"time_col": "date", "group_col": False}, "predicts_target"),
    "binary_copy": (lambda: _binary(73, "copy"), SAID, "predicts_target"),
    "binary_missing": (lambda: _binary(74, "missing"), SAID, "missing_by_class"),
    "multiclass_copy": (lambda: _multi(75, "copy"), SAID, "predicts_target"),
    "multiclass_missing": (lambda: _multi(76, "missing"), SAID, "missing_by_class"),
}


@pytest.fixture(scope="module", params=list(CASES))
def kept_case(request, tmp_path_factory):
    make, said, rule = CASES[request.param]
    frame = make()
    plain = r.run(frame, **said)
    log = h.Log()
    out = tmp_path_factory.mktemp(f"kept_{request.param}")
    result = r.run(frame, roles={"kept": "feature"}, families=[h.family("rec", log)],
                   out_dir=out, **said)
    return {"frame": frame, "plain": plain, "result": result, "log": log, "rule": rule,
            "out": out, "case": request.param}


def test_the_two_columns_are_leaks_without_roles(kept_case):
    """Precondition: without `roles`, both planted columns are excluded by the rule."""
    for name in ("kept", "other"):
        rec = r.record(kept_case["plain"], name)
        assert (rec["role"], rec["reason"], rec["leak_rule"]) == (
            "excluded", "suspected_leak", kept_case["rule"]), rec


def test_a_leak_forced_in_stays_a_feature_and_keeps_its_verdict(kept_case):
    """Section 4: role `feature`, reason null, `leak_rule` the rule; exactly one
    `leak_screen_overridden` warning holding the rule's name and the word `roles`; no
    `suspected_leak`, no `strong_single_column`, no `role_overridden`."""
    result, rule = kept_case["result"], kept_case["rule"]
    rec = r.record(result, "kept")
    assert (rec["role"], rec["reason"], rec["leak_rule"]) == ("feature", None, rule), rec
    found = r.of_code(result, r.LEAK_OVERRIDDEN)
    assert [w["column"] for w in found] == ["kept"], r.warnings(result)
    assert rule in found[0]["message"] and "roles" in found[0]["message"], found
    codes = [w["code"] for w in r.naming(result, "kept")]
    assert r.SUSPECTED not in codes and r.STRONG not in codes, codes
    assert r.ROLE_OVERRIDDEN not in codes, codes


def test_a_leak_forced_in_reaches_the_models_and_the_statement(kept_case):
    """Section 4: it reaches the models like any feature; step 12a treats it as one."""
    result, log = kept_case["result"], kept_case["log"]
    assert r.reaches_models(log, "kept"), sorted(r.model_columns(log))
    assert not r.reaches_models(log, "other"), sorted(r.model_columns(log))
    if not r.naming(result, "kept", "shuffled_score_not_computed"):
        assert r.record(result, "kept")["shuffled_score"] is not None


def test_the_other_leak_is_screened_as_before(kept_case):
    """Section 4 (F45): one override does not switch the screen off for another column."""
    result, plain, rule = kept_case["result"], kept_case["plain"], kept_case["rule"]
    assert r.record(result, "other") == r.record(plain, "other")
    rec = r.record(result, "other")
    assert (rec["role"], rec["reason"], rec["leak_rule"]) == ("excluded", r.SUSPECTED, rule)
    assert [w["code"] for w in r.naming(result, "other")] == [r.SUSPECTED]
    for rec in r.records(result):
        if rec["role"] == "feature" and rec["name"] != "kept":
            assert rec["leak_rule"] is None, rec


def test_the_run_reconciles_and_the_file_is_the_result(kept_case):
    """Section 5: the reconciliation rules, and the result object equals `profile.json`."""
    result = kept_case["result"]
    r.assert_reconciles(result, kept_case["frame"])
    r.assert_files_match(result, kept_case["out"])
    assert r.input_roles(result) == {"kept": "feature"}


def test_f44_a_kept_leak_keeps_the_screens_verdict():
    """F44 on a table of the test's own: `copy_a` kept has `leak_rule` `predicts_target`
    and one warning that names it; no `suspected_leak` and no `strong_single_column`."""
    frame = r.leak_reg(300, seed=77)
    result = r.run(frame, roles={"copy_a": "feature"}, **SAID)
    rec = r.record(result, "copy_a")
    assert (rec["role"], rec["reason"], rec["leak_rule"]) == (
        "feature", None, "predicts_target"), rec
    assert [w["column"] for w in r.of_code(result, r.LEAK_OVERRIDDEN)] == ["copy_a"]
    assert not r.naming(result, "copy_a", r.SUSPECTED)
    assert not r.naming(result, "copy_a", r.STRONG)


def test_f45_the_screen_reads_the_other_columns():
    """F45 on a table of the test's own: `copy_b` is still excluded with its warning;
    `f1` to `f3` are features with a null `leak_rule`."""
    frame = r.leak_reg(300, seed=78)
    result = r.run(frame, roles={"copy_a": "feature"}, **SAID)
    rec = r.record(result, "copy_b")
    assert (rec["role"], rec["reason"], rec["leak_rule"]) == (
        "excluded", "suspected_leak", "predicts_target"), rec
    assert len(r.naming(result, "copy_b", r.SUSPECTED)) == 1
    for name in ("f1", "f2", "f3"):
        rec = r.record(result, name)
        assert (rec["role"], rec["leak_rule"]) == ("feature", None), rec


def _class_flag_table(seed=79):
    frame = m.kclass_frame(600, seed=seed)
    y = frame.pop("y").to_numpy()
    frame["west_flag"] = (y == "west").astype(np.int64)
    frame["y"] = pd.Series(y, dtype=object)
    return frame


def test_a_column_named_feature_that_the_screen_does_not_flag_is_as_before():
    """Section 4: `leak_rule` null and the warning tier asked as usual: the class reading
    still raises its `strong_single_column` warning; nothing else moves."""
    frame = _class_flag_table()
    plain = r.run(frame, **SAID)
    assert [w["code"] for w in r.naming(plain, "west_flag")] == [r.STRONG]
    result = r.run(frame, roles={"west_flag": "feature", "f1": "feature"}, **SAID)
    for name in ("west_flag", "f1"):
        rec = r.record(result, name)
        assert (rec["role"], rec["leak_rule"]) == ("feature", None), rec
    assert [w["code"] for w in r.naming(result, "west_flag")] == [r.STRONG]
    assert r.of_code(result, r.LEAK_OVERRIDDEN) == []
    r.assert_same_run(plain, result, "input.roles")


# ------------------------------------------------------ step 8a and "group"

def _precondition_some_holdout_row_agrees(frame, columns, target="y"):
    """Whether, on the build's own split of these rows (random, or with each row its own
    unit), some holdout row agrees with a training row in `columns`."""
    from predictable_professor import stages

    n = len(frame)
    keys = [tuple(row) for row in frame[columns].astype(str).itertuples(index=False)]
    classes = frame[target].to_numpy()
    out = []
    for groups in (None, np.arange(n)):
        split = stages.split_random(n, classes=classes, seed=0, groups=groups)
        training = {keys[i] for i in split["training"]}
        out.append(any(keys[i] in training for i in split["holdout"]))
    return all(out)


def test_under_group_a_kept_leak_causes_no_stop():
    """Section 4: the stop of D69 is for a column the screen excludes."""
    frame = r.few_valued_with_copy(600, seed=80)
    assert r.raised(frame, duplicates="group", **SAID).code == "holdout_copies_in_training"
    result = r.run(frame, roles={"status": "feature"}, duplicates="group", **SAID)
    rec = r.record(result, "status")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec
    assert [w["column"] for w in r.of_code(result, r.LEAK_OVERRIDDEN)] == ["status"]
    keys = e.feature_keys(result, frame)
    holdout = set(h.holdout_rows(result))
    held = {keys[i] for i in holdout}
    rest = {keys[i] for i in range(len(frame)) if i not in holdout}
    assert not held & rest, sorted(held & rest)[:5]
    r.assert_reconciles(result, frame)


def test_under_group_an_excluded_leak_still_stops():
    """Section 4: `status` kept, `echo` (the target plus a small number unique to each
    row) excluded by the screen: the stop of D69 names `echo`."""
    from predictable_professor import errors

    frame = r.unique_copy(r.few_valued_with_copy(600, seed=81), name="echo")
    assert _precondition_some_holdout_row_agrees(frame, ["c1", "c2", "status"]), (
        "precondition: on the build's split some holdout row agrees with a training row "
        "in c1, c2 and status")
    err = r.raised(frame, roles={"status": "feature"}, duplicates="group", **SAID)
    assert isinstance(err, errors.HoldoutCopiesError), f"{type(err).__name__}: {err}"
    assert "echo" in str(err), str(err)


def test_step_8a_compares_a_kept_leak_like_any_feature():
    """Section 4: every later step treats the kept column as a feature, step 8a among
    them. Every row is written twice; `kept` is the class times 10 plus 0 in one copy and
    1 in the other, so the twins differ in it. Kept, no holdout row has a copy; excluded
    by the screen, the twins are copies."""
    base = p.noise_frame(200, seed=82)
    twice = pd.concat([base, base], ignore_index=True)
    twice.insert(4, "kept", twice["y"].to_numpy() * 10 + np.repeat([0, 1], 200))
    order = np.random.default_rng(83).permutation(len(twice))
    frame = twice.iloc[order].reset_index(drop=True)
    assert _precondition_some_holdout_row_agrees(frame, ["n1", "n2", "n3", "n4", "y"]), (
        "precondition: on the build's split some holdout row has its twin among the "
        "training rows")

    plain = r.run(frame, duplicates="keep", **SAID)
    assert r.record(plain, "kept")["reason"] == "suspected_leak"
    assert plain.to_dict()["validation"]["n_holdout_copies"] > 0

    result = r.run(frame, roles={"kept": "feature"}, **SAID)
    rec = r.record(result, "kept")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec
    # Section 11.1 (D91): a kept leak that is not an overruled column is compared.
    assert r.naming(result, "kept", r.ROLE_OVERRIDDEN) == []
    assert result.to_dict()["validation"]["n_holdout_copies"] == 0
    r.assert_reconciles(result, frame)


# --------------------------------------------------------------- the output

def test_input_roles_is_in_the_order_of_the_tables_columns(tmp_path):
    """Section 5: the mapping as passed, keys in file order; the file and the object
    agree."""
    frame = r.leak_reg(300, seed=84)
    frame.insert(0, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    roles = {"copy_a": "feature", "f2": "excluded", "row_id": "feature"}
    out = tmp_path / "out"
    result = r.run(frame, roles=roles, out_dir=out, **SAID)
    assert list(r.input_roles(result)) == ["row_id", "f2", "copy_a"]
    assert r.input_roles(result) == roles
    r.assert_files_match(result, out)
    r.assert_reconciles(result, frame)


def test_input_roles_is_an_empty_object_when_nothing_is_passed(tmp_path):
    out = tmp_path / "out"
    result = r.run(r.leak_reg(300, seed=85), out_dir=out, **SAID)
    assert r.input_roles(result) == {}
    assert h.load_json_strict(out / "profile.json")["input"]["roles"] == {}
    r.assert_reconciles(result)


def test_no_features_lists_a_caller_excluded_column_with_its_reason():
    """Section 5: the message of `no_features` lists every excluded column with its reason,
    `excluded_by_caller` among them."""
    from predictable_professor import errors

    frame = r.signal_reg(300, seed=86, n_noise=1)
    frame.insert(0, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    err = r.raised(frame, roles={"f1": "excluded", "f2": "excluded"}, **SAID)
    assert isinstance(err, errors.NoFeaturesError), f"{type(err).__name__}: {err}"
    message = str(err)
    for needed in ("f1", "f2", r.BY_CALLER, "row_id", "id_like"):
        assert needed in message, (needed, message)
