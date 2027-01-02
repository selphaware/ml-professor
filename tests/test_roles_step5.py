"""CP12 contract section 3 (step 5: the roles that need no target) and section 6 (the step
function); F43, F46 and F47 (D90 points 2 and 4, rulings (a) and (b)).

Forced out: a column the rules make a feature gets the role `excluded` and the reason
`excluded_by_caller`, keeps the rest of its record and its warnings, and reaches no model;
a column the rules exclude anyway is unchanged. Forced in: rules 2a, 6a and 8b are not
asked; `role_overridden` exactly where the override changed the outcome; where the other
rules still exclude the column, the run stops with `role_override_refused`.
"""
import numpy as np
import pandas as pd
import pytest

import cp12_helpers as r
import cp5_helpers as p
import cp7_helpers as s
import mlp_helpers as h

SAID = r.SAID


def _refusable(n=300, seed=0):
    """`f1` (signal), `f2` (noise) and one column for each way step 5 excludes a column;
    `y` a regression target. The reason each column is excluded with today is in
    `REASONS`; the two columns of `FORCEABLE` are excluded by rules 2a and 8b."""
    rng = np.random.default_rng(seed)
    frame = r.signal_reg(n, seed=seed, n_noise=1)
    y = frame.pop("y")
    frame["empty"] = np.full(n, np.nan)
    frame["infs"] = np.where(rng.random(n) < 0.5, np.inf, -np.inf)
    frame["stamp"] = h.dates(n)
    frame["opened"] = r.iso_days(n)
    frame["money"] = r.text([f"{v:,}" for v in rng.integers(1000, 90000, size=n)])
    frame["seven"] = np.full(n, 7, dtype=np.int64)
    frame["same"] = r.text(["a"] * n)
    frame["notes"] = r.text([f"w{k % 210}" for k in range(n)])
    frame["code"] = r.text_ids(n)
    frame["cplx"] = pd.Series(rng.normal(size=n) + 1j * rng.normal(size=n))
    frame["it's"] = r.text(["b"] * n)
    frame["dtext"] = r.text(r.day_numbers(n, seed=seed + 9))
    frame["shuf"] = rng.permutation(np.arange(1000, 1000 + n)).astype(np.int64)
    frame["y"] = y
    return frame


# The reason each column of `_refusable` is excluded with, and the reason a refusal names
# when it is forced in (the same, but for `code`: with rule 6a not asked, rule 6b).
REASONS = {
    "empty": "all_missing", "infs": "all_missing", "stamp": "datetime",
    "opened": "datetime", "money": "numeric_with_separators", "seven": "constant",
    "same": "constant", "notes": "free_text", "code": "id_like",
    "cplx": "unsupported_type", "it's": "constant", "dtext": "datetime", "shuf": "id_like",
}
REFUSED_AS = {name: reason for name, reason in REASONS.items()
              if name not in ("dtext", "shuf")}
REFUSED_AS["code"] = "free_text"
FORCEABLE = {"dtext": "datetime", "shuf": "id_like"}


@pytest.fixture(scope="module")
def refusable():
    frame = _refusable(seed=51)
    return frame, r.run(frame, **SAID)


def test_the_table_is_what_the_tests_take_it_to_be(refusable):
    """Precondition of the tests below, under the rules as they were before the pass."""
    _, result = refusable
    for name, reason in REASONS.items():
        rec = r.record(result, name)
        assert (rec["role"], rec["reason"]) == ("excluded", reason), rec
    for name in ("f1", "f2"):
        assert r.record(result, name)["role"] == "feature"


# ---------------------------------------------------------------- forced out

def test_f43_a_column_the_caller_excluded_reaches_no_model():
    """F43: `f1` carries the signal. Excluded by the caller, the run is the run of the same
    table without `f1`: the same predictions, headline, models and every other number."""
    frame = r.signal_reg(300, seed=52)
    excluded = r.run(frame, roles={"f1": "excluded"}, **SAID)
    dropped = r.run(frame.drop(columns=["f1"]), **SAID)

    rec = r.record(excluded, "f1")
    assert (rec["role"], rec["reason"], rec["kind"]) == ("excluded", r.BY_CALLER, "numeric")
    assert r.input_roles(excluded) == {"f1": "excluded"}
    assert r.input_roles(dropped) == {}
    # How the shuffles of step 12a are drawn for each column is open (spec 3, "Seeds and
    # threads"): with an excluded column before them a feature's shuffles may differ, as
    # they do beside any excluded column. So the three keys of step 12a and the list they
    # make are not compared; every other number is.
    r.assert_same_run(excluded, dropped, "input.n_columns", "input.roles", "columns",
                      "headline.rests_on")
    open_keys = ("position", "shuffled_score", "shuffled_skill", "skill_fall")
    left = {rec["name"]: {k: v for k, v in rec.items() if k not in open_keys}
            for rec in r.records(excluded) if rec["name"] != "f1"}
    right = {rec["name"]: {k: v for k, v in rec.items() if k not in open_keys}
             for rec in r.records(dropped)}
    assert left == right
    assert not r.naming(excluded, "f1")
    r.assert_reconciles(excluded, frame)


def test_a_caller_excluded_column_is_handed_to_no_model_and_no_step():
    """Section 3: through the recording fakes of `predictable_professor.extensions`."""
    frame = r.mixed(300, seed=53)
    log = h.Log()
    result = r.run(frame, roles={"colour": "excluded", "amount": "excluded"},
                   families=[h.family("rec", log)], steps=[h.step_factory(log)], **SAID)
    assert r.model_fit_count(log) > 0
    assert not r.reaches_models(log, "colour"), sorted(r.model_columns(log))
    assert not r.reaches_models(log, "amount"), sorted(r.model_columns(log))
    assert r.reaches_models(log, "noise")
    r.assert_reconciles(result, frame)


@pytest.mark.parametrize("name", ["amount", "spiky", "colour", "gappy", "f1"])
def test_the_record_and_warnings_are_what_they_would_have_been_as_a_feature(name):
    """Section 3: kind, dtype and the counts kept; `n_imputed` 0; `leak_rule` and the three
    keys of step 12a null; the step 5 warnings that name it kept."""
    frame = r.mixed(300, seed=54)
    plain = r.run(frame, **SAID)
    excluded = r.run(frame, roles={name: "excluded"}, **SAID)
    before, after = r.record(plain, name), r.record(excluded, name)
    assert before["role"] == "feature", before
    assert (after["role"], after["reason"]) == ("excluded", r.BY_CALLER), after
    for key in r.KEPT_AS_FEATURE:
        assert after[key] == before[key], (key, before, after)
    assert after["n_imputed"] == 0, after
    for key in r.NULL_WHEN_EXCLUDED:
        assert after[key] is None, (key, after)
    step5 = ("values_coerced", "infinite_values")
    assert [w for w in r.naming(excluded, name) if w["code"] in step5] == \
        [w for w in r.naming(plain, name) if w["code"] in step5]
    r.assert_reconciles(excluded, frame)


def test_the_counts_of_the_warnings_of_step_5_are_kept():
    frame = r.mixed(300, seed=55)
    result = r.run(frame, roles={"amount": "excluded", "spiky": "excluded"}, **SAID)
    assert r.record(result, "amount")["n_coerced"] == 3
    assert r.record(result, "spiky")["n_infinite"] == 3
    assert [w["code"] for w in r.naming(result, "amount")] == ["values_coerced"]
    assert [w["code"] for w in r.naming(result, "spiky")] == ["infinite_values"]


def test_the_screen_does_not_read_a_column_the_caller_excluded():
    """Section 3: an exact copy of the target excluded by the caller is not screened: no
    `leak_rule`, no warning names it; the other copy is screened as before."""
    frame = r.leak_reg(300, seed=56)
    result = r.run(frame, roles={"copy_a": "excluded"}, **SAID)
    rec = r.record(result, "copy_a")
    assert (rec["role"], rec["reason"], rec["leak_rule"]) == ("excluded", r.BY_CALLER, None)
    assert r.naming(result, "copy_a") == []
    other = r.record(result, "copy_b")
    assert (other["reason"], other["leak_rule"]) == ("suspected_leak", "predicts_target")
    r.assert_reconciles(result, frame)


@pytest.mark.parametrize("name", list(REASONS))
def test_a_column_the_rules_exclude_anyway_is_unchanged(name, refusable):
    """Section 3 and ruling (a): the record keeps the tool's own reason and its warnings;
    nothing else moves but `input.roles`."""
    frame, plain = refusable
    result = r.run(frame, roles={name: "excluded"}, **SAID)
    assert r.record(result, name) == r.record(plain, name)
    assert r.record(result, name)["reason"] == REASONS[name]
    assert r.input_roles(result) == {name: "excluded"}
    r.assert_same_run(plain, result, "input.roles")
    r.assert_reconciles(result, frame)


def test_a_date_column_the_caller_also_excludes_is_still_named():
    """Section 3: still `datetime`, still named by `date_column_undeclared`, and by the
    message of `time_order_undeclared`."""
    frame = r.codes_clf(300, seed=57)
    roles = {"opened": "excluded", "batch": "excluded"}
    result = r.run(frame, roles=roles, **SAID)
    for name in ("opened", "batch"):
        rec = r.record(result, name)
        assert (rec["role"], rec["reason"]) == ("excluded", "datetime"), rec
        assert [w["code"] for w in r.naming(result, name)] == [r.DATE_UNDECLARED]
    err = r.raised(frame, roles=roles, time_col=None, group_col=False)
    assert err.code == "time_order_undeclared", err.code
    assert "'opened'" in str(err) and "'batch'" in str(err), str(err)


# ----------------------------------------------------------------- forced in

def test_f46_codes_forced_in_are_numeric_features():
    """F46: dates written YYYYMMDD as numbers and a whole-number identifier, forced in, are
    numeric features (rules 3 and 8c), each with one `role_overridden` warning holding the
    reason the rule would have given and the word `roles`; they reach the models."""
    frame = r.codes_clf(300, seed=58)
    log = h.Log()
    result = r.run(frame, roles={"batch": "feature", "row_id": "feature"},
                   families=[h.family("rec", log)], **SAID)
    for name, reason in (("batch", "datetime"), ("row_id", "id_like")):
        rec = r.record(result, name)
        assert (rec["role"], rec["kind"], rec["reason"]) == ("feature", "numeric", None), rec
        found = r.naming(result, name, r.ROLE_OVERRIDDEN)
        assert len(found) == 1, r.warnings(result)
        assert reason in found[0]["message"] and "roles" in found[0]["message"], found
        assert r.reaches_models(log, name), sorted(r.model_columns(log))
    assert len(r.of_code(result, r.ROLE_OVERRIDDEN)) == 2
    # Section 11.2 (D91): the date-number column forced in is still named as a date.
    assert len(r.naming(result, "batch", r.DATE_UNDECLARED)) == 1
    assert r.naming(result, "row_id", r.DATE_UNDECLARED) == []
    rec = r.record(result, "opened")
    assert (rec["role"], rec["reason"]) == ("excluded", "datetime"), rec
    assert len(r.naming(result, "opened", r.DATE_UNDECLARED)) == 1
    assert not r.reaches_models(log, "opened")
    # Section 11.5 (D91): no rows are repeated, so no copies_rule_bypassed.
    assert r.of_code(result, "copies_rule_bypassed") == []
    r.assert_reconciles(result, frame)


def test_eight_digit_text_forced_in_is_numeric_with_coercion(refusable):
    """Section 3: as eight-digit text a column of dates is numeric by rule 5 and 8c."""
    frame, _ = refusable
    result = r.run(frame, roles={"dtext": "feature"}, **SAID)
    rec = r.record(result, "dtext")
    assert (rec["role"], rec["kind"], rec["reason"]) == ("feature", "numeric", None), rec
    assert rec["n_coerced"] == 0, rec
    found = r.naming(result, "dtext", r.ROLE_OVERRIDDEN)
    assert len(found) == 1 and "datetime" in found[0]["message"], found
    # Section 11.2 (D91): still named as a date under time_col=False.
    assert len(r.naming(result, "dtext", r.DATE_UNDECLARED)) == 1


def test_a_shuffled_identifier_forced_in_is_a_numeric_feature(refusable):
    """Rule 8b's clause of D74 is not asked either."""
    frame, _ = refusable
    result = r.run(frame, roles={"shuf": "feature"}, **SAID)
    rec = r.record(result, "shuf")
    assert (rec["role"], rec["kind"], rec["reason"]) == ("feature", "numeric", None), rec
    found = r.naming(result, "shuf", r.ROLE_OVERRIDDEN)
    assert len(found) == 1, r.warnings(result)
    assert "id_like" in found[0]["message"] and "roles" in found[0]["message"], found


def test_role_overridden_exactly_where_the_override_changed_the_outcome():
    """Section 3: a column the rules would have made a feature anyway gets no warning."""
    frame = r.mixed(300, seed=59)
    frame.insert(1, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    anyway = {name: "feature" for name in ("f1", "noise", "colour", "amount", "spiky",
                                           "gappy")}
    result = r.run(frame, roles=anyway, **SAID)
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []
    plain = r.run(frame, **SAID)
    r.assert_same_run(plain, result, "input.roles")

    result = r.run(frame, roles={**anyway, "row_id": "feature"}, **SAID)
    assert [w["column"] for w in r.of_code(result, r.ROLE_OVERRIDDEN)] == ["row_id"]
    assert r.of_code(result, "copies_rule_bypassed") == []
    r.assert_reconciles(result, frame)


def test_a_text_identifier_cannot_be_forced_in(refusable, tmp_path):
    """Ruling (b): with rule 6a not asked, rule 6b reads it as free text and the run
    stops."""
    from predictable_professor import errors

    frame, _ = refusable
    out = tmp_path / "out"
    err = r.raised(frame, roles={"code": "feature"}, out_dir=out, **SAID)
    assert isinstance(err, errors.RoleOverrideError), f"{type(err).__name__}: {err}"
    assert "'code'" in str(err) and "free_text" in str(err), str(err)
    assert h.files_in(out) == []


def test_the_error_class_and_its_code():
    from predictable_professor import errors

    assert issubclass(errors.RoleOverrideError, errors.ProfileError)
    assert errors.RoleOverrideError.code == r.REFUSED


@pytest.mark.parametrize("name", list(REFUSED_AS))
def test_every_reason_of_a_refusal(name, refusable, tmp_path):
    """Section 3: rules 1, 2, 4, 4a, 6, 6b, 7, 8 and 8a still exclude the column: the run
    stops, the message naming the column as Python's `repr` writes it and its reason;
    nothing is written."""
    from predictable_professor import errors

    frame, _ = refusable
    out = tmp_path / "out"
    err = r.raised(frame, roles={name: "feature"}, out_dir=out, **SAID)
    assert isinstance(err, errors.RoleOverrideError), f"{type(err).__name__}: {err}"
    assert err.code == r.REFUSED
    message = str(err)
    assert repr(name) in message, message
    assert REFUSED_AS[name] in message, message
    assert h.files_in(out) == []


def test_f47_a_date_column_in_text_forced_in_stops():
    """F47: an override is not honoured whatever the other rules say: a date in ISO text
    is not made a categorical feature."""
    from predictable_professor import errors

    frame = r.codes_clf(300, seed=60)
    err = r.raised(frame, roles={"opened": "feature"}, **SAID)
    assert isinstance(err, errors.RoleOverrideError), f"{type(err).__name__}: {err}"
    assert "'opened'" in str(err) and "datetime" in str(err), str(err)


def test_several_refused_columns_are_named_in_file_order(refusable):
    frame, _ = refusable
    names = ["notes", "money", "empty", "cplx", "it's", "stamp"]
    err = r.raised(frame, roles={name: "feature" for name in names}, **SAID)
    assert err.code == r.REFUSED, f"{type(err).__name__}: {err}"
    message = str(err)
    in_file_order = [col for col in frame.columns if col in names]
    places = [message.find(repr(col)) for col in in_file_order]
    assert all(place >= 0 for place in places), (in_file_order, message)
    assert places == sorted(places), (in_file_order, message)
    for name in names:
        assert REFUSED_AS[name] in message, (name, message)


# ------------------------------------------------------------ order of errors

@pytest.mark.parametrize("said,code", [
    ({"time_col": None, "group_col": None}, "time_order_undeclared"),
    ({"time_col": None, "group_col": False}, "time_order_undeclared"),
    ({"time_col": False, "group_col": None}, "entities_undeclared"),
], ids=["both_unsaid", "time_unsaid", "entities_unsaid"])
def test_the_statements_are_asked_for_before_the_refusal(said, code, refusable):
    frame, _ = refusable
    err = r.raised(frame, roles={"opened": "feature"}, **said)
    assert err.code == code, f"{type(err).__name__}: {err}"


def test_the_errors_of_steps_1_to_4_come_before_the_refusal(refusable):
    frame, _ = refusable
    refused = {"opened": "feature"}
    err = r.raised(frame, target="nope", roles=refused, **SAID)
    assert err.code == "column_not_found", f"{type(err).__name__}: {err}"
    err = r.raised(frame, roles={**refused, "f9": "excluded"}, **SAID)
    assert err.code == "column_not_found", f"{type(err).__name__}: {err}"
    assert "f9" in str(err)
    err = r.raised(frame.iloc[:60].reset_index(drop=True), roles=refused, **SAID)
    assert err.code == "too_few_rows", f"{type(err).__name__}: {err}"
    twin = pd.concat([frame[["f1", "opened"]], frame[["f1", "y"]]], axis=1)
    twin.columns = ["f1", "opened", "f1", "y"]
    err = r.raised(twin, roles=refused, **SAID)
    assert err.code == "duplicate_columns", f"{type(err).__name__}: {err}"


def _colliding(n=300, seed=0):
    """`colour` with the level `red` beside a numeric column `colour=red`."""
    rng = np.random.default_rng(seed)
    frame = r.signal_reg(n, seed=seed, n_noise=1)
    frame.insert(1, "colour", r.text(rng.choice(["red", "green", "blue"], size=n)))
    frame.insert(2, "colour=red", rng.normal(size=n))
    return frame


def test_the_refusal_comes_before_feature_name_collision():
    frame = _colliding(seed=61)
    frame.insert(0, "code", r.text_ids(len(frame)))
    assert r.raised(frame, **SAID).code == "feature_name_collision"
    err = r.raised(frame, roles={"code": "feature"}, **SAID)
    assert err.code == r.REFUSED, f"{type(err).__name__}: {err}"


def test_the_refusal_comes_before_the_errors_of_later_steps():
    """Before the copies of step 8a and before `no_features`."""
    twice = p.twice(p.noise_frame(200, seed=62))
    twice.insert(0, "code", r.text_ids(len(twice)))
    assert r.raised(twice, **SAID).code == "holdout_copies_in_training"
    err = r.raised(twice, roles={"code": "feature"}, **SAID)
    assert err.code == r.REFUSED, f"{type(err).__name__}: {err}"

    lone = pd.DataFrame({"code": r.text_ids(200), "y": np.random.default_rng(63)
                         .normal(size=200)})
    assert r.raised(lone, **SAID).code == "no_features"
    err = r.raised(lone, roles={"code": "feature"}, **SAID)
    assert err.code == r.REFUSED, f"{type(err).__name__}: {err}"


# ------------------------------------------------- the statements' messages

def test_the_message_of_time_order_undeclared_still_names_a_date_column_forced_in():
    """Section 11.2 (D91; it withdraws the paragraph of section 3 this test first held): a
    column of date numbers forced in is named among the date columns, in file order."""
    frame = r.codes_clf(300, seed=64)
    err = r.raised(frame, time_col=None, group_col=False)
    assert "'batch'" in str(err) and "'opened'" in str(err), str(err)
    err = r.raised(frame, roles={"batch": "feature"}, time_col=None, group_col=False)
    assert err.code == "time_order_undeclared", f"{type(err).__name__}: {err}"
    message = str(err)
    assert "'batch'" in message and "'opened'" in message, message
    assert message.index("'batch'") < message.index("'opened'"), message


# --------------------------------------------------------- the collision rule

@pytest.mark.parametrize("name", ["colour=red", "colour"])
def test_a_caller_excluded_column_is_not_compared_for_collisions(name):
    frame = _colliding(seed=65)
    assert r.raised(frame, **SAID).code == "feature_name_collision"
    result = r.run(frame, roles={name: "excluded"}, **SAID)
    assert r.record(result, name)["reason"] == r.BY_CALLER
    r.assert_reconciles(result, frame)


def test_a_column_forced_in_is_compared_for_collisions():
    frame = _colliding(seed=66)
    frame["colour=red"] = np.arange(1, len(frame) + 1, dtype=np.int64)
    result = r.run(frame, **SAID)
    assert r.record(result, "colour=red")["reason"] == "id_like"
    err = r.raised(frame, roles={"colour=red": "feature"}, **SAID)
    assert err.code == "feature_name_collision", f"{type(err).__name__}: {err}"
    assert "colour=red" in str(err), str(err)


# ---------------------------------------------------------- the step function

def _step_table(seed=0):
    frame = r.mixed(300, seed=seed)
    codes = r.codes_clf(300, seed=seed + 1)
    for name in ("batch", "row_id", "opened"):
        frame.insert(len(frame.columns) - 1, name, codes[name].to_numpy())
    return frame


STEP_ROLES = {"row_id": "feature", "batch": "feature", "colour": "excluded",
              "amount": "excluded", "opened": "excluded"}


def test_profile_and_the_step_function_agree():
    """Section 6: `stages.column_roles(..., roles=...)` applies section 3, as `profile()`
    does."""
    from predictable_professor import stages

    frame = _step_table(seed=67)
    roles_frame = stages.column_roles(frame, "y", roles=STEP_ROLES)
    assert isinstance(roles_frame, pd.DataFrame)
    by_step = h.records(roles_frame)
    result = r.run(frame, roles=STEP_ROLES, **SAID)
    by_run = r.records(result)
    assert [rec["name"] for rec in by_step] == [rec["name"] for rec in by_run]
    for a, b in zip(by_step, by_run):
        assert {k: a[k] for k in r.STEP5_KEYS} == {k: b[k] for k in r.STEP5_KEYS}, (a, b)
        assert a["leak_rule"] is None and a["n_imputed"] == 0, a
    step = {rec["name"]: rec for rec in by_step}
    assert (step["row_id"]["role"], step["row_id"]["kind"]) == ("feature", "numeric")
    assert (step["batch"]["role"], step["batch"]["kind"]) == ("feature", "numeric")
    assert (step["colour"]["role"], step["colour"]["reason"]) == ("excluded", r.BY_CALLER)
    assert (step["opened"]["role"], step["opened"]["reason"]) == ("excluded", "datetime")


def test_the_step_function_without_roles_is_as_before():
    from predictable_professor import stages

    frame = _step_table(seed=68)
    plain = h.records(stages.column_roles(frame, "y"))
    assert h.records(stages.column_roles(frame, "y", roles=None)) == plain
    assert h.records(stages.column_roles(frame, "y", roles={})) == plain


@pytest.mark.parametrize("roles", [
    [("f1", "excluded")], {"f1": "Feature"}, {1: "feature"}, {"y": "excluded"},
], ids=["list", "Feature", "int_key", "target_key"])
def test_the_step_function_refuses_an_invalid_roles(roles):
    from predictable_professor import errors, stages

    frame = _step_table(seed=69)
    err = r.raised_any(lambda: stages.column_roles(frame, "y", roles=roles))
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"


def test_the_step_function_refuses_a_key_that_is_its_time_or_entity_column():
    from predictable_professor import errors, stages

    frame = _step_table(seed=70)
    frame.insert(0, "who", r.text([f"e{k % 30}" for k in range(len(frame))]))
    err = r.raised_any(lambda: stages.column_roles(frame, "y", time_col="opened",
                                                   roles={"opened": "excluded"}))
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"
    err = r.raised_any(lambda: stages.column_roles(frame, "y", group_col="who",
                                                   roles={"who": "excluded"}))
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"


def test_the_step_function_raises_column_not_found_and_the_refusal():
    from predictable_professor import errors, stages

    frame = _step_table(seed=71)
    err = r.raised_any(lambda: stages.column_roles(frame, "y", roles={"f9": "excluded"}))
    assert isinstance(err, errors.ColumnNotFoundError), f"{type(err).__name__}: {err}"
    assert "f9" in str(err)
    err = r.raised_any(lambda: stages.column_roles(frame, "y", roles={"opened": "feature"}))
    assert isinstance(err, errors.RoleOverrideError), f"{type(err).__name__}: {err}"
    assert "'opened'" in str(err) and "datetime" in str(err), str(err)


# ------------------------------------------- section 11.2: still named as a date

def _date_numbers_table(seed, who=False):
    frame = r.codes_clf(300, seed=seed)
    if who:
        frame.insert(0, "who", r.text([f"e{k % 60:02d}" for k in range(len(frame))]))
    return frame


@pytest.mark.parametrize("scheme", ["random", "grouped"])
def test_a_date_column_forced_in_keeps_its_date_warning(scheme):
    """Section 11.2 (D91): under `time_col=False` exactly one `date_column_undeclared`
    beside exactly one `role_overridden`; the message holds the column's name,
    `time_col=False` and the caveat of the scheme used, and not the word `excluded`."""
    import cp6_helpers as g

    grouped = scheme == "grouped"
    frame = _date_numbers_table(90, who=grouped)
    said = {"time_col": False, "group_col": "who" if grouped else False}
    result = r.run(frame, roles={"batch": "feature"}, **said)
    validation = result.to_dict()["validation"]
    assert validation["scheme"] == scheme, validation["scheme"]
    assert r.record(result, "batch")["role"] == "feature"
    assert len(r.naming(result, "batch", r.ROLE_OVERRIDDEN)) == 1
    found = r.naming(result, "batch", r.DATE_UNDECLARED)
    assert len(found) == 1, r.warnings(result)
    message = str(found[0]["message"])
    assert repr("batch") in message and "time_col=False" in message, message
    assert validation["caveat"] in message, message
    other = g.GROUPED_CAVEAT if scheme == "random" else h.CAVEAT
    assert other not in message, message
    assert "excluded" not in message, message
    r.assert_reconciles(result, frame)


def test_under_a_declared_time_column_no_date_warning_is_raised():
    """Section 11.2: under a declared time column no `date_column_undeclared` warning, for
    the column forced in or any other."""
    frame = _date_numbers_table(91)
    frame.insert(0, "date", h.dates(len(frame)))
    result = r.run(frame, roles={"batch": "feature"}, time_col="date", group_col=False)
    assert r.record(result, "batch")["role"] == "feature"
    assert len(r.naming(result, "batch", r.ROLE_OVERRIDDEN)) == 1
    assert r.of_code(result, r.DATE_UNDECLARED) == []


# --------------------------------------- the full profile and the fast profile's cap

def _forced_both_ways(n, seed):
    frame = r.signal_reg(n, seed=seed, n_noise=2)
    frame.insert(0, "row_id", np.arange(1, n + 1, dtype=np.int64))
    return frame


def _assert_forced_both_ways(result, frame):
    out = r.record(result, "f2")
    assert (out["role"], out["reason"]) == ("excluded", r.BY_CALLER), out
    into = r.record(result, "row_id")
    assert (into["role"], into["kind"], into["reason"]) == ("feature", "numeric", None), into
    assert [w["column"] for w in r.of_code(result, r.ROLE_OVERRIDDEN)] == ["row_id"]
    assert r.of_code(result, "copies_rule_bypassed") == []
    r.assert_reconciles(result, frame)


def test_a_column_forced_out_and_one_forced_in_under_the_full_profile():
    frame = _forced_both_ways(120, seed=92)
    log = h.Log()
    result = r.run(frame, roles={"f2": "excluded", "row_id": "feature"}, profile="full",
                   steps=[h.step_factory(log)], **SAID)
    assert result.to_dict()["meta"]["profile"] == "full"
    assert len(result.models) == 18
    _assert_forced_both_ways(result, frame)
    assert r.reaches_models(log, "row_id") and not r.reaches_models(log, "f2")


def test_a_column_forced_out_and_one_forced_in_under_the_fast_cap_with_entities():
    """The cap keeps whole entities (D70); the overrides are as without it."""
    n = 2400
    frame = _forced_both_ways(n, seed=93)
    frame.insert(1, "who", r.text([f"e{k // 5:03d}" for k in range(n)]))
    log = h.Log()
    result = r.run(frame, roles={"f2": "excluded", "row_id": "feature"},
                   steps=[h.step_factory(log)], time_col=False, group_col="who")
    assert h.rows_of(result)["dropped_row_cap"] > 0, h.rows_of(result)
    assert result.to_dict()["validation"]["scheme"] == "grouped"
    _assert_forced_both_ways(result, frame)
    assert r.reaches_models(log, "row_id") and not r.reaches_models(log, "f2")
