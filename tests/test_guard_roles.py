"""CP12 contract section 9: one guard for each small fault M82 to M93, each written to fail
on exactly that fault, and a second guard by another route where one can be had (D90).

All twelve live in this file. Where a test in another file of the pass also holds a
fault, it is named in the docstring of the guard (for the mutation check's table).
"""
import types

import numpy as np
import pandas as pd

import cp12_helpers as r
import cp5_helpers as p
import cp7_helpers as s
import mlp_helpers as h

SAID = r.SAID


# --------------------------------------------------------------------- M82

def test_m82_input_roles_is_in_file_order_not_in_the_order_passed():
    """M82: keys passed in the reverse of file order are written in file order. Also held
    by `test_roles_screen.py::test_input_roles_is_in_the_order_of_the_tables_columns` and
    `test_roles_cli.py::test_role_may_be_given_any_number_of_times`."""
    frame = r.signal_reg(200, seed=101, n_noise=3)
    result = r.run(frame, roles={"f4": "excluded", "f2": "excluded", "f1": "feature"},
                   **SAID)
    assert list(r.input_roles(result)) == ["f1", "f2", "f4"]


def test_m82_a_mapping_passed_out_of_order_is_written_in_file_order():
    """M82, second route: a read-only mapping whose order is neither file order nor sorted
    order."""
    frame = r.signal_reg(200, seed=102, n_noise=3)
    frame = frame[["f3", "f1", "f4", "f2", "y"]]
    passed = types.MappingProxyType({"f2": "excluded", "f3": "feature", "f4": "excluded"})
    result = r.run(frame, roles=passed, **SAID)
    assert list(r.input_roles(result)) == ["f3", "f4", "f2"]


# --------------------------------------------------------------------- M83

def test_m83_a_date_column_excluded_by_the_caller_keeps_its_own_reason():
    """M83: the rules exclude it anyway, so the tool's own reason stands. Also held by
    `test_roles_step5.py::test_a_column_the_rules_exclude_anyway_is_unchanged` and
    `::test_a_date_column_the_caller_also_excludes_is_still_named`."""
    frame = r.codes_clf(300, seed=103)
    result = r.run(frame, roles={"opened": "excluded"}, **SAID)
    rec = r.record(result, "opened")
    assert (rec["role"], rec["reason"]) == ("excluded", "datetime"), rec
    assert len(r.naming(result, "opened", r.DATE_UNDECLARED)) == 1


def test_m83_an_identifier_excluded_by_the_caller_keeps_id_like():
    """M83, second route: rule 8b's reason, and the record as it was."""
    frame = r.codes_clf(300, seed=104)
    plain = r.run(frame, **SAID)
    result = r.run(frame, roles={"row_id": "excluded", "batch": "excluded"}, **SAID)
    assert r.record(result, "row_id")["reason"] == "id_like"
    assert r.record(result, "row_id") == r.record(plain, "row_id")
    assert r.record(result, "batch") == r.record(plain, "batch")


# --------------------------------------------------------------------- M84

def test_m84_a_whole_number_identifier_forced_in_is_warned_about():
    """M84: one `role_overridden` warning holding `id_like` and `roles`. Also held by
    `test_roles_step5.py::test_f46_codes_forced_in_are_numeric_features`."""
    frame = r.codes_clf(300, seed=105)
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    found = r.naming(result, "row_id", r.ROLE_OVERRIDDEN)
    assert len(found) == 1, r.warnings(result)
    assert "id_like" in found[0]["message"] and "roles" in found[0]["message"], found


def test_m84_a_shuffled_identifier_with_gaps_forced_in_is_warned_about():
    """M84, second route: an identifier caught by the clause of D74 (rows shuffled, a few
    missing), as a float column."""
    rng = np.random.default_rng(106)
    frame = r.signal_reg(300, seed=106, n_noise=1)
    ids = rng.permutation(np.arange(5000, 5310))[:300].astype(float)
    frame.insert(0, "record_id", ids)
    assert r.record(r.run(frame, **SAID), "record_id")["reason"] == "id_like"
    result = r.run(frame, roles={"record_id": "feature"}, **SAID)
    assert r.record(result, "record_id")["role"] == "feature"
    found = r.naming(result, "record_id", r.ROLE_OVERRIDDEN)
    assert len(found) == 1 and "id_like" in found[0]["message"], r.warnings(result)


# --------------------------------------------------------------------- M85

def test_m85_a_text_identifier_forced_in_stops_the_run():
    """M85: rule 6b is still asked: free text, `role_override_refused`. Also held by
    `test_roles_step5.py::test_a_text_identifier_cannot_be_forced_in` and
    `::test_every_reason_of_a_refusal[code]`."""
    frame = r.signal_reg(300, seed=107, n_noise=1)
    frame.insert(0, "account", r.text_ids(len(frame), prefix="AC"))
    err = r.raised(frame, roles={"account": "feature"}, **SAID)
    assert err.code == r.REFUSED, f"{type(err).__name__}: {err}"
    assert "'account'" in str(err) and "free_text" in str(err), str(err)


def test_m85_the_step_function_refuses_a_text_identifier_too():
    """M85, second route: `stages.column_roles`, which `profile()` uses."""
    from predictable_professor import errors, stages

    frame = r.signal_reg(300, seed=108, n_noise=1)
    frame.insert(1, "account", r.text([f"x{k:04d}-{k % 7}" for k in range(len(frame))]))
    err = r.raised_any(lambda: stages.column_roles(frame, "y", roles={"account": "feature"}))
    assert isinstance(err, errors.RoleOverrideError), f"{type(err).__name__}: {err}"


# --------------------------------------------------------------------- M86

def test_m86_the_statement_is_asked_for_before_the_refusal():
    """M86: with `time_col=None` the error is `time_order_undeclared`. Also held by
    `test_roles_step5.py::test_the_statements_are_asked_for_before_the_refusal`."""
    frame = r.codes_clf(300, seed=109)
    err = r.raised(frame, roles={"opened": "feature"}, time_col=None, group_col=False)
    assert err.code == "time_order_undeclared", f"{type(err).__name__}: {err}"


def test_m86_entities_are_asked_for_before_the_refusal():
    """M86, second route: time order stated, entities unsaid."""
    frame = r.signal_reg(300, seed=110, n_noise=1)
    frame.insert(0, "seven", np.full(len(frame), 7, dtype=np.int64))
    err = r.raised(frame, roles={"seven": "feature"}, time_col=False, group_col=None)
    assert err.code == "entities_undeclared", f"{type(err).__name__}: {err}"


# --------------------------------------------------------------------- M87

def test_m87_a_key_that_is_the_target_is_an_input_error():
    """M87. Also held by `test_roles_argument.py::test_an_invalid_roles_is_an_input_error`
    (cases `target_*`) and `test_roles_cli.py::test_a_role_for_the_target_is_the_functions_input_error`."""
    from predictable_professor import errors

    err = r.raised(r.signal_reg(200, seed=111), roles={"y": "feature"}, **SAID)
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"


def test_m87_the_target_beside_a_valid_key_on_the_command_line(tmp_path):
    """M87, second route: the command line passes it to the function, exit 3."""
    proc, out, _ = r.run_cli(tmp_path, r.signal_reg(200, seed=112), "y", "--no-time-order",
                             "--no-entities", "--role", "f2=excluded", "--role", "y=excluded")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    assert r.error_line(proc)[0] == "input_error", proc.stderr
    assert h.files_in(out) == []


# --------------------------------------------------------------------- M88

def test_m88_the_command_line_cuts_at_the_last_equals_sign(tmp_path):
    """M88: `--role a=b=excluded` names `a=b`; cut at the first sign it would be the role
    `b=excluded` and refused. Also held by
    `test_roles_cli.py::test_the_value_is_cut_at_its_last_equals_sign`."""
    frame = r.signal_reg(200, seed=113)
    frame.insert(0, "a=b", np.random.default_rng(113).normal(size=len(frame)))
    proc, out, _ = r.run_cli(tmp_path, frame, "y", "--no-time-order", "--no-entities",
                             "--role", "a=b=excluded")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["roles"] == {"a=b": "excluded"}


def test_m88_a_name_with_two_equals_signs_forced_in(tmp_path):
    """M88, second route: the column `id=x=1` (a whole-number identifier) forced in."""
    frame = r.signal_reg(200, seed=114)
    frame.insert(0, "id=x=1", np.arange(1, len(frame) + 1, dtype=np.int64))
    proc, out, _ = r.run_cli(tmp_path, frame, "y", "--no-time-order", "--no-entities",
                             "--role", "id=x=1=feature")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["roles"] == {"id=x=1": "feature"}
    rec = {c["name"]: c for c in doc["columns"]}["id=x=1"]
    assert rec["role"] == "feature", rec


# --------------------------------------------------------------------- M89

def test_m89_a_kept_leak_gets_no_suspected_leak_warning():
    """M89. Also held by `test_roles_screen.py::test_a_leak_forced_in_stays_a_feature_and_keeps_its_verdict`
    and `::test_f44_a_kept_leak_keeps_the_screens_verdict`."""
    result = r.run(r.leak_reg(300, seed=115), roles={"copy_a": "feature"}, **SAID)
    assert r.naming(result, "copy_a", r.SUSPECTED) == []
    assert [w["column"] for w in r.of_code(result, r.SUSPECTED)] == ["copy_b"]


def test_m89_a_kept_missing_by_class_column_gets_no_suspected_leak_warning():
    """M89, second route: rule 1 in a classification."""
    frame = h.clf_frame(300, seed=116)
    y = frame["y"].to_numpy()
    frame.insert(1, "refund", np.where(y == 1, np.random.default_rng(116)
                                       .uniform(1, 9, size=len(y)), np.nan))
    result = r.run(frame, roles={"refund": "feature"}, **SAID)
    assert r.record(result, "refund")["leak_rule"] == "missing_by_class"
    assert r.of_code(result, r.SUSPECTED) == []
    assert [w["column"] for w in r.of_code(result, r.LEAK_OVERRIDDEN)] == ["refund"]


# --------------------------------------------------------------------- M90

def test_m90_under_group_a_kept_leak_causes_no_stop():
    """M90: the stop of D69 is for a column the screen excludes. Also held by
    `test_roles_screen.py::test_under_group_a_kept_leak_causes_no_stop`."""
    frame = r.few_valued_with_copy(600, seed=117)
    result = r.run(frame, roles={"status": "feature"}, duplicates="group", **SAID)
    assert r.record(result, "status")["leak_rule"] == "predicts_target"


def test_m90_under_group_a_kept_numeric_copy_in_a_regression_causes_no_stop():
    """M90, second route: a regression on two few-valued columns with an exact numeric
    copy of the target; excluded, it stops the run; kept, the run finishes."""
    frame = s.few_valued(600, (4, 4), seed=118)
    frame["y"] = np.random.default_rng(118).normal(size=len(frame))
    frame.insert(2, "copy", 3.0 * frame["y"] + 1.0)
    assert r.raised(frame, duplicates="group", **SAID).code == "holdout_copies_in_training"
    result = r.run(frame, roles={"copy": "feature"}, duplicates="group", **SAID)
    rec = r.record(result, "copy")
    assert (rec["role"], rec["leak_rule"]) == ("feature", "predicts_target"), rec


# --------------------------------------------------------------------- M91

def _twins_in_another_batch(seed):
    """Every row of a noise table twice, the two copies in batches `b0` and `b1`."""
    base = p.noise_frame(200, seed=seed)
    twice = pd.concat([base, base], ignore_index=True)
    twice.insert(4, "batch", r.text(["b0"] * 200 + ["b1"] * 200))
    order = np.random.default_rng(seed + 1).permutation(len(twice))
    return twice.iloc[order].reset_index(drop=True)


def _copies_by_hand(frame, holdout, columns):
    keys = [tuple(row) for row in frame[columns].itertuples(index=False)]
    held = set(holdout)
    training = {keys[i] for i in range(len(frame)) if i not in held}
    return sum(keys[i] in training for i in holdout)


def test_m91_step_8a_does_not_compare_a_caller_excluded_column():
    """M91: rows that are copies in every feature and the target, differing only in the
    excluded `batch`, are counted."""
    frame = _twins_in_another_batch(119)
    result = r.run(frame, roles={"batch": "excluded"}, duplicates="keep", **SAID)
    holdout = h.holdout_rows(result)
    by_hand = _copies_by_hand(frame, holdout, ["n1", "n2", "n3", "n4", "y"])
    assert by_hand > 0, "precondition: on the build's split a holdout row has its twin in training"
    assert result.to_dict()["validation"]["n_holdout_copies"] == by_hand


def test_m91_the_copies_rule_stops_the_run():
    """M91, second route: under `duplicates="error"` the copies stop the run."""
    frame = _twins_in_another_batch(121)
    kept = r.run(frame, roles={"batch": "excluded"}, duplicates="keep", **SAID)
    holdout = h.holdout_rows(kept)
    by_hand = _copies_by_hand(frame, holdout, ["n1", "n2", "n3", "n4", "y"])
    assert by_hand >= 10 and by_hand > 0.01 * len(holdout), (
        "precondition: on the build's split at least 10 and more than 1% of the holdout "
        f"rows have a copy ({by_hand} of {len(holdout)})")
    err = r.raised(frame, roles={"batch": "excluded"}, **SAID)
    assert err.code == "holdout_copies_in_training", f"{type(err).__name__}: {err}"


# --------------------------------------------------------------------- M92

def test_m92_no_warning_where_the_override_changed_nothing():
    """M92. Also held by
    `test_roles_step5.py::test_role_overridden_exactly_where_the_override_changed_the_outcome`."""
    frame = r.mixed(300, seed=122)
    result = r.run(frame, roles={"noise": "feature", "colour": "feature"}, **SAID)
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []


def test_m92_date_numbers_that_rule_2a_does_not_read_as_dates():
    """M92, second route: four quarter ends and a sentinel are no date column (spec step 5,
    rule 2a's table): a numeric feature anyway, so naming it changes nothing."""
    frame = r.signal_reg(300, seed=123, n_noise=1)
    values = [20240331, 20240630, 20240930, 20241231, 99991231]
    frame.insert(0, "quarter", np.array([values[k % 5] for k in range(len(frame))],
                                        dtype=np.int64))
    plain = r.run(frame, **SAID)
    assert r.record(plain, "quarter")["role"] == "feature"
    result = r.run(frame, roles={"quarter": "feature"}, **SAID)
    assert r.of_code(result, r.ROLE_OVERRIDDEN) == []


# --------------------------------------------------------------------- M93

def test_m93_a_role_is_compared_with_regard_to_case():
    """M93. Also held by `test_roles_argument.py::test_an_invalid_roles_is_an_input_error`
    (cases `value-Feature`, `value-FEATURE`, `value-Excluded`)."""
    from predictable_professor import errors

    err = r.raised(r.signal_reg(200, seed=124), roles={"f1": "Feature"}, **SAID)
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"


def test_m93_the_step_function_refuses_a_role_in_capitals():
    """M93, second route: `stages.column_roles`."""
    from predictable_professor import errors, stages

    frame = r.signal_reg(200, seed=125)
    err = r.raised_any(lambda: stages.column_roles(frame, "y", roles={"f2": "EXCLUDED"}))
    assert isinstance(err, errors.InputError), f"{type(err).__name__}: {err}"


# ------------------------------------------------- section 11 (D91): M94 to M97

def _twins_with(column, values_for, seed):
    """Noise `n1` to `n4` and a 0/1 target, every row twice in shuffled order, with
    `column` before the target holding `values_for(n)` in file order."""
    base = p.noise_frame(200, seed=seed)
    twice = pd.concat([base, base], ignore_index=True)
    order = np.random.default_rng(seed + 1).permutation(len(twice))
    frame = twice.iloc[order].reset_index(drop=True)
    frame.insert(4, column, values_for(len(frame), order))
    return frame


NOISE4 = ["n1", "n2", "n3", "n4"]


def _batch_tags(n, order):
    return r.text(np.where(order < n // 2, "b0", "b1"))


def _ids(n, order):
    return np.arange(1, n + 1, dtype=np.int64)


def _same_features_by_hand(frame, columns):
    return int(frame.duplicated(columns, keep=False).sum())


def _assert_no_combination_on_both_sides(result, frame, columns):
    keys = [tuple(row) for row in frame[columns].itertuples(index=False)]
    holdout = set(h.holdout_rows(result))
    held = {keys[i] for i in holdout}
    rest = {keys[i] for i in range(len(frame)) if i not in holdout}
    assert not held & rest, sorted(held & rest)[:5]


def test_m94_under_group_the_sets_leave_out_a_caller_excluded_column():
    """M94: the twins differ only in `batch`, which the caller excluded: they agree in every
    feature, so every row agrees with another (contract sections 3 and 11.1)."""
    frame = _twins_with("batch", _batch_tags, seed=131)
    result = r.run(frame, roles={"batch": "excluded"}, duplicates="group", **SAID)
    v = result.to_dict()["validation"]
    assert v["n_rows_same_features"] == _same_features_by_hand(frame, NOISE4) == len(frame)
    assert v["scheme"] == "grouped"


def test_m94_rule_10_holds_on_the_features_left():
    """M94, second route: no combination of the features is on both sides."""
    frame = _twins_with("batch", _batch_tags, seed=132)
    result = r.run(frame, roles={"batch": "excluded"}, duplicates="group", **SAID)
    _assert_no_combination_on_both_sides(result, frame, NOISE4)


def test_m95_no_bypass_warning_on_a_table_with_no_repeated_rows():
    """M95 (as D91 redefines it): `copies_rule_bypassed` is raised only when the second
    count meets the rule, not whenever a feature is overruled. An identifier forced in on
    a table with no repeated rows: no warning."""
    frame = r.signal_reg(300, seed=133, n_noise=2)
    frame.insert(0, "row_id", np.arange(1, len(frame) + 1, dtype=np.int64))
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    assert len(r.naming(result, "row_id", r.ROLE_OVERRIDDEN)) == 1
    assert r.of_code(result, "copies_rule_bypassed") == []


def test_m95_no_bypass_warning_when_the_second_count_is_nine():
    """M95, second route: exactly 9 holdout rows have a hidden copy (the build's own
    split): fewer than 10, so no warning."""
    import test_roles_copies as cp

    frame, holdout = cp.planted(600, 9, seed=134)
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    assert h.holdout_rows(result) == holdout, "precondition: the build's own split"
    assert cp.second_count(result, frame) == 9
    assert r.of_code(result, "copies_rule_bypassed") == []


def test_m96_date_numbers_forced_in_keep_their_date_warning():
    """M96: under `time_col=False` a column of date numbers forced in gets one
    `date_column_undeclared` warning (contract 11.2). Also held by
    `test_roles_step5.py::test_a_date_column_forced_in_keeps_its_date_warning` and
    `::test_f46_codes_forced_in_are_numeric_features`."""
    frame = r.codes_clf(300, seed=135)
    result = r.run(frame, roles={"batch": "feature"}, **SAID)
    found = r.naming(result, "batch", r.DATE_UNDECLARED)
    assert len(found) == 1, r.warnings(result)
    assert "'batch'" in found[0]["message"] and "excluded" not in found[0]["message"]


def test_m96_eight_digit_text_forced_in_keeps_its_date_warning():
    """M96, second route: dates written as eight digits of text, under the grouped
    scheme."""
    frame = r.codes_clf(300, seed=136)
    frame["batch"] = r.text(frame["batch"].to_numpy())
    frame.insert(0, "who", r.text([f"e{k % 60:02d}" for k in range(len(frame))]))
    result = r.run(frame, roles={"batch": "feature"}, time_col=False, group_col="who")
    assert r.record(result, "batch")["kind"] == "numeric"
    assert len(r.naming(result, "batch", r.DATE_UNDECLARED)) == 1


def test_m97_an_enum_value_is_held_as_plain_text():
    """M97: `input.roles` of the result object holds `str`, not the caller's subclass.
    Also held by `test_roles_argument.py::test_an_enum_value_is_written_as_plain_text`."""
    import enum

    class Role(str, enum.Enum):
        EXCLUDED = "excluded"

    result = r.run(r.signal_reg(200, seed=137), roles={"f2": Role.EXCLUDED}, **SAID)
    ((key, value),) = result.to_dict()["input"]["roles"].items()
    assert type(key) is str and type(value) is str, (type(key), type(value))


def test_m97_a_numpy_string_value_is_held_as_plain_text():
    """M97, second route: a numpy string, key and value."""
    result = r.run(r.signal_reg(200, seed=138), roles={np.str_("f2"): np.str_("feature")},
                   **SAID)
    ((key, value),) = result.to_dict()["input"]["roles"].items()
    assert type(key) is str and type(value) is str, (type(key), type(value))


def test_m98_rows_that_differ_in_the_target_are_not_copies():
    """M98: the second count reads the target. 12 holdout rows take the features of a
    training row of the other class; with the fault they count, and the warning would
    be raised."""
    import test_roles_copies as cp

    frame, holdout = cp.planted(600, 0, seed=139, also=12)
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    assert h.holdout_rows(result) == holdout, "precondition: the build's own split"
    assert cp.count_copies(frame, holdout, ["n1", "n2", "n3"]) == 12
    assert r.of_code(result, "copies_rule_bypassed") == []


def test_m98_the_warning_counts_only_the_copies_that_share_the_target():
    """M98, second route: 12 true copies and 12 of the other class: the message holds 12,
    not 24."""
    import cp8_helpers as e
    import test_roles_copies as cp

    frame, holdout = cp.planted(600, 12, seed=140, also=12)
    result = r.run(frame, roles={"row_id": "feature"}, **SAID)
    assert h.holdout_rows(result) == holdout, "precondition: the build's own split"
    found = r.of_code(result, "copies_rule_bypassed")
    assert len(found) == 1, r.warnings(result)
    numbers = e.whole_numbers_in(found[0]["message"])
    assert 12 in numbers and 24 not in numbers, found[0]["message"]
