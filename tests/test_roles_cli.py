"""CP12 contract section 2, the command line: `--role COLUMN=ROLE`, any number of times
(D90 point 1, ruling (c)).

The value is cut at its last equals sign. A value with no equals sign, an empty column
name, a role other than `feature` or `excluded`, and one column given two different roles
are refused when the command line is parsed, exit 2. The same column twice with the same
role is one statement. Everything else is the function's: an `InputError` and
`column_not_found` and `role_override_refused` are exit 3 with the one line
`error: <code>: <message>` (spec 2.2).
"""
import numpy as np
import pytest

import cp3_helpers as c
import cp12_helpers as r
import cp7_helpers as s
import mlp_helpers as h

SAID_FLAGS = ["--no-time-order", "--no-entities"]


def _table(n=200, seed=0):
    return r.signal_reg(n, seed=seed, n_noise=2)


def test_role_may_be_given_any_number_of_times(tmp_path):
    """Two `--role` given in the reverse of file order: both applied, `input.roles` in
    file order."""
    frame = _table(seed=21)
    proc, out, _ = r.run_cli(tmp_path, frame, "y", *SAID_FLAGS,
                             "--role", "f3=excluded", "--role", "f1=excluded")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["roles"] == {"f1": "excluded", "f3": "excluded"}
    assert list(doc["input"]["roles"]) == ["f1", "f3"]
    by_name = {rec["name"]: rec for rec in doc["columns"]}
    for name in ("f1", "f3"):
        assert (by_name[name]["role"], by_name[name]["reason"]) == ("excluded", r.BY_CALLER)
    assert by_name["f2"]["role"] == "feature"


def test_no_role_writes_an_empty_object(tmp_path):
    proc, out, _ = r.run_cli(tmp_path, _table(seed=22), "y", *SAID_FLAGS)
    assert proc.returncode == 0, proc.stderr
    assert h.load_json_strict(out / "profile.json")["input"]["roles"] == {}


def test_the_value_is_cut_at_its_last_equals_sign(tmp_path):
    """`--role a=b=excluded` names the column `a=b` (M88 is guarded in
    `test_guard_roles.py`). A column `a` beside it is untouched."""
    frame = _table(seed=23)
    rng = np.random.default_rng(23)
    frame.insert(0, "a=b", rng.normal(size=len(frame)))
    frame.insert(0, "a", rng.normal(size=len(frame)))
    proc, out, _ = r.run_cli(tmp_path, frame, "y", *SAID_FLAGS, "--role", "a=b=excluded")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["roles"] == {"a=b": "excluded"}
    by_name = {rec["name"]: rec for rec in doc["columns"]}
    assert (by_name["a=b"]["role"], by_name["a=b"]["reason"]) == ("excluded", r.BY_CALLER)
    assert by_name["a"]["role"] == "feature"


REFUSED_AT_PARSE = {
    "no_equals_sign": ["--role", "f1"],
    "empty_name": ["--role", "=excluded"],
    "empty_role": ["--role", "f1="],
    "role_Feature": ["--role", "f1=Feature"],
    "role_EXCLUDED": ["--role", "f1=EXCLUDED"],
    "role_target": ["--role", "f1=target"],
    "role_time": ["--role", "f1=time"],
    "role_group": ["--role", "f1=group"],
    "two_roles_for_one_column": ["--role", "f1=feature", "--role", "f1=excluded"],
}


@pytest.mark.parametrize("case", list(REFUSED_AT_PARSE))
def test_each_refusal_of_the_parser_is_exit_2_and_writes_nothing(case, tmp_path):
    proc, out, _ = r.run_cli(tmp_path, _table(seed=24), "y", *SAID_FLAGS,
                             *REFUSED_AT_PARSE[case])
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out) == []


def test_the_parser_refuses_before_the_file_is_read(tmp_path):
    """Refused when the command line is parsed: a file that does not exist is not what
    stops it."""
    out = tmp_path / "out"
    proc = s.run_cli(["profile", "--data", tmp_path / "no_such.csv", "--target", "y",
                      "--out", out, *SAID_FLAGS, "--role", "f1=Feature"])
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out) == []


def test_the_same_column_twice_with_the_same_role_is_one_statement(tmp_path):
    proc, out, _ = r.run_cli(tmp_path, _table(seed=25), "y", *SAID_FLAGS,
                             "--role", "f2=excluded", "--role", "f2=excluded")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["roles"] == {"f2": "excluded"}


@pytest.mark.parametrize("value", ["y=feature", "y=excluded"])
def test_a_role_for_the_target_is_the_functions_input_error(value, tmp_path):
    proc, out, _ = r.run_cli(tmp_path, _table(seed=26), "y", *SAID_FLAGS, "--role", value)
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    code, _ = r.error_line(proc)
    assert code == "input_error", proc.stderr
    assert h.files_in(out) == []


def test_a_role_for_the_time_column_is_the_functions_input_error(tmp_path):
    frame = _table(seed=27)
    frame.insert(0, "date", h.dates(len(frame)).strftime("%Y-%m-%d"))
    proc, out, _ = r.run_cli(tmp_path, frame, "y", "--time-col", "date", "--no-entities",
                             "--role", "date=excluded")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    assert r.error_line(proc)[0] == "input_error", proc.stderr
    assert h.files_in(out) == []


def test_a_column_that_is_not_in_the_file_is_column_not_found(tmp_path):
    proc, out, _ = r.run_cli(tmp_path, _table(seed=28), "y", *SAID_FLAGS,
                             "--role", "f9=excluded")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    code, message = r.error_line(proc)
    assert code == "column_not_found", proc.stderr
    assert "f9" in message, message
    assert h.files_in(out) == []


def test_a_refused_override_is_exit_3(tmp_path):
    """F47 by the command line: a date in ISO text forced in stops the run."""
    frame = r.codes_clf(300, seed=29)
    proc, out, _ = r.run_cli(tmp_path, frame, "y", *SAID_FLAGS, "--role", "opened=feature")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    code, message = r.error_line(proc)
    assert code == r.REFUSED, proc.stderr
    assert "'opened'" in message and "datetime" in message, message
    assert h.files_in(out) == []


def test_the_command_line_and_the_function_agree(tmp_path):
    """The command line is a thin wrapper: the same roles give the same `profile.json`."""
    import predictable_professor

    frame = r.codes_clf(300, seed=30)
    proc, out, data = r.run_cli(tmp_path, frame, "y", *SAID_FLAGS,
                                "--role", "row_id=feature", "--role", "f2=excluded")
    assert proc.returncode == 0, proc.stderr
    on_disk = h.load_json_strict(out / "profile.json")
    result = predictable_professor.profile(str(data), "y", profile="fast", n_jobs=1, seed=0,
                                           time_col=False, group_col=False,
                                           roles={"row_id": "feature", "f2": "excluded"})
    assert h.without(on_disk, "meta.timing") == h.without(h.plain(result.to_dict()),
                                                           "meta.timing")


def test_the_summary_has_a_line_for_each_new_warning(tmp_path):
    """Section 5: the console summary shows the two new codes as it shows every code."""
    frame = r.codes_clf(300, seed=31)
    frame.insert(2, "copy_a", frame["y"].to_numpy() * 7 + 2)
    proc, out, _ = r.run_cli(tmp_path, frame, "y", *SAID_FLAGS,
                             "--role", "row_id=feature", "--role", "copy_a=feature")
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    codes = [(w["code"], w["column"]) for w in doc["warnings"]]
    assert (r.ROLE_OVERRIDDEN, "row_id") in codes, codes
    assert (r.LEAK_OVERRIDDEN, "copy_a") in codes, codes
    assert c.unmatched_warning_lines(doc["warnings"], proc.stdout) == [], proc.stdout


def test_help_exits_0_and_names_role():
    proc = h.run_cli(["profile", "--help"], as_given=True)
    assert proc.returncode == 0, proc.stderr
    assert "--role" in proc.stdout, proc.stdout
    proc = h.run_cli(["--help"], as_given=True)
    assert proc.returncode == 0, proc.stderr
