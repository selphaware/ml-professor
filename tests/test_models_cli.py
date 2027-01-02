"""CP13 contract section 2.3: `--models NAME[,NAME...]` and `--max-iter N` (D92), task T90.

Family names separated by commas, no spaces. Refused when the command line is parsed,
exit 2, nothing written: an empty value, an empty item, a name that is not one of the
five, a `--max-iter` that is not a whole number. `forest`, `boosting` or `network` under
`--profile fast` and a whole number below 1 are the function's `InputError`, exit 3, with
the one line `error: input_error: <message>`. A name given twice is one statement.
"""
import pytest

import cp3_helpers as c
import cp7_helpers as s
import cp13_helpers as m
import mlp_helpers as h

SAID_FLAGS = ["--no-time-order", "--no-entities"]


def _table(n=200, seed=0):
    return h.clf_frame(n, seed=seed, n_noise=2)


def _doc(out):
    return h.load_json_strict(out / "profile.json")


def test_models_takes_names_separated_by_commas(tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=31), "y", *SAID_FLAGS, "--models", "linear")
    assert proc.returncode == 0, proc.stderr
    doc = _doc(out)
    assert doc["input"]["models"] == ["linear"]
    assert [r["config"] for r in doc["models"]] == ["linear-0"]


def test_the_families_run_in_the_fixed_order_whatever_order_is_given(tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=32), "y", *SAID_FLAGS,
                             "--models", "tree,linear")
    assert proc.returncode == 0, proc.stderr
    doc = _doc(out)
    assert doc["input"]["models"] == ["linear", "tree"]
    assert [r["config"] for r in doc["models"]] == ["linear-0", "tree-0"]
    assert [w for w in doc["warnings"] if w["code"] == m.LEFT_OUT] == []


def test_a_name_given_twice_is_one_statement(tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=33), "y", *SAID_FLAGS,
                             "--models", "linear,linear")
    assert proc.returncode == 0, proc.stderr
    doc = _doc(out)
    assert doc["input"]["models"] == ["linear"]
    assert [r["config"] for r in doc["models"]] == ["linear-0"]
    left = [w for w in doc["warnings"] if w["code"] == m.LEFT_OUT]
    assert len(left) == 1 and "tree" in left[0]["message"], left


def test_nothing_passed_writes_the_default_set_and_the_default_cap(tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=34), "y", *SAID_FLAGS)
    assert proc.returncode == 0, proc.stderr
    doc = _doc(out)
    assert doc["input"]["models"] == ["linear", "tree"]
    assert doc["input"]["max_iter"] == 1000


REFUSED_AT_PARSE = {
    "empty_value": ["--models", ""],
    "empty_item": ["--models", "linear,,tree"],
    "trailing_comma": ["--models", "linear,"],
    "leading_comma": ["--models", ",linear"],
    "unknown": ["--models", "nope"],
    "case": ["--models", "Linear"],
    "with_space": ["--models", "linear, tree"],
    "unknown_beside_good": ["--models", "linear,mlp"],
    "max_iter_float": ["--max-iter", "1.5"],
    "max_iter_text": ["--max-iter", "many"],
    "max_iter_empty": ["--max-iter", ""],
}


@pytest.mark.parametrize("case", list(REFUSED_AT_PARSE))
def test_each_refusal_of_the_parser_is_exit_2_and_writes_nothing(case, tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=35), "y", *SAID_FLAGS,
                             *REFUSED_AT_PARSE[case])
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out) == []


@pytest.mark.parametrize("flags", [["--models", "nope"], ["--max-iter", "1.5"]],
                         ids=["models", "max_iter"])
def test_the_parser_refuses_before_the_file_is_read(flags, tmp_path):
    out = tmp_path / "out"
    proc = s.run_cli(["profile", "--data", tmp_path / "no_such.csv", "--target", "y",
                      "--out", out, *SAID_FLAGS, *flags])
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out) == []


@pytest.mark.parametrize("name", ["forest", "boosting", "network"])
def test_a_family_the_fast_profile_does_not_have_is_the_functions_input_error(name, tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=36), "y", *SAID_FLAGS,
                             "--models", f"linear,{name}")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    code, message = m.error_line(proc)
    assert code == "input_error", proc.stderr
    assert name in message and "full" in message, message
    assert h.files_in(out) == []


def test_f53_network_under_the_fast_profile_stops_with_exit_3(tmp_path):
    """F53 by the command line, as the gate's `models.fast_network_stops` runs it."""
    proc, out, _ = m.run_cli(tmp_path, _table(seed=37), "y", *SAID_FLAGS,
                             "--models", "linear,network")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    code, message = m.error_line(proc)
    assert code == "input_error"
    assert "network" in message and "full" in message
    assert not (out / "profile.json").exists()


@pytest.mark.parametrize("value", ["0", "-3"])
def test_a_whole_number_below_1_is_the_functions_input_error(value, tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=38), "y", *SAID_FLAGS,
                             f"--max-iter={value}")
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    assert m.error_line(proc)[0] == "input_error", proc.stderr
    assert h.files_in(out) == []


def test_max_iter_is_written_to_the_output(tmp_path):
    proc, out, _ = m.run_cli(tmp_path, _table(seed=39), "y", *SAID_FLAGS, "--max-iter", "25")
    assert proc.returncode == 0, proc.stderr
    assert _doc(out)["input"]["max_iter"] == 25


def test_the_command_line_and_the_function_agree(tmp_path):
    """The command line is a thin wrapper: the same arguments give the same
    `profile.json`."""
    import predictable_professor

    frame = _table(seed=40)
    proc, out, data = m.run_cli(tmp_path, frame, "y", *SAID_FLAGS, "--models",
                                "tree,linear", "--max-iter", "7", "--profile", "full",
                                fast=False)
    assert proc.returncode == 0, proc.stderr
    on_disk = _doc(out)
    result = predictable_professor.profile(str(data), "y", profile="full", n_jobs=1, seed=0,
                                           time_col=False, group_col=False,
                                           models=["linear", "tree"], max_iter=7)
    assert h.without(on_disk, "meta.timing") == h.without(h.plain(result.to_dict()),
                                                           "meta.timing")
    assert on_disk["input"]["models"] == ["linear", "tree"]
    assert len(on_disk["models"]) == 7


def test_the_summary_has_a_line_for_each_new_warning(tmp_path):
    """Section 5: the two new codes show in the console summary as every code does."""
    proc, out, _ = m.run_cli(tmp_path, m.separable_clf(300), "y", *SAID_FLAGS,
                             "--models", "linear", "--max-iter", "1")
    assert proc.returncode == 0, proc.stderr
    doc = _doc(out)
    codes = [w["code"] for w in doc["warnings"]]
    assert m.LEFT_OUT in codes and m.NOT_CONVERGED in codes, codes
    assert c.unmatched_warning_lines(doc["warnings"], proc.stdout) == [], proc.stdout


def test_help_exits_0_and_names_both_options():
    proc = h.run_cli(["profile", "--help"], as_given=True)
    assert proc.returncode == 0, proc.stderr
    assert "--models" in proc.stdout and "--max-iter" in proc.stdout, proc.stdout
    proc = h.run_cli(["--help"], as_given=True)
    assert proc.returncode == 0, proc.stderr


def test_models_given_twice_is_refused_at_parsing(tmp_path):
    """Contract 2.3 (after the review): `--models` is given once; twice is refused when the
    command line is parsed, exit 2, nothing written, where the last would otherwise win in
    silence."""
    proc, out, _ = m.run_cli(tmp_path, _table(seed=41), "y", *SAID_FLAGS,
                             "--models", "linear", "--models", "tree")
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out) == []
    proc, out2, _ = m.run_cli(tmp_path, _table(seed=41), "y", *SAID_FLAGS,
                              "--models=linear", "--models=linear", name="same")
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert h.files_in(out2) == []


def test_max_iter_given_twice_keeps_the_last(tmp_path):
    """Contract 2.3: `--max-iter` given twice keeps the last, as every option that takes
    one value does."""
    proc, out, _ = m.run_cli(tmp_path, _table(seed=42), "y", *SAID_FLAGS,
                             "--max-iter", "5", "--max-iter", "9")
    assert proc.returncode == 0, proc.stderr
    assert _doc(out)["input"]["max_iter"] == 9
