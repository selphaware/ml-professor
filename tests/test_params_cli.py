"""`--param FAMILY.PARAMETER=VALUES` and `--folds N` (CP17; spec 2.2, D110), task T99.

VALUES is one value, several separated by commas, or a range, `MIN:MAX:STEP` or
`MIN:MAX:xTIMES`. What cannot be read is refused when the line is parsed, exit 2; what no
family takes is the function's `InputError`, exit 3. Nothing is written in either case.
"""
import pytest

import cp13_helpers as m
import cp17_helpers as t
import mlp_helpers as h

SAID = ["--no-time-order", "--no-entities"]


def called(tmp_path, *flags, frame=None, fast=True):
    proc, out, _ = m.run_cli(tmp_path, t.table() if frame is None else frame, "y", *SAID, *flags,
                             fast=fast)
    return proc, (h.load_json_strict(out / "profile.json") if proc.returncode == 0 else None), out


def as_flags(*said):
    return [word for text in said for word in ("--param", text)]


def test_each_way_to_say_values_is_the_same_call_as_in_python(tmp_path):
    proc, doc, _ = called(tmp_path, "--folds", "3", *as_flags(
        "linear.C=0.1:0.3:0.1", "linear.fit_intercept=true,FALSE", "tree.max_depth=1,none,2",
        "tree.min_samples_leaf=5:20:x2", "tree.max_features=0.5,sqrt"))
    assert proc.returncode == 0, proc.stderr
    said = {"linear": {"C": [0.1, 0.2, 0.3], "fit_intercept": [True, False]},
            "tree": {"max_depth": [1, None, 2], "min_samples_leaf": [5, 10, 20], "max_features": [0.5, "sqrt"]}}
    assert doc["input"]["params"] == said and doc["input"]["folds"] == 3
    result = t.run(t.table(), folds=3, params={
        "linear": {"C": {"min": 0.1, "max": 0.3, "step": 0.1}, "fit_intercept": [True, False]},
        "tree": {"max_depth": [1, None, 2], "min_samples_leaf": {"min": 5, "max": 20, "times": 2},
                 "max_features": [0.5, "sqrt"]}})
    there = h.plain(result.to_dict())
    assert there["models"] == doc["models"] and there["headline"]["model"] == doc["headline"]["model"]
    assert len(doc["models"]) == 6 + 18


def test_the_layers_of_a_network_and_a_number_that_is_whole(tmp_path):
    proc, doc, _ = called(tmp_path, "--profile", "full", "--models", "network,forest", "--max-iter", "15",
                          *as_flags("network.hidden_layer_sizes=6,4x3", "forest.n_estimators=4:8:4",
                                    "forest.max_samples=0.5"), fast=False)
    assert proc.returncode == 0, proc.stderr
    assert doc["input"]["params"] == {"forest": {"n_estimators": [4, 8], "max_samples": [0.5]},
                                      "network": {"hidden_layer_sizes": [[6], [4, 3]]}}


def test_nothing_said_writes_five_folds_and_no_parameters(tmp_path):
    proc, doc, _ = called(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert doc["input"]["folds"] == 5 and doc["input"]["params"] == {}
    assert not [line for line in proc.stdout.splitlines() if line.startswith("setting:")]


@pytest.mark.parametrize("said", [
    "linear.C", "linear=1", "C=1", ".C=1", "linear.=1", "linear.C=", "linear.C=1,,2", "linear.C=,1",
    "linear.C=1:2", "linear.C=1:2:3:4", "linear.C=1:2:x", "linear.C=a:2:1", "linear.C=1:2:none"])
def test_what_cannot_be_read_is_refused_when_the_line_is_parsed(said, tmp_path):
    proc, _, out = called(tmp_path, "--param", said)
    assert proc.returncode == 2 and "--param" in proc.stderr, proc.stderr
    assert h.files_in(out) == []


def test_m129_a_parameter_given_twice_is_refused(tmp_path):
    proc, _, out = called(tmp_path, *as_flags("tree.max_depth=1", "tree.max_depth=2"))
    assert proc.returncode == 2 and "tree.max_depth" in proc.stderr and "twice" in proc.stderr
    assert h.files_in(out) == []


@pytest.mark.parametrize("flags, holds", [
    (["--folds", "1"], "folds"), (["--folds", "21"], "folds"),
    (["--param", "linear.C=0"], "C"), (["--param", "linear.D=1"], "D"),
    (["--param", "trees.max_depth=1"], "trees"), (["--param", "tree.max_depth=3:1:1"], "max_depth"),
    (["--models", "linear", "--param", "tree.max_depth=1"], "tree")], ids=repr)
def test_what_no_family_takes_is_the_functions_own_error(flags, holds, tmp_path):
    proc, _, out = called(tmp_path, *flags)
    assert proc.returncode == 3, proc.stderr
    code, message = m.error_line(proc)
    assert code == "input_error" and holds in message
    assert h.files_in(out) == []


def test_a_number_of_folds_that_is_no_whole_number_is_refused_when_parsed(tmp_path):
    for word in ("two", "2.5"):
        proc, _, _ = called(tmp_path, "--folds", word)
        assert proc.returncode == 2 and "--folds" in proc.stderr


def test_the_summary_says_which_setting_was_chosen_of_how_many(tmp_path):
    proc, doc, _ = called(tmp_path, "--models", "tree", *as_flags("tree.max_depth=1,3",
                                                                  "tree.class_weight=none,balanced"))
    line, = [x for x in proc.stdout.splitlines() if x.startswith("setting:")]
    chosen = next(r["params"] for r in doc["models"] if r["chosen"])
    assert f"max_depth {chosen['max_depth']}" in line and "4" in line and "tree" in line, line
    assert f"class_weight {chosen['class_weight'] or 'none'}" in line, line
    proc, _, _ = called(tmp_path, "--models", "tree", "--param", "tree.max_depth=2")
    line, = [x for x in proc.stdout.splitlines() if x.startswith("setting:")]
    assert "max_depth 2" in line and "tree" in line and "one of" not in line, line


def test_the_help_names_both_options():
    from cp7_helpers import run_cli

    text = run_cli(["profile", "--help"]).stdout
    assert "--folds" in text and "--param" in text and "lasso" in text and "svm" in text
