"""T83: the README on the tenth pass (CP11; D85, D88): three or more classes.

It judges `README.md` against the running package; it neither edits the README nor
adds files. The README is read as `test_readme_examples` reads it. Every statement
of the new section that a run can check is checked here: the task rule and its
message, the metric and the keys, the columns of `predictions.csv`, the errors'
codes and quoted messages, the summary's `per class:` line, the class warning of
the leak screen, the seam's shape, and the worked example (its table, its command,
its summary and the numbers quoted from it).
"""
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import mlp_helpers as h
import test_readme_examples as rx

EXAMPLE = h.REPO_ROOT / "examples" / "regions.csv"
MAKER = h.REPO_ROOT / "examples" / "make_regions.py"
FAST = {"time_col": False, "group_col": False, "profile": "fast", "n_jobs": 1}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def _joined():
    return " ".join(rx._readme().split())


def _section():
    """The text of the README's section on three or more classes, to the next `## `."""
    text = rx._readme()
    start = text.index("## Three or more classes")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def _blocks(text):
    return re.findall(r"```[^\n]*\n(.*?)```", text, re.S)


def _table():
    return pd.read_csv(EXAMPLE)


def _quoted(text, start):
    """The texts in backticks that begin with `start`, white space joined."""
    return [" ".join(m.split()) for m in re.findall(r"`(" + re.escape(start) + r"[^`]*)`", text)]


# ------------------------------------------------------------------ the words

def test_the_readme_names_what_the_tenth_pass_added():
    text = rx._readme()
    for needed in ("## Three or more classes", "roc_auc_ovr", "class_scores", "n_holdout",
                   "class_missing", "ClassMissingError", "per class:", "p_0", "p_{k-1}",
                   "task_ambiguous", "task='classification'", "task='regression'",
                   "too_few_rows", "fold_not_scored", "small_holdout", "strong_single_column",
                   "missing_by_class", "whole_number_regression_target", "predict_proba",
                   "class_roc_auc", "examples/regions.csv"):
        assert needed in text, f"the README does not hold {needed!r}"
    found = rx._UNDER_JUDGE.findall(text)
    assert not found, f"the README names a path under the judge's folders: {found}"


def test_the_readme_no_longer_says_that_three_classes_stop():
    text = _joined().lower()
    for old in ("three or more classes are not supported",
                "binary classification and regression only",
                "covers one table, supervised learning, binary classification"):
        assert old not in text, f"the README still says {old!r}"


def test_the_readme_states_the_known_limits_of_the_pass():
    text = _joined().lower()
    for needed in ("can hide classes", "a rare class counts as much as a common one",
                   "class scores carry no interval", "no upper limit on the number of classes",
                   "one tree per class", "warned about, not excluded",
                   "3 to 20 values needs the caller's declaration", "each class counting equally"):
        assert needed in text, f"the README does not hold {needed!r}"


def test_the_run_time_quoted_is_the_measured_one():
    measured = (h.REPO_ROOT / "docs" / "measurements" / "CP11" / "time_by_classes.txt")
    rows = [line.split("\t") for line in measured.read_text(encoding="utf-8").splitlines()[1:]]
    boosting = {int(r[1]): float(r[5]) for r in rows if r[0] == "5000"}
    text = _joined()
    match = re.search(r"took ([\d.]+) seconds with 2 classes, ([\d.]+) with 5, ([\d.]+) with 20 "
                      r"and ([\d.]+) with 50", text)
    assert match, "the README does not quote the boosting times by number of classes"
    for k, quoted in zip((2, 5, 20, 50), match.groups()):
        assert float(quoted) == round(boosting[k], 1), (k, quoted, boosting[k])


# ------------------------------------------------------------------ the names

def test_the_names_the_readme_uses_are_the_package_s():
    from predictable_professor import errors, stages, task

    assert errors.ClassMissingError.code == "class_missing"
    assert issubclass(errors.ClassMissingError, errors.ProfileError)
    assert task.WHOLE_NUMBER_WARNING == "whole_number_regression_target"
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[[0, 1, 2, 0, 2, 1, 0, 1, 2]]
    values = stages.class_roc_auc(y, proba)
    assert len(values) == 3
    assert stages.roc_auc_ovr(y, proba) == float(np.mean(values))
    assert stages.skill("roc_auc_ovr", 0.75, 0.5) == pytest.approx(0.5)


def test_the_whole_number_warning_says_what_the_readme_says():
    import predictable_professor

    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"x": rng.normal(size=300), "y": rng.integers(0, 60, 300)})
    result = predictable_professor.profile(frame, "y", **FAST)
    found = [w for w in h.records(result.warnings) if w["code"] == "whole_number_regression_target"]
    assert len(found) == 1
    assert found[0]["message"].endswith("declare task='classification' if its values are classes.")


# --------------------------------------------------------------- the task rule

def test_a_text_target_of_three_classes_is_a_classification_by_the_rule():
    import predictable_professor

    doc = predictable_professor.profile(_table(), "region", **FAST).to_dict()
    assert doc["task"]["type"] == "classification"
    assert doc["task"]["decided_by"] == "rule"
    assert doc["task"]["n_distinct"] == 3
    assert doc["task"]["classes"] == ["east", "north", "west"]
    assert doc["task"]["positive_class"] is None
    assert doc["headline"]["metric"] == doc["cv"]["metric"] == "roc_auc_ovr"
    assert doc["headline"]["baseline"] == "chance" and doc["headline"]["baseline_score"] == 0.5


def test_a_numeric_target_of_three_values_needs_a_declaration():
    import predictable_professor
    from predictable_professor import errors

    frame = _table()
    frame["region"] = frame["region"].map({"east": 1, "north": 2, "west": 3})
    with pytest.raises(errors.ProfileError) as caught:
        predictable_professor.profile(frame, "region", **FAST)
    assert caught.value.code == "task_ambiguous"
    message = str(caught.value)
    assert "task='classification'" in message and "task='regression'" in message
    assert "not supported" not in message
    doc = predictable_professor.profile(frame, "region", task="classification", **FAST).to_dict()
    assert doc["task"]["decided_by"] == "declared"
    assert doc["task"]["classes"] == [1, 2, 3]
    assert doc["headline"]["metric"] == "roc_auc_ovr"


# ----------------------------------------------------- the headline and the file

def test_the_headline_is_the_mean_of_the_class_scores_as_the_readme_says():
    import predictable_professor
    from predictable_professor import stages

    result = predictable_professor.profile(_table(), "region", **FAST)
    doc = result.to_dict()
    head, classes = doc["headline"], doc["task"]["classes"]
    pred = result.predictions
    assert list(pred.columns) == ["row", "y_true"] + [f"p_{i}" for i in range(len(classes))]
    assert "y_pred" not in pred.columns
    codes = np.array([classes.index(v) for v in pred["y_true"]])
    proba = pred[[f"p_{i}" for i in range(len(classes))]].to_numpy()
    assert [set(r) for r in head["class_scores"]] == [{"class", "n_holdout", "score", "skill"}] * 3
    for i, record in enumerate(head["class_scores"]):
        assert record["class"] == classes[i]
        assert record["n_holdout"] == int((codes == i).sum())
        assert record["score"] == pytest.approx(stages.roc_auc((codes == i).astype(int), proba[:, i]),
                                                abs=1e-12)
        assert record["skill"] == pytest.approx(2 * record["score"] - 1, abs=1e-12)
    assert head["score"] == pytest.approx(np.mean([r["score"] for r in head["class_scores"]]),
                                          abs=1e-12)
    assert head["skill"] == pytest.approx(2 * head["score"] - 1, abs=1e-12)


def test_the_python_snippet_of_the_section_runs_and_gives_one_class_per_row():
    snippet = [b for b in _blocks(_section()) if "most_probable" in b]
    assert len(snippet) == 1, "the section shows one snippet that takes the most probable class"
    space = {}
    import os
    here = os.getcwd()
    os.chdir(h.REPO_ROOT)
    try:
        exec(compile(snippet[0], "README snippet", "exec"), space)
    finally:
        os.chdir(here)
    result, most = space["result"], space["most_probable"]
    classes = result.to_dict()["task"]["classes"]
    assert len(most) == len(result.predictions) and set(most) <= set(classes)
    proba = result.predictions[[f"p_{i}" for i in range(len(classes))]].to_numpy()
    assert most == [classes[i] for i in proba.argmax(axis=1)]


def test_two_classes_and_regression_keep_their_form():
    import predictable_professor

    frame = _table()
    binary = predictable_professor.profile(frame[frame["region"] != "west"], "region", **FAST)
    doc = binary.to_dict()
    assert doc["headline"]["class_scores"] is None
    assert doc["headline"]["metric"] == "roc_auc" and doc["task"]["positive_class"] == "north"
    assert list(binary.predictions.columns) == ["row", "y_true", "y_pred"]
    numeric = frame.drop(columns=["region"])
    regression = predictable_professor.profile(numeric, "rainfall", **FAST)
    assert regression.to_dict()["headline"]["class_scores"] is None
    assert list(regression.predictions.columns) == ["row", "y_true", "y_pred"]


# ------------------------------------------------------------- what stops a run

def test_a_class_under_the_floor_stops_with_the_quoted_message():
    import predictable_professor
    from predictable_professor import errors

    frame = _table()
    west = frame.index[frame["region"] == "west"]
    frame = frame.drop(west[6:])
    with pytest.raises(errors.ProfileError) as caught:
        predictable_professor.profile(frame, "region", **FAST)
    assert caught.value.code == "too_few_rows"
    quoted = _quoted(_section(), "1 of the 3 classes")
    assert len(quoted) == 1
    assert str(caught.value).startswith(quoted[0])
    assert "merged into another class" in str(caught.value)


def test_a_class_missing_from_the_holdout_stops_with_the_quoted_message():
    import predictable_professor
    from predictable_professor import errors

    frame = _table()
    frame["date"] = pd.date_range("2020-01-01", periods=len(frame)).astype(str)
    late = frame.index >= 450
    frame.loc[late & (frame["region"] == "west"), "region"] = "north"
    with pytest.raises(errors.ClassMissingError) as caught:
        predictable_professor.profile(frame, "region", time_col="date", group_col=False, profile="fast",
                                      n_jobs=1)
    assert caught.value.code == "class_missing"
    quoted = _quoted(_section(), "The holdout holds no row")
    assert len(quoted) == 1
    assert str(caught.value).startswith(quoted[0])


def test_on_the_command_line_class_missing_exits_3(tmp_path):
    frame = _table()
    frame["date"] = pd.date_range("2020-01-01", periods=len(frame)).astype(str)
    frame.loc[(frame.index >= 450) & (frame["region"] == "west"), "region"] = "north"
    data = tmp_path / "late.csv"
    frame.to_csv(data, index=False)
    proc = h.run_cli(["profile", "--data", str(data), "--target", "region", "--time-col", "date",
                      "--no-entities", "--out", str(tmp_path / "out"), "--profile", "fast",
                      "--n-jobs", "1"])
    assert proc.returncode == 3
    assert "error: class_missing:" in proc.stderr and "'west'" in proc.stderr
    assert not (tmp_path / "out" / "profile.json").exists()


def test_small_holdout_names_the_rarest_class():
    import predictable_professor

    result = predictable_professor.profile(_table(), "region", **FAST)
    found = [w for w in h.records(result.warnings) if w["code"] == "small_holdout"]
    assert len(found) == 1 and "'west'" in found[0]["message"]


# ---------------------------------------------------------------- the leak screen

def test_the_class_warning_is_the_one_the_readme_quotes():
    import predictable_professor

    frame = _table()
    frame["west_flag"] = (frame["region"] == "west").astype(int)
    result = predictable_professor.profile(frame, "region", **FAST)
    found = [w for w in h.records(result.warnings) if w["column"] == "west_flag"]
    assert len(found) == 1 and found[0]["code"] == "strong_single_column"
    assert h.columns_of(result)["west_flag"]["role"] == "feature"
    line = f"{found[0]['code']}: {found[0]['message']}"
    shown = [ln.strip() for b in _blocks(_section()) for ln in b.splitlines()
             if ln.startswith("strong_single_column:")]
    assert shown == [line]


def test_a_column_missing_for_one_class_only_is_excluded_by_the_missing_by_class_rule():
    import predictable_professor

    frame = _table()
    rng = np.random.default_rng(0)
    frame["refund"] = np.where(frame["region"] == "west", rng.uniform(1, 9, len(frame)), np.nan)
    column = h.columns_of(predictable_professor.profile(frame, "region", **FAST))["refund"]
    assert column["role"] == "excluded" and column["leak_rule"] == "missing_by_class"


# ----------------------------------------------------------------------- the seam

class _Fixed:
    def __init__(self, width):
        self.width = width

    def fit(self, X, y):
        self.codes = sorted(set(np.asarray(y).tolist()))
        return self

    def predict_proba(self, X):
        return np.full((len(X), self.width), 1.0 / self.width) + 1e-3 * np.asarray(X)[:, :1]


def _family(name, width):
    return {"name": name, "grid": [{}], "make": lambda task, params, seed, n_jobs: _Fixed(width)}


def test_a_supplied_model_must_give_one_probability_column_per_class():
    import predictable_professor
    from predictable_professor import extensions

    with extensions.use(families=[_family("narrow", 2), _family("wide", 3)]):
        doc = predictable_professor.profile(_table(), "region", **FAST).to_dict()
    narrow, wide = doc["models"]
    assert narrow["status"] == "failed", narrow
    assert wide["status"] != "failed" and wide["chosen"], wide


# ------------------------------------------------------------ the worked example

def test_the_example_table_is_what_its_script_writes(tmp_path):
    shutil.copy(MAKER, tmp_path / "make_regions.py")
    subprocess.run([sys.executable, str(tmp_path / "make_regions.py")], check=True, cwd=tmp_path)
    assert (tmp_path / "regions.csv").read_bytes() == EXAMPLE.read_bytes()
    counts = _table()["region"].value_counts().to_dict()
    text = _joined()
    for name, count in counts.items():
        assert f"`{name}` ({count}" in text, (name, count)
    assert f"{len(_table())} sites" in text


def _example_command():
    commands = [a for a in rx._profile_commands(rx._readme())
                if rx._option(a, "--data") == "examples/regions.csv"]
    assert len(commands) == 1, "the README shows one command on examples/regions.csv"
    return commands[0]


def _shape(line):
    return _NUMBER.sub("N", line)


def test_the_example_command_prints_the_summary_the_readme_shows(tmp_path):
    args = _example_command()
    assert rx._option(args, "--profile") == "fast"
    out = tmp_path / "regions"
    proc = h.run_cli(rx._forced(args, out))
    assert proc.returncode == 0, proc.stderr
    printed = proc.stdout.splitlines()
    shown = [b.splitlines() for b in _blocks(_section()) if b.startswith("task: classification")]
    assert len(shown) == 1, "the section quotes one summary"
    shown = shown[0]
    assert len(printed) == len(shown)
    for got, want in zip(printed[:-1], shown[:-1]):
        assert _shape(got) == _shape(want), (got, want)
    assert printed[-1].startswith("wrote profile.json and predictions.csv to ")
    per_class = [ln for ln in printed if ln.startswith("per class:")]
    assert per_class and per_class[0] in shown
    assert per_class[0] in rx._readme().split("**`predictions.csv`.**")[0], \
        "the line the section shows beside the headline is the example's own"

    doc = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    text = _joined()
    for record in doc["headline"]["class_scores"]:
        assert f"`{record['class']}` {record['score']:.3f} ({record['n_holdout']}" in text, record
    assert f"the headline, {doc['headline']['score']:.3f}" in text
    lowest = min(doc["headline"]["class_scores"], key=lambda r: r["score"])
    highest = max(doc["headline"]["class_scores"], key=lambda r: r["score"])
    assert f"`{lowest['class']}` is the hardest" in text
    assert f"`{highest['class']}`, the wettest, the easiest" in text

    lines = (out / "predictions.csv").read_text(encoding="utf-8").splitlines()
    quoted = [b.splitlines() for b in _blocks(_section()) if b.startswith("row,y_true")]
    assert len(quoted) == 1 and lines[0] == quoted[0][0] == "row,y_true,p_0,p_1,p_2"
    for got, want in zip(lines[1:], quoted[0][1:]):
        g, w = got.split(","), want.split(",")
        assert g[:2] == w[:2]
        assert [float(v) for v in g[2:]] == pytest.approx([float(v) for v in w[2:]], abs=1e-9)
    names = " and ".join(f"`{c}`" for c in doc["task"]["classes"])
    assert "are the probabilities of " + names.replace(" and ", ", ", 1) in text
