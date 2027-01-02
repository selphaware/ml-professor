"""T79: what a run with three or more classes writes, recomputed by hand, and what a
two-class or regression run writes, unchanged (CP11 contract sections 0, 4, 7; D88 (2)).
"""
import copy
import csv
import json
import math

import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp4_helpers as k4
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}


@pytest.fixture(scope="module")
def multi_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("multi") / "out"
    frame = m.kclass_frame(900, seed=111)
    return frame, m.run(frame, out_dir=out, **SAID), out


def test_the_headline_is_recomputed_from_the_written_predictions(multi_run):
    """4.1 to 4.3, 7.1: every class value from the p_i columns of predictions.csv, its
    holdout rows and its skill; the score their unweighted mean; skill 2 x score - 1."""
    frame, result, out = multi_run
    with open(out / "predictions.csv", newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == ["row", "y_true", "p_0", "p_1", "p_2"]
    rows = [int(r[0]) for r in table[1:]]
    assert rows == sorted(rows) and len(set(rows)) == len(rows)
    assert len(rows) == h.rows_of(result)["holdout"]
    assert [r[1] for r in table[1:]] == [str(frame["y"][i]) for i in rows]
    proba = np.array([[float(v) for v in r[2:]] for r in table[1:]])
    assert np.isfinite(proba).all()
    codes = m.codes_of([r[1] for r in table[1:]], m.SORTED_REGIONS)
    values = m.class_aucs(codes, proba)
    doc = h.load_json_strict(out / "profile.json")
    head = doc["headline"]
    assert [c["class"] for c in head["class_scores"]] == m.SORTED_REGIONS
    for i, record in enumerate(head["class_scores"]):
        assert record["n_holdout"] == int((codes == i).sum())
        assert abs(record["score"] - values[i]) <= 1e-12
        assert abs(record["skill"] - (2 * values[i] - 1)) <= 1e-12
    assert abs(head["score"] - float(np.mean(values))) <= 1e-12
    assert abs(head["skill"] - (2 * head["score"] - 1)) <= 1e-12
    m.assert_headline_recomputed(result)


def test_the_headline_is_no_cross_validation_score(multi_run):
    _, result, _ = multi_run
    score = result.headline["score"]
    for model in h.models_of(result):
        assert model["cv_mean"] is None or abs(model["cv_mean"] - score) > 1e-12
        assert all(v is None or abs(v - score) > 1e-12 for v in model["fold_scores"])


def test_the_metric_the_baseline_and_the_schema(multi_run):
    """4.1, 7.3, 7.4: roc_auc_ovr in the headline and cv; chance 0.5; schema 1; the nine
    limitations unchanged; the file is the result."""
    _, result, out = multi_run
    doc = h.load_json_strict(out / "profile.json")
    assert doc["headline"]["metric"] == doc["cv"]["metric"] == m.METRIC
    assert doc["cv"]["greater_is_better"] is True
    assert [b["name"] for b in doc["baselines"]] == ["chance"]
    assert doc["baselines"][0]["score"] == 0.5 and doc["baselines"][0]["used"] is True
    assert doc["headline"]["baseline"] == "chance" and doc["headline"]["baseline_score"] == 0.5
    assert doc["meta"]["schema_version"] == 1
    assert doc["limitations"] == h.LIMITATIONS
    assert doc["task"]["type"] == "classification" and doc["task"]["positive_class"] is None
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == doc
    written = pd.read_csv(out / "predictions.csv")
    assert list(written.columns) == list(result.predictions.columns)
    assert np.allclose(written[["p_0", "p_1", "p_2"]].to_numpy(),
                       result.predictions[["p_0", "p_1", "p_2"]].to_numpy(dtype=float),
                       rtol=0, atol=0)
    k4.assert_raw_numbers(result)


def test_a_class_score_that_is_not_finite_cannot_make_a_result(multi_run):
    """7.1 with D44: no ProfileResult holds a float that is not finite, class scores too."""
    import predictable_professor
    from predictable_professor import errors

    _, result, _ = multi_run
    doc = result.to_dict()
    planted = copy.deepcopy(doc)
    planted["headline"]["class_scores"][1]["score"] = math.nan
    with pytest.raises(errors.NonFiniteScoreError):
        predictable_professor.ProfileResult(planted, result.predictions.copy())


def test_whole_number_classes_are_written_as_numbers(tmp_path):
    """4.3, 7.1: declared classes 1..5: class values numbers as `task.classes` writes them,
    `y_true` the source cells."""
    rng = np.random.default_rng(112)
    n = 600
    rating = rng.integers(1, 6, size=n)
    frame = pd.DataFrame({"x1": rating + rng.normal(size=n), "y": rating})
    result = m.run(frame, task="classification", out_dir=tmp_path / "out", **SAID)
    doc = h.load_json_strict(tmp_path / "out" / "profile.json")
    assert doc["task"]["classes"] == [1, 2, 3, 4, 5]
    assert [c["class"] for c in doc["headline"]["class_scores"]] == [1, 2, 3, 4, 5]
    assert list(result.predictions.columns) == ["row", "y_true", *m.proba_columns(5)]
    assert [int(v) for v in result.predictions["y_true"]] == [
        int(frame["y"][r]) for r in h.holdout_rows(result)]
    m.assert_headline_recomputed(result)


# --------------------------------------------------------- binary and regression

def test_a_two_class_run_writes_what_it_wrote(tmp_path):
    """0, 7.1: the same kind of table cut to two classes: class_scores null, the
    predictions `row,y_true,y_pred`, metric roc_auc, the positive class the second."""
    frame = m.kclass_frame(900, seed=113)
    frame = frame[frame["y"] != "west"].reset_index(drop=True)
    result = m.run(frame, out_dir=tmp_path / "out", **SAID)
    doc = h.load_json_strict(tmp_path / "out" / "profile.json")
    assert "class_scores" in doc["headline"] and doc["headline"]["class_scores"] is None
    assert doc["headline"]["metric"] == doc["cv"]["metric"] == "roc_auc"
    assert doc["task"]["classes"] == ["east", "north"] and doc["task"]["positive_class"] == "north"
    with open(tmp_path / "out" / "predictions.csv", newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == ["row", "y_true", "y_pred"]
    assert list(result.predictions.columns) == ["row", "y_true", "y_pred"]
    rows = h.holdout_rows(result)
    truth = [1 if frame["y"][r] == "north" else 0 for r in rows]
    score = h.auc_by_hand(truth, result.predictions["y_pred"].to_numpy(dtype=float))
    assert abs(doc["headline"]["score"] - score) <= 1e-12


def test_a_regression_run_has_a_null_class_scores(tmp_path):
    result = m.run(h.reg_frame(300, seed=114), out_dir=tmp_path / "out", **SAID)
    doc = h.load_json_strict(tmp_path / "out" / "profile.json")
    assert "class_scores" in doc["headline"] and doc["headline"]["class_scores"] is None
    assert list(result.predictions.columns) == ["row", "y_true", "y_pred"]
    assert doc["headline"]["metric"] == "mse"


# ------------------------------------------------------------- errors (7.3)

def test_class_missing_is_a_named_error_on_the_command_line(tmp_path):
    """7.3: `class_missing` is a ProfileError with its own code: exit 3, the code on
    stderr, nothing written."""
    from predictable_professor import errors

    assert issubclass(errors.ClassMissingError, errors.ProfileError)
    n = 1000
    rng = np.random.default_rng(115)
    y = np.where(rng.random(n) < 2 / 3, "east", "north").astype(object)
    y[list(range(5, 600, 30))] = "west"
    frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D")
                          .strftime("%Y-%m-%d"), "f1": rng.normal(size=n), "y": y})
    proc, out = m.run_cli(tmp_path, frame, "y", "--time-col", "date", "--no-entities")
    assert proc.returncode == 3, proc.stderr
    assert "class_missing" in proc.stderr and "'west'" in proc.stderr, proc.stderr
    assert h.files_in(out) == []


# ------------------------------------------------- unusual targets (type matrix)

def _target(kind, n):
    words = np.array(["lo", "mid", "hi"], dtype=object)
    picks = np.arange(n) % 3
    if kind == "category":
        return pd.Series(pd.Categorical(words[picks]))
    if kind == "category_ordered":
        return pd.Series(pd.Categorical(words[picks], categories=["lo", "mid", "hi"],
                                        ordered=True))
    if kind == "bytes":
        return pd.Series([w.encode() for w in words[picks]], dtype=object)
    if kind == "bool_like_text":
        return pd.Series(np.array(["yes", "no", "maybe"], dtype=object)[picks])
    if kind == "dates":
        return pd.Series(pd.to_datetime(["2020-01-01", "2021-06-30", "2022-12-31"])[picks])
    if kind == "intervals":
        return pd.Series(pd.IntervalIndex.from_breaks([0, 1, 2, 3])[picks])
    if kind == "string_dtype":
        return pd.Series(words[picks], dtype="string")
    if kind == "mixed":
        return pd.Series(np.array(["a", 1.5, 7], dtype=object)[picks])
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["category", "category_ordered", "bytes", "bool_like_text",
                                  "dates", "intervals", "string_dtype", "mixed"])
def test_an_unusual_target_of_three_values_ends_in_a_result_or_a_named_error(kind, tmp_path):
    """Spec 7, the type matrix, for the new role: a result whose p_i columns are finite,
    or a named error; never a raw exception."""
    import warnings

    import predictable_professor
    from predictable_professor import errors

    n = 240
    rng = np.random.default_rng(116)
    frame = pd.DataFrame({"x1": (np.arange(n) % 3) + rng.normal(size=n),
                          "x2": rng.normal(size=n)})
    frame["y"] = _target(kind, n)
    out = tmp_path / "out"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = predictable_professor.profile(frame, "y", out_dir=str(out), **SAID, **h.FAST)
    except errors.ProfileError as exc:
        assert exc.code and str(exc).strip()
        assert h.files_in(out) == []
        return
    task = result.to_dict()["task"]
    assert task["type"] == "classification" and task["n_distinct"] == 3, task
    k4.assert_raw_numbers(result)
    m.assert_headline_recomputed(result)
    assert h.load_json_strict(out / "profile.json")["task"] == json.loads(
        json.dumps(result.to_dict()["task"]))
