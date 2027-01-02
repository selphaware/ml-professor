"""T77: the task rule with three or more classes, its messages, and the step functions
of the tenth pass (CP11 contract sections 1, 2.3 and 4.5; D85, D88 (1)).

`stages.decide_task` is a step function and fits nothing, so most of this file is fast.
"""
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import mlp_helpers as h


# ----------------------------------------------------------- the rule (1.1)

NOT_NUMERIC = {
    "text_object": lambda: pd.Series(["lo", "mid", "hi"] * 20, dtype=object),
    "text_str": lambda: pd.Series(["lo", "mid", "hi"] * 20, dtype="str"),
    "bool_like_text": lambda: pd.Series(["yes", "no", "maybe"] * 20, dtype=object),
    "category": lambda: pd.Series(["lo", "mid", "hi"] * 20, dtype="category"),
    "bytes": lambda: pd.Series([b"lo", b"mid", b"hi"] * 20, dtype=object),
    "dates": lambda: pd.Series(pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"] * 20)),
    "durations": lambda: pd.Series(pd.to_timedelta([1, 2, 3] * 20, unit="D")),
    "complex": lambda: pd.Series(np.array([1j, 2j, 3 + 1j] * 20)),
    "intervals": lambda: pd.Series(pd.IntervalIndex.from_breaks([0, 1, 2, 3])[[0, 1, 2] * 20]),
    "mixed_objects": lambda: pd.Series(["a", 1.5, dt.date(2020, 1, 1)] * 20, dtype=object),
}


@pytest.mark.parametrize("kind", sorted(NOT_NUMERIC))
def test_a_target_that_is_not_numeric_with_three_values_is_classes(kind):
    """1.1: a target that is not numeric, k >= 3: classification, decided by the rule."""
    from predictable_professor import stages

    res = stages.decide_task(NOT_NUMERIC[kind](), task="auto")
    assert res["type"] == "classification" and res["decided_by"] == "rule", res
    assert res["n_distinct"] == 3 and len(res["classes"]) == 3, res
    assert res["positive_class"] is None, res


@pytest.mark.parametrize("k", [3, 7, 40])
def test_text_classes_are_sorted_and_have_no_positive_class(k):
    """1.3: the classes in sorted order; no positive class with three or more."""
    from predictable_professor import stages

    names = [f"c{i:02d}" for i in range(k)]
    order = np.random.default_rng(k).permutation(k)
    res = stages.decide_task(pd.Series([names[i] for i in order] * 3), task="auto")
    assert res["classes"] == names
    assert res["n_distinct"] == k and res["positive_class"] is None
    assert res["warnings"] == []


@pytest.mark.parametrize("values", [
    pd.Series(np.arange(300) % 3),
    pd.Series(np.arange(300) % 10),
    pd.Series(np.arange(300) % 20),
    pd.Series((np.arange(300) % 7) * 0.5),
    pd.Series(pd.array(np.arange(300) % 5, dtype="Int64")),
], ids=["int3", "int10", "int20", "float7", "nullable5"])
def test_a_numeric_target_of_three_to_twenty_values_is_ambiguous(values):
    """1.1: numeric, 3 <= k <= 20: task_ambiguous, with k and both declarations named."""
    from predictable_professor import errors, stages

    k = int(values.nunique())
    with pytest.raises(errors.TaskAmbiguousError) as caught:
        stages.decide_task(values, task="auto")
    text = str(caught.value)
    assert caught.value.code == "task_ambiguous"
    assert float(k) in m.numbers_in(text), text
    assert "task='classification'" in text and "task='regression'" in text, text
    assert "not supported" not in text, text


def test_the_edges_of_the_rule_are_unchanged():
    """1.1: k = 2 is a classification whatever the type; numeric k > 20 a regression."""
    from predictable_professor import stages

    two = stages.decide_task(pd.Series([3.5, 7.25] * 20))
    assert two["type"] == "classification" and two["positive_class"] == 7.25
    many = stages.decide_task(pd.Series(np.arange(210) % 21))
    assert many["type"] == "regression" and many["decided_by"] == "rule"
    assert many["classes"] is None and many["positive_class"] is None


# ------------------------------------------------------ declarations (1.2)

@pytest.mark.parametrize("values", [
    pd.Series(np.arange(300) % 5),
    pd.Series(np.arange(300) % 12 * 1.5),
    pd.Series(["a", "b", "c", "d"] * 30),
    pd.Series(np.arange(300)),
], ids=["int5", "float12", "text4", "int300"])
def test_a_declared_classification_is_honoured_for_any_k(values):
    """1.2: no upper limit on k; the class floor of step 6 bounds it, not step 4."""
    from predictable_professor import stages

    res = stages.decide_task(values, task="classification")
    assert res["type"] == "classification" and res["decided_by"] == "declared"
    assert res["n_distinct"] == values.nunique()
    assert res["classes"] == sorted(values.unique().tolist())
    assert res["positive_class"] is None


@pytest.mark.parametrize("case", ["regression_on_text", "beyond_64_bits_auto",
                                  "beyond_64_bits_classification", "unhashable"])
def test_task_unsupported_stays_where_it_was(case):
    """1.2: regression on a target that is not numeric, whole numbers too large for 64
    bits, values that cannot be compared for equality."""
    from predictable_professor import errors, stages

    if case == "regression_on_text":
        values, task = pd.Series(["a", "b", "c"] * 20), "regression"
    elif case.startswith("beyond_64_bits"):
        values = pd.Series([1, 2, 3] * 20 + [10 ** 25], dtype=object)
        task = "auto" if case.endswith("auto") else "classification"
    else:
        values, task = pd.Series([[1], [2], [3]] * 20, dtype=object), "classification"
    with pytest.raises(errors.TaskUnsupportedError):
        stages.decide_task(values, task=task)


@pytest.mark.parametrize("task", ["auto", "classification"])
def test_fewer_than_two_values_is_still_constant(task):
    from predictable_professor import errors, stages

    with pytest.raises(errors.TargetConstantError):
        stages.decide_task(pd.Series(["only"] * 30 + [None] * 3), task=task)


def test_multiclass_is_not_a_value_of_task(tmp_path):
    """1.3: `task="multiclass"` stays an input_error, in the step function and the call."""
    import predictable_professor
    from predictable_professor import errors, stages

    with pytest.raises(errors.InputError):
        stages.decide_task(pd.Series(["a", "b", "c"] * 10), task="multiclass")
    with pytest.raises(errors.InputError):
        predictable_professor.profile(m.kclass_frame(300, seed=1), "y", task="multiclass",
                                      time_col=False, group_col=False, out_dir=tmp_path / "out",
                                      **h.FAST)
    assert h.files_in(tmp_path / "out") == []


# --------------------------------------------------- the task in the output (1.3)

def test_a_declared_numeric_target_of_five_values_runs_with_whole_number_classes():
    """1.2, 1.3: five whole numbers declared classes: classes [1..5], codes in that order,
    no positive class, metric roc_auc_ovr, `type` classification."""
    rng = np.random.default_rng(4)
    n = 500
    rating = rng.integers(1, 6, size=n)
    frame = pd.DataFrame({"x1": rating + rng.normal(size=n), "z1": rng.normal(size=n),
                          "y": rating})
    result = m.run(frame, task="classification", time_col=False, group_col=False)
    task = result.to_dict()["task"]
    assert task == {"type": "classification", "decided_by": "declared", "n_distinct": 5,
                    "target_dtype": task["target_dtype"], "classes": [1, 2, 3, 4, 5],
                    "positive_class": None}
    assert all(type(v) is int for v in task["classes"])
    m.assert_headline_recomputed(result)


def test_a_text_target_runs_as_a_classification_by_the_rule():
    result = m.run(m.kclass_frame(400, seed=2), time_col=False, group_col=False)
    task = result.to_dict()["task"]
    assert task["type"] == "classification" and task["decided_by"] == "rule"
    assert task["classes"] == m.SORTED_REGIONS and task["n_distinct"] == 3
    assert task["positive_class"] is None


def test_the_whole_number_warning_says_to_declare_classes():
    """1.4: same code; the message now ends "declare task='classification' if its values
    are classes." """
    rng = np.random.default_rng(5)
    n = 400
    x1 = rng.normal(size=n)
    frame = pd.DataFrame({"x1": x1, "z1": rng.normal(size=n),
                          "y": np.round(10 * x1 + rng.normal(size=n)).astype(int)})
    result = m.run(frame, time_col=False, group_col=False)
    assert result.to_dict()["task"]["type"] == "regression"
    found = m.warning_records(result, "whole_number_regression_target")
    assert len(found) == 1, h.warnings_of(result)
    text = " ".join(str(found[0]["message"]).split())
    assert text.endswith("declare task='classification' if its values are classes."), text
    assert "only if it has two values" not in text


# ------------------------------------------------------ step functions (4.5)

def _proba(n, k, seed, ties=True):
    rng = np.random.default_rng(seed)
    proba = rng.random((n, k))
    if ties:
        proba = np.round(proba, 1)
    return proba


@pytest.mark.parametrize("k", [2, 3, 6])
def test_class_roc_auc_is_each_class_against_the_rest(k):
    """4.5: `class_roc_auc` is the list of k values; `roc_auc_ovr` their mean; ties share
    their average rank."""
    from predictable_professor import stages

    rng = np.random.default_rng(k)
    y = rng.integers(0, k, size=240)
    y[:k] = np.arange(k)
    proba = _proba(240, k, seed=k)
    got = stages.class_roc_auc(y, proba)
    want = m.class_aucs(y, proba)
    assert len(got) == k
    for a, b in zip(got, want):
        assert abs(a - b) <= 1e-12, (got, want)
    assert abs(stages.roc_auc_ovr(y, proba) - float(np.mean(want))) <= 1e-12
    if k == 2:
        assert abs(got[1] - stages.roc_auc(y, proba[:, 1])) <= 1e-12


def test_class_roc_auc_raises_class_missing_when_a_class_has_no_row():
    from predictable_professor import errors, stages

    y = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(errors.ClassMissingError):
        stages.class_roc_auc(y, _proba(6, 3, seed=1))
    with pytest.raises(errors.ClassMissingError):
        stages.roc_auc_ovr(y, _proba(6, 3, seed=1))
    with pytest.raises(errors.ClassMissingError):
        stages.class_roc_auc(np.zeros(6, dtype=int), _proba(6, 3, seed=2))
    assert issubclass(errors.ClassMissingError, errors.ProfileError)
    assert errors.ClassMissingError.code == "class_missing"


def test_skill_of_roc_auc_ovr_is_twice_the_score_less_one():
    from predictable_professor import stages

    for score in (0.5, 0.731, 1.0, 0.2):
        assert abs(stages.skill("roc_auc_ovr", score, 0.5) - (2 * score - 1)) <= 1e-12
        assert stages.skill("roc_auc_ovr", score, 0.5) == stages.skill("roc_auc", score, 0.5)


# --------------------------------------------------- the random split (2.3)

SIZES = {"west": 13, "east": 101, "north": 250, "south": 37}


def _labels(seed):
    labels = [c for c, size in SIZES.items() for _ in range(size)]
    order = np.random.default_rng(seed).permutation(len(labels))
    return np.array(labels, dtype=object)[order]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_random_stratifies_on_every_class(seed):
    """2.3: the holdout is ceil(n/4) rows, each class's holdout count within one of a
    quarter of the class; folds dealt class after class, so fold sizes, and each class's
    count in each fold, differ by at most one."""
    from predictable_professor import stages

    labels = _labels(seed)
    n = len(labels)
    split = stages.split_random(n, classes=labels, seed=seed)
    hold = np.asarray(split["holdout"], dtype=int)
    train = np.asarray(split["training"], dtype=int)
    assert len(hold) == math.ceil(n / 4)
    assert sorted(np.r_[hold, train].tolist()) == list(range(n))
    for cls, size in SIZES.items():
        held = int((labels[hold] == cls).sum())
        assert abs(held - size / 4) < 1, (cls, held, size)
    sizes = [len(f["validation"]) for f in split["folds"]]
    assert max(sizes) - min(sizes) <= 1, sizes
    seen = np.concatenate([f["validation"] for f in split["folds"]])
    assert sorted(seen.tolist()) == sorted(train.tolist())
    for f in split["folds"]:
        assert sorted(np.r_[f["training"], f["validation"]].tolist()) == sorted(train.tolist())
    for cls in SIZES:
        per_fold = [int((labels[np.asarray(f["validation"], dtype=int)] == cls).sum())
                    for f in split["folds"]]
        assert max(per_fold) - min(per_fold) <= 1, (cls, per_fold)


def test_equal_remainders_leave_the_holdout_at_a_quarter():
    """Step 7: 30 rows, 10 of each of three classes: the holdout is 8; each class's quarter
    is 2.5, so two classes take 3 and one takes 2. Which class takes the row less is open
    (spec 11): only the counts are pinned."""
    from predictable_professor import stages

    labels = np.array((["c", "a", "b"] * 10), dtype=object)
    for seed in range(5):
        split = stages.split_random(30, classes=labels, seed=seed)
        held = sorted(int((labels[np.asarray(split["holdout"], dtype=int)] == cls).sum())
                      for cls in "abc")
        assert held == [2, 3, 3], (seed, held)
