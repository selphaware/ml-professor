"""T82: the console summary's `per class:` line (CP11 contract section 7.2; D88 (2)).

The summary is the command line's, so each test runs it once (fast profile, one core).

Guard: M79 (the summary prints the lowest and the highest class).
"""
import numpy as np
import pytest

import cp11_helpers as m
import mlp_helpers as h

NO_STATEMENTS = ("--no-time-order", "--no-entities")


def expected_line(records):
    """The line exactly as contract 7.2 writes it: each class as the `repr` of its value as
    `task.classes` holds it, each value as the summary writes a score (six significant
    digits), the first in class order among equals."""
    low, high = m.lowest_and_highest(records)
    return (f"per class: lowest {low['class']!r} {low['score']:.6g}, "
            f"highest {high['class']!r} {high['score']:.6g}")


def _assert_per_class_line(proc, out):
    assert proc.returncode == 0, proc.stderr
    doc = h.load_json_strict(out / "profile.json")
    records = doc["headline"]["class_scores"]
    assert [r["class"] for r in records] == doc["task"]["classes"]
    lines, after = m.per_class_line(proc.stdout)
    assert len(lines) == 1, proc.stdout
    assert after, proc.stdout
    assert lines[0] == expected_line(records), (lines[0], records)
    return records


def test_m79_the_summary_prints_the_lowest_and_the_highest_class(tmp_path):
    """M79: one line directly after the `headline:` line names the class with the lowest
    and the class with the highest ROC AUC against the rest, each with its value as the
    summary writes a score (7.2). With the fault there is no such line."""
    frame = m.kclass_frame(900, seed=121)
    proc, out = m.run_cli(tmp_path, frame, "y", *NO_STATEMENTS)
    records = _assert_per_class_line(proc, out)
    scores = [r["score"] for r in records]
    assert max(scores) - min(scores) > 0.01


def test_among_equal_class_values_the_first_in_class_order_is_named(tmp_path):
    """7.2: two columns that give the class together: the class values equal or close;
    whichever they are, the line names the first in class order among equals."""
    frame = m.kclass_frame(600, seed=122)
    noise = np.random.default_rng(122).normal(size=len(frame))
    frame["pair_a"] = m.codes_of(frame["y"].tolist(), m.SORTED_REGIONS) + noise
    frame["pair_b"] = noise
    proc, out = m.run_cli(tmp_path, frame, "y", *NO_STATEMENTS)
    _assert_per_class_line(proc, out)


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_no_per_class_line_with_two_classes_or_a_regression(task, tmp_path):
    """0, 7.2: nothing is added for k = 2 or a regression."""
    if task == "binary":
        frame = m.kclass_frame(600, seed=123)
        frame = frame[frame["y"] != "west"].reset_index(drop=True)
    else:
        frame = h.reg_frame(300, seed=124)
    proc, out = m.run_cli(tmp_path, frame, "y", *NO_STATEMENTS)
    assert proc.returncode == 0, proc.stderr
    assert "per class" not in proc.stdout, proc.stdout
    assert h.load_json_strict(out / "profile.json")["headline"]["class_scores"] is None


def test_a_class_with_a_space_a_comma_or_a_quote_is_written_as_its_repr(tmp_path):
    """7.2: classes 'north east', "o'brien" and 'west, far' (a space, a quote, a comma):
    each named on the one line as its repr, so the line still reads as two classes and two
    values. A line break inside a class cannot be tested here: it cannot be written to a
    CSV cell unquoted, and the summary text is the command line's only (no documented
    function returns it to a Python caller)."""
    names = {"north": "north east", "east": "o'brien", "west": "west, far"}
    frame = m.kclass_frame(900, seed=125)
    frame["y"] = frame["y"].map(names)
    proc, out = m.run_cli(tmp_path, frame, "y", *NO_STATEMENTS)
    records = _assert_per_class_line(proc, out)
    assert [r["class"] for r in records] == ["north east", "o'brien", "west, far"]
    line = m.per_class_line(proc.stdout)[0][0]
    shown = {repr(r["class"]) for r in m.lowest_and_highest(records)}
    assert all(text in line for text in shown), line
