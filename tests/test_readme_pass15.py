"""T103: the README on the fifteenth pass (CP17; D108 to D112): the section "Setting a model's
parameters", what "Choosing the models" says of the lasso and the support vector machine, and the
part of "Predicting ahead" on both arguments.

The README is held to the running package: its commands are run as written (one core, `--out` in
a temporary folder), the summaries it shows are the tool's, each row of its table of ways to give
a value means the same in Python and on the command line, and its numbers are the catalogue's."""
import ast
import re
import shlex

import pytest

import cp17_helpers as t
import mlp_helpers as h

HEADING = "## Setting a model's parameters"
_NUMBER = re.compile(r"-?\d+\.\d+(?:e[+-]?\d+)?")


def _readme():
    return (h.REPO_ROOT / "README.md").read_text(encoding="utf-8")


def _section(heading=HEADING):
    return _readme().split(f"\n{heading}\n", 1)[1].split("\n## ", 1)[0]


def _command(section, holding):
    found = [line for line in section.splitlines()
             if line.startswith("python -m predictable_professor") and holding in line]
    assert len(found) == 1, found
    return shlex.split(found[0])[3:]


def _shown(section, first):
    return re.search(r"```\n(" + re.escape(first) + r".*?)```", section, re.S).group(1).splitlines()


def _run(arguments, out):
    arguments = list(arguments)
    arguments[arguments.index("--out") + 1] = str(out)
    done = h.run_cli([*arguments, "--n-jobs", "1"], as_given=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def _same(printed, shown):
    """The same lines, the numbers with a point within a thousandth of each other."""
    assert [_NUMBER.sub("#", x) for x in printed] == [_NUMBER.sub("#", x) for x in shown]
    ours, theirs = ([float(x) for x in _NUMBER.findall("\n".join(lines))]
                    for lines in (printed, shown))
    assert ours == pytest.approx(theirs, rel=1e-3)


def test_the_section_stands_between_the_models_and_predicting_ahead():
    text = _readme()
    places = [text.index(f"\n{x}\n") for x in ("## Choosing the models", HEADING, "## Predicting ahead")]
    assert places == sorted(places)


def test_the_worked_example_prints_what_the_readme_shows(tmp_path):
    section = _section()
    printed = _run(_command(section, "svm.C=0.1:100:x10"), tmp_path / "out")
    shown = _shown(section, "task:")
    _same(printed[:-1], shown[:-1])
    assert printed[-1].startswith("wrote profile.json and predictions.csv to ")
    doc = h.load_json_strict(tmp_path / "out" / "profile.json")
    assert len(doc["models"]) == 3 * 2 + 4 and doc["input"]["folds"] == 10


def test_the_python_lines_are_the_same_call(tmp_path):
    """The block is run as it stands but on one core: the same result as the command's."""
    from contextlib import redirect_stdout
    import io
    import os

    block = re.search(r"```python\n(.*?)```", _section(), re.S).group(1)
    assert block.count("group_col=False,") == 1
    block = block.replace("group_col=False,", "group_col=False, n_jobs=1,")
    here, said = os.getcwd(), io.StringIO()
    os.chdir(h.REPO_ROOT)
    try:
        with redirect_stdout(said):
            names = {}
            exec(compile(block, "README.md", "exec"), names)
    finally:
        os.chdir(here)
    assert said.getvalue().strip()
    _run(_command(_section(), "svm.C=0.1:100:x10"), tmp_path / "out")
    told = h.load_json_strict(tmp_path / "out" / "profile.json")
    ours = names["result"].to_dict()
    assert ours["input"]["params"] == told["input"]["params"]
    assert ours["headline"] == told["headline"] and ours["cv"] == told["cv"]


def test_each_way_to_give_a_value_means_the_same_in_python_and_on_the_command_line():
    from predictable_professor import params as P

    lines = [line for line in _section().splitlines() if line.startswith("| ") and "`{" in line]
    assert len(lines) == 6
    pairs = 0
    for line in lines:
        _, python, command, *_ = [cell.strip() for cell in line.strip("|").split(" | ")]
        given = [ast.literal_eval(x) for x in re.findall(r"`(\{.*?\}+)`", python)]
        texts = re.findall(r"`([^`]+)`", command)
        assert len(given) == len(texts), line
        for mapping, text in zip(given, texts):
            family, name, value = P.read_text(text)
            (parameter, said), = mapping.items()
            assert name == parameter, line
            task = t.REG if family == "linear" else t.CLF
            read = [P.check({family: {name: v}}, (family,), (task,))[task] for v in (value, said)]
            assert read[0] == read[1] and read[0][family][name], line
            pairs += 1
    assert pairs == 8


def test_what_it_says_of_the_limits_is_so():
    from predictable_professor import params as P

    text = " ".join(_section().split())
    assert "at most 200 values for a parameter and 1,000 settings" in text
    assert (P.MAX_VALUES, P.MAX_SETTINGS) == (200, 1000)
    assert "from 2 to 20, is 5 when you say nothing" in text


def test_the_parameters_it_names_are_those_there_are():
    from predictable_professor import params as P

    rows = [line for line in _section().splitlines() if re.match(r"\| `\w+` \| `", line)]
    assert [re.match(r"\| `(\w+)`", r).group(1) for r in rows] == list(P.FAMILIES)
    for row in rows:
        family = re.match(r"\| `(\w+)`", row).group(1)
        known = {p.name for specs in P.PROFILE[family].values() for p in specs}
        named = [n for n in re.findall(r"`(\w+)`", row.split(" | ", 1)[1])]
        assert named and set(named) <= known, (family, set(named) - known)


def test_the_commands_that_list_the_parameters_run():
    for command in ("params --family svm", "params"):
        assert f"python -m predictable_professor {command}\n" in _section()
        done = h.run_cli(command.split(), as_given=True)
        assert done.returncode == 0 and "max_rows" in done.stdout, done.stderr
    assert "params --forecast" in _section("## Predicting ahead")
    done = h.run_cli(["params", "--forecast"], as_given=True)
    assert done.returncode == 0 and "memory_half_lives" in done.stdout


def test_the_models_table_has_a_row_for_each_family_with_its_count():
    from predictable_professor import models

    text = _section("## Choosing the models")
    rows = re.findall(r"^\| `(\w+)` \| (.*?) \| (\d+)(?: \(`tree-0`\))? \| (.*?) \|$", text, re.M)
    assert [r[0] for r in rows] == list(models.FAMILY_NAMES)
    for name, _, count, fast in rows:
        for task in (t.CLF, t.REG):
            family, = models.builtin_families(task, "full", (name,), 1000)
            assert len(family["grid"]) == int(count), name
        assert (fast == "1") == (name in ("linear", "tree")), name
    said = " ".join(text.split())
    for word in ("ridge regression", "lasso regression", "random forest", "gradient boosting",
                 "support vector machine"):
        assert word in said, word
    assert "not probabilities" in said and "at most 5,000 rows" in said and "svm_rows_drawn" in said
    from predictable_professor import params as P
    assert P.defaults("svm", t.CLF)["max_rows"] == 5000


def test_the_options_table_has_a_row_for_each_option():
    lines = _section("## Command line").splitlines()
    for option in ("--folds", "--param"):
        assert len([x for x in lines if x.startswith(f"| `{option}` |")]) == 1, option


@pytest.mark.skipif(not hasattr(__import__("predictable_professor"), "forecast"), reason="no forecast()")
def test_the_forecast_example_prints_what_the_readme_shows(tmp_path):
    section = _section("## Predicting ahead")
    command = _command(section, "sarima.p=0:2:1")
    printed = _run(command, tmp_path / "out")
    shown = next(b.splitlines() for b in re.findall(r"```\n(120 rows.*?)```", section, re.S)
                 if "setting:" in b)
    shown = [x for x in shown if x.strip() != "..."]
    _same(printed[:len(shown)], shown)
    doc = h.load_json_strict(tmp_path / "out" / "forecast.json")
    runs = [r["params"] for r in doc["series"][0]["models"] if r["family"] == "sarima"]
    assert [r["order"] for r in runs] == [[p, 1, q] for p in range(3) for q in range(3)]
    assert all(r["seasonal_order"] == [0, 1, 1, 12] for r in runs)


def test_the_readme_names_nothing_under_verify_or_tests():
    assert not re.search(r"\b(?:verify|tests)/", _readme())
