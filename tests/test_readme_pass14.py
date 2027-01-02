"""The README's section on how far a price will move says what the tool does (D103 to D106)."""
import re
import shlex

import pytest

import cp14_helpers as c
import mlp_helpers as h

pytestmark = c.needs_forecast


def _section():
    text = (h.REPO_ROOT / "README.md").read_text(encoding="utf-8")
    return text.split("\n## How far a price will move\n", 1)[1].split("\n## ", 1)[0]


def test_the_command_prints_what_the_readme_shows(tmp_path):
    section = _section()
    command = re.search(r"-m predictable_professor (forecast .*)", section).group(1)
    arguments = shlex.split(command)
    arguments[arguments.index("--out") + 1] = str(tmp_path / "out")
    done = h.run_cli(arguments, as_given=True)
    assert done.returncode == 0, done.stderr
    shown = re.search(r"```\n(2000 rows.*?)```", section, re.S).group(1).splitlines()
    shown = [line for line in shown if line.strip() != "..."]
    printed = done.stdout.splitlines()[:5]
    decimal = r"-?\d+\.\d+"
    assert [re.sub(decimal, "#", line) for line in printed] == [re.sub(decimal, "#", line)
                                                                for line in shown]
    numbers = [[float(x) for x in re.findall(decimal, "\n".join(lines))] for lines in (printed, shown)]
    assert len(numbers[0]) == 13 and numbers[0] == pytest.approx(numbers[1], rel=1e-3)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "backtest.csv", "forecast.csv", "forecast.json", "how_far.csv"]


def test_what_the_python_lines_read_is_there():
    import predictable_professor

    section = _section()
    result = predictable_professor.forecast(str(h.REPO_ROOT / "examples" / "share_price.csv"), "close",
                                            "day", models=["predalpha"], n_jobs=1)
    for name in set(re.findall(r"result\.(\w+)", section)):
        assert hasattr(result, name), name
    far = result.to_dict()["series"][0]["how_far"]
    for key in set(re.findall(r'far\["(\w+)"\]', section)):
        assert key in far, key
    assert far["skill"] == pytest.approx(0.0567532, rel=1e-3) and "skill is 0.06" in section
    assert far["beats_simple_guess"] == "unclear" and far["change"] == "percent"


def test_the_example_table_is_what_its_script_writes():
    import csv
    import runpy

    made = runpy.run_path(str(h.REPO_ROOT / "examples" / "make_share_price.py"))["rows"]()
    with open(h.REPO_ROOT / "examples" / "share_price.csv", newline="", encoding="utf-8") as f:
        kept = list(csv.reader(f))[1:]
    assert [[str(cell) for cell in row] for row in made] == kept


def test_the_numbers_it_states_are_the_tools():
    from predictable_professor import ahead, moves

    text = " ".join(_section().split())
    assert "326 rows at least" in text and "more than 120 changes" in text and moves.WARMUP == 120
    assert "nine rows in ten" in text and moves.RANGE_LEVEL == 0.9
    assert "the latest 20, of the latest 250" in text and (moves.SHORT, moves.LONG) == (20, 250)
    assert "in no default set" in text and "predalpha" not in ahead.DEFAULT_FAMILIES
    assert "investment advice" in text
