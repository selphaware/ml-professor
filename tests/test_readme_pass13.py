"""The README's section on predicting ahead says what the tool does (D94 to D98)."""
import re
import shlex

import pytest

import cp14_helpers as c
import mlp_helpers as h

pytestmark = c.needs_forecast


def _section():
    text = (h.REPO_ROOT / "README.md").read_text(encoding="utf-8")
    return text.split("\n## Predicting ahead\n", 1)[1].split("\n## ", 1)[0]


def test_the_command_prints_what_the_readme_shows(tmp_path):
    section = _section()
    command = re.search(r"-m predictable_professor (forecast .*)", section).group(1)
    arguments = shlex.split(command)
    arguments[arguments.index("--out") + 1] = str(tmp_path / "out")
    done = h.run_cli(arguments, as_given=True)
    assert done.returncode == 0, done.stderr
    shown = re.search(r"```\n(120 rows.*?)```", section, re.S).group(1).splitlines()
    shown = [line for line in shown if line.strip() != "..."]
    printed = done.stdout.splitlines()[:4]
    # The words exactly; the numbers to 0.1%, as a SARIMA's last digits are the machine's (spec 13.9).
    decimal = r"-?\d+\.\d+"
    assert [re.sub(decimal, "#", line) for line in printed] == [re.sub(decimal, "#", line)
                                                                for line in shown]
    numbers = [[float(x) for x in re.findall(decimal, "\n".join(lines))] for lines in (printed, shown)]
    assert len(numbers[0]) == 7 and numbers[0] == pytest.approx(numbers[1], rel=1e-3)


def test_the_attributes_and_the_files_exist(tmp_path):
    import predictable_professor

    section = _section()
    result = predictable_professor.forecast(str(h.REPO_ROOT / "examples" / "shop_sales.csv"), "sales",
                                            "month", steps=2, models=["linear"], out_dir=tmp_path)
    for name in set(re.findall(r"result\.(\w+)", section)):
        assert hasattr(result, name), name
    assert set(re.findall(r"`(\w+\.(?:csv|json))`", section)) == {
        p.name for p in tmp_path.iterdir()}


def test_the_example_table_is_what_its_script_writes(tmp_path):
    import csv
    import runpy

    made = runpy.run_path(str(h.REPO_ROOT / "examples" / "make_shop_sales.py"))["rows"]()
    with open(h.REPO_ROOT / "examples" / "shop_sales.csv", newline="", encoding="utf-8") as f:
        kept = list(csv.reader(f))[1:]
    assert [[str(cell) for cell in row] for row in made] == kept


def test_the_numbers_it_states_are_the_tools():
    from predictable_professor import ahead, series
    from predictable_professor.spacing import MAX_SEASON

    text = " ".join(_section().split())
    assert f"1 to {ahead.MAX_STEPS}" in text and MAX_SEASON == 60
    assert f"at least {series.MIN_ROWS} rows" in text
    assert f"60 rows allow {series.most_steps(60)} steps, 144 allow {series.most_steps(144)}" in text
    assert "latest 3,000 rows" in text and ahead.MAX_SERIES_ROWS == 3000
    assert "Up to five series" in text and ahead.MAX_SERIES == 5
    assert "By default it runs `linear`, `forest`, `boosting` and `sarima`" in text
    assert ahead.DEFAULT_FAMILIES == ("linear", "forest", "boosting", "sarima")
