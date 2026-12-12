"""T84: the judge's two other tools exit 0 on the application, strictly, after the tenth
pass (CP11 contract sections 8.6, 8.7, 8.8; D85, D88).

The strict form, as `tests/test_judge_tools_pass9.py` is: each test asks
`test_judge_tools.run_tool` for the tool's one run of the session, so the files of that
kind together cost one run of each tool, and asserts exit code 0. Nothing is open: a pair
or a table that fails, on neither list of stated limits, fails the tool. With three or
more classes the battery's runs of the tenth pass and the generated tables of its series
(numbered from 2,000,000) are among them. Red until the tasks of the tenth pass before
T84 are built (D78 point 8).
"""
import test_judge_tools as j


def _assert_exit_0(tool, tmp_path_factory):
    script, timeout = tool
    code, _, tail = j.run_tool(script, timeout, tmp_path_factory)
    assert code == 0, f"{script} exited {code}; its last lines:\n{tail}"


def test_the_perturbation_battery_exits_0(tmp_path_factory):
    """Every pair of the battery holds or is a stated limit, the multiclass runs too."""
    _assert_exit_0(j.BATTERY, tmp_path_factory)


def test_the_generated_tables_exit_0(tmp_path_factory):
    """Every generated table agrees with the reference or is a stated limit, the tenth
    pass's series too."""
    _assert_exit_0(j.TABLES, tmp_path_factory)
