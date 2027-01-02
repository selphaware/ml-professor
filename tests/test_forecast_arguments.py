"""What `forecast()` and its command take and refuse (spec 13.1, 13.7)."""
import inspect
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

import cp14_helpers as c
import mlp_helpers as h

pytestmark = c.needs_forecast


def test_the_public_names_and_the_signature():
    import predictable_professor

    # D59, D108, D111: the fifteenth pass adds one function, and `folds` and `params` at the end.
    assert set(predictable_professor.__all__) - {"model_params"} == {
        "profile", "ProfileResult", "forecast", "ForecastResult"}
    parameters = inspect.signature(predictable_professor.forecast).parameters
    said = {n: p.default for n, p in parameters.items() if n not in ("data", "target", "time_col")}
    thirteenth = {"steps": 1, "season": None, "group_col": None, "roles": None, "models": None,
                  "max_iter": 1000, "seed": 0, "out_dir": None, "n_jobs": -1}
    assert said in (thirteenth, {**thirteenth, "folds": 3, "params": None})
    assert list(parameters)[:4] == ["data", "target", "time_col", "steps"]


@pytest.mark.parametrize("bad", [
    {"steps": 0}, {"steps": 61}, {"steps": 2.0}, {"steps": True}, {"steps": "3"},
    {"season": 0}, {"season": 61}, {"season": True}, {"season": 12.0}, {"season": "month"},
    {"models": []}, {"models": "sarima"}, {"models": ["arima"]}, {"models": ["Sarima"]},
    {"models": [1]}, {"max_iter": 0}, {"max_iter": True}, {"seed": -1}, {"n_jobs": 0},
    {"group_col": 3}, {"group_col": "y"}, {"group_col": "day"}, {"roles": ["x"]},
    {"roles": {"y": "feature"}}, {"roles": {"day": "excluded"}}, {"roles": {"x": "keep"}},
])
def test_an_argument_outside_the_contract_is_an_input_error(bad):
    c.stopped("input_error", c.forecast, c.walk(60), **bad)


@pytest.mark.parametrize("time_col", [None, False, 3])
def test_a_forecast_needs_a_time_column(time_col):
    said = c.stopped("input_error", c.forecast, c.walk(60), time_col)
    assert "time_col" in said


def test_arguments_are_refused_before_the_table_is_read(tmp_path):
    c.stopped("input_error", c.forecast, str(tmp_path / "none.csv"), steps=0)


def test_columns_that_are_not_there():
    for options in ({"time_col": "when"}, {"group_col": "shop"}, {"roles": {"x": "feature"}}):
        c.stopped("column_not_found", c.forecast, c.walk(60), **options)


def test_the_families_run_in_the_fixed_order_and_a_missing_default_is_named():
    table = c.walk(120)
    first = c.forecast(table, models=["sarima", "linear"])
    second = c.forecast(table, models=("linear", "sarima", "linear"))
    third = c.forecast(table, models={"linear", "sarima"})
    assert first.to_dict()["input"]["models"] == ["linear", "sarima"]
    for other in (second, third):
        pd.testing.assert_frame_equal(first.backtest, other.backtest)
    message = first.warnings.set_index("code").loc["default_family_left_out", "message"]
    assert "forest, boosting" in message
    usual = c.forecast(table, models=None)
    assert usual.to_dict()["input"]["models"] == ["linear", "forest", "boosting", "sarima"]
    assert "default_family_left_out" not in c.codes(usual)
    named = c.forecast(table, models=["linear", "forest", "boosting", "sarima", "tree"])
    assert "default_family_left_out" not in c.codes(named)


def test_profile_still_has_no_sarima():
    """It predicts ahead of a series: `profile()` measures rows, and says what it has."""
    import predictable_professor

    c.stopped("input_error", predictable_professor.profile, c.walk(60), "y", time_col="day",
              group_col=False, models=["sarima"])


def _command(*arguments):
    return subprocess.run([sys.executable, "-m", "predictable_professor", "forecast", *arguments],
                          cwd=h.REPO_ROOT, capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def test_the_command_writes_what_the_function_returns(tmp_path):
    table = c.seasonal(n=120)
    path = tmp_path / "t.csv"
    table.to_csv(path, index=False)
    out = tmp_path / "deep" / "out"
    done = _command("--data", str(path), "--target", "y", "--time-col", "month", "--steps", "3",
                    "--season", "12", "--models", "linear,sarima", "--out", str(out),
                    "--n-jobs", "1")
    assert done.returncode == 0, done.stderr
    assert sorted(os.listdir(out)) == ["backtest.csv", "forecast.csv", "forecast.json"]
    direct = c.forecast(str(path), "month", steps=3, season=12)
    written = json.loads((out / "forecast.json").read_text(encoding="utf-8"))
    mine = direct.to_dict()
    for document in (written, mine):
        document["meta"].pop("timing")
    assert written == mine
    back = pd.read_csv(out / "backtest.csv")
    pd.testing.assert_series_equal(back["y_pred"], direct.backtest["y_pred"], check_exact=False,
                                   rtol=1e-12)
    assert "season 12" in done.stdout and "step 3 " in done.stdout


@pytest.mark.parametrize("extra", [
    ["--season", "12", "--no-season"], ["--models", "linear,"], ["--models", "arima"],
    ["--models", "linear", "--models", "sarima"], ["--steps", "two"], ["--role", "x"],
])
def test_a_command_line_that_cannot_be_read_is_exit_2(extra, tmp_path):
    done = _command("--data", "t.csv", "--target", "y", "--time-col", "day", "--out",
                    str(tmp_path / "o"), *extra)
    assert done.returncode == 2 and not (tmp_path / "o").exists()


def test_a_named_error_is_exit_3(tmp_path):
    path = tmp_path / "t.csv"
    c.walk(60).to_csv(path, index=False)
    done = _command("--data", str(path), "--target", "y", "--time-col", "day", "--steps", "40",
                    "--out", str(tmp_path / "o"))
    assert done.returncode == 3 and done.stderr.startswith("error: steps_too_large:")
    assert not (tmp_path / "o").exists()
