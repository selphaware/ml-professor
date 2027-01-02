"""The output of `forecast()`: what the files hold and how they agree (spec 13.6)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast

SERIES_KEYS = {"name", "n_rows", "training_rows", "holdout_rows", "n_origins", "first_time",
               "train_end", "holdout_start", "last_time", "last_value", "spacing", "regular",
               "season", "season_decided_by", "n_past_values", "headline", "steps", "forecast",
               "range_level", "cv", "models"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("forecast")
    table = c.driven(n=240, seed=2)
    table.loc[[5, 100], "y"] = np.nan
    result = c.forecast(table, steps=4, out_dir=folder)
    return table, result, folder


def test_the_parts_of_the_document(made):
    _, result, folder = made
    document = json.loads((folder / "forecast.json").read_text(encoding="utf-8"))
    assert document == result.to_dict()
    assert list(document) == ["meta", "input", "rows", "columns", "headline", "series",
                              "warnings", "limitations"]
    assert document["meta"]["kind"] == "forecast" and document["meta"]["tool"] == "predictable-professor"
    assert "statsmodels" in document["meta"]["versions"]
    # The fourteenth pass adds one key, null in a run that names no `predalpha` (D59, D105).
    assert set(document["series"][0]) - {"how_far"} == SERIES_KEYS
    assert document["series"][0].get("how_far") is None
    assert len(document["limitations"]) == 7
    # The fifteenth pass adds two keys to `input` (D59, D108, D111).
    assert set(document["input"]) - {"folds", "params"} == {
        "source", "kind", "target", "time_col", "time_zone", "steps", "season", "group_col", "roles",
        "models", "max_iter", "n_rows", "n_columns"}


def test_every_row_is_accounted_for(made):
    table, result, _ = made
    rows = dict(zip(result.rows["item"], result.rows["count"]))
    assert rows["loaded"] == len(table) == sum(v for k, v in rows.items() if k != "loaded")
    assert rows["dropped_missing_target"] == 2
    assert set(result.columns["name"]) == set(table.columns)


def test_the_numbers_follow_from_the_backtest(made):
    table, result, folder = made
    back = pd.read_csv(folder / "backtest.csv")
    assert list(back.columns) == ["series", "origin_row", "step", "row", "time", "y_true",
                                  "y_pred", "y_simple"]
    np.testing.assert_array_equal(back["y_true"], table["y"].to_numpy()[back["row"]])
    assert (pd.to_datetime(back["time"]).to_numpy()
            == table["day"].to_numpy()[back["row"]]).all()
    skills = []
    for record in c.one(result)["steps"]:
        part = back[back["step"] == record["step"]]
        model = np.mean((part["y_true"] - part["y_pred"]) ** 2)
        simple = np.mean((part["y_true"] - part["y_simple"]) ** 2)
        assert record["rmse"] == pytest.approx(math.sqrt(model), rel=1e-12)
        assert record["simple_rmse"] == pytest.approx(math.sqrt(simple), rel=1e-12)
        assert record["simple_rmse"] == min(record["simple_rmses"].values())
        assert record["mae"] == pytest.approx(np.mean(abs(part["y_true"] - part["y_pred"])))
        assert record["skill"] == pytest.approx(1 - model / simple, abs=1e-12)
        skills.append(record["skill"])
    assert result.headline["skill"] == pytest.approx(np.mean(skills), abs=1e-12)


def test_the_tables_are_the_document(made):
    _, result, folder = made
    ahead = pd.read_csv(folder / "forecast.csv")
    assert list(ahead.columns) == ["series", "step", "time", "forecast", "low", "high", "simple"]
    assert ahead["step"].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(ahead["forecast"], result.forecast["forecast"].astype(float))
    assert (ahead["low"] <= ahead["high"]).all()
    assert ahead["time"][0].startswith("2020-08-28")           # the day after the last row
    assert result.steps["step"].tolist() == [1, 2, 3, 4]
    assert result.models["chosen"].sum() == 1
    result.to_dict()["series"].clear()
    assert result.to_dict()["series"], "to_dict gives a copy"


def test_the_range_holds_four_errors_in_five(made):
    _, result, _ = made
    back = result.backtest
    for record in c.one(result)["forecast"]:
        errors = (back["y_true"] - back["y_pred"])[back["step"] == record["step"]]
        low, high = record["low"] - record["forecast"], record["high"] - record["forecast"]
        assert 0.8 <= errors.between(low - 1e-9, high + 1e-9).mean() <= 0.9


def test_the_same_call_gives_the_same_result_at_any_n_jobs():
    table = c.driven(n=150)
    options = {"steps": 2, "models": ["forest", "boosting", "sarima"]}
    first = c.forecast(table, **options, n_jobs=1)
    second = c.forecast(table, **options, n_jobs=2)
    pd.testing.assert_frame_equal(first.backtest, second.backtest, check_exact=True)
    assert first.to_dict()["series"] == second.to_dict()["series"]


def test_the_verdict():
    from predictable_professor.ahead import _verdict

    assert _verdict("sarima", 0.3, (0.1, 0.4)) == "yes"
    assert _verdict("sarima", 0.3, (-0.1, 0.4)) == "unclear"
    assert _verdict("sarima", 0.3, None) == "unclear"
    assert _verdict("sarima", 0.0, (0.1, 0.4)) == "no"
    assert _verdict("simple", None, None) == _verdict("sarima", None, None) == "no"


def test_the_interval_and_when_there_is_none():
    long = c.one(c.forecast(c.seasonal(n=240), "month", steps=3))["headline"]
    assert long["skill_low"] <= long["skill"] <= long["skill_high"]
    assert long["interval_reason"] is None and long["beats_simple_guess"] == "yes"
    short = c.forecast(c.seasonal(n=80), "month", steps=3)
    assert c.one(short)["headline"]["skill_low"] is None
    assert "no_interval" in c.codes(short)


def test_a_simple_guess_is_used_where_no_model_did_better():
    """White noise: its average is the best that can be done, and the result says so."""
    rng = np.random.default_rng(1)
    table = pd.DataFrame({"day": c.days(300), "y": rng.normal(size=300)})
    result = c.forecast(table, steps=3, models=["forest"])
    record = c.one(result)
    assert record["headline"]["model"] == "training_mean"
    assert record["headline"]["beats_simple_guess"] == "no"
    assert "simple_guess_used" in c.codes(result)
    np.testing.assert_allclose(result.forecast["forecast"].astype(float), table["y"].mean())


def test_a_near_perfect_skill_is_questioned():
    curve = pd.DataFrame({"month": c.months(150), "y": np.arange(150.0) ** 2})
    assert "near_perfect_headline" in c.codes(c.forecast(curve, "month", steps=3))
    assert "near_perfect_headline" not in c.codes(c.forecast(c.seasonal(), "month", steps=3))


def test_the_interval_draws_blocks_as_long_as_the_forecast():
    """A hundred and twenty origins, good for thirty and bad for thirty by turns. Drawn in
    blocks of thirty some resamples are nearly all good or all bad; drawn one by one every
    resample is a mixture."""
    from predictable_professor.series import skill_interval

    guess = np.ones((120, 1))
    model = np.tile(np.r_[np.zeros(30), np.full(30, 2.0)], 2)[:, None]
    (low, high), reason = skill_interval(model, guess, 30, 0)
    assert reason is None and low < -0.8 and high > 0.8
    assert skill_interval(model, guess, 31, 0)[0] is None       # not four blocks
    (low, high), _ = skill_interval(model, guess, 1, 0)         # blocks of five
    assert -0.6 < low < high < 0.6
