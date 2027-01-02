"""Dates, gaps, scales and odd tables: a result or a named error, never another (spec 13.2)."""
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def _spacing(stamps, form="datetime"):
    from predictable_professor.spacing import read_spacing

    keys = pd.DatetimeIndex(stamps).to_numpy("datetime64[ns]") if form == "datetime" else stamps
    return read_spacing(keys, form)


@pytest.mark.parametrize("stamps, unit, season, following", [
    (pd.date_range("2015-01-01", periods=61, freq="MS"), "monthly", 12, "2020-02-01"),
    (pd.date_range("2015-01-31", periods=61, freq="ME"), "monthly", 12, "2020-02-29"),
    (pd.date_range("2015-01-01", periods=61, freq="BME"), "monthly", 12, "2020-02-28"),
    (pd.date_range("2000-03-31", periods=60, freq="QE"), "quarterly", 4, "2015-03-31"),
    (pd.date_range("1950-01-01", periods=60, freq="YS"), "yearly", 1, "2010-01-01"),
    (pd.date_range("2020-01-01", periods=90), "daily", 7, "2020-03-31"),
    (pd.bdate_range("2020-01-01", periods=90), "business days", 5, "2020-05-06"),
    (pd.date_range("2020-01-05", periods=90, freq="7D"), "weekly", 52, "2021-09-26"),
    (pd.date_range("2020-01-01", periods=90, freq="h"), "hourly", 24, "2020-01-04 18:00"),
    (pd.date_range("2020-01-01", periods=90, freq="30min"), "half-hourly", 48,
     "2020-01-02 21:00"),
])
def test_the_calendar_is_read(stamps, unit, season, following):
    found = _spacing(stamps)
    assert (found["unit"], found["season"], found["regular"]) == (unit, season, True)
    assert pd.Timestamp(found["next"](1)[0]) == pd.Timestamp(following)


def test_dates_written_as_numbers_follow_the_calendar():
    stamps = pd.bdate_range("2024-01-01", periods=60)
    table = pd.DataFrame({"day": stamps.strftime("%Y%m%d").astype(int),
                          "y": c.walk(60)["y"]})
    result = c.forecast(table, steps=2, models=["linear"])
    assert c.one(result)["spacing"] == "business days"
    assert result.forecast["time"].tolist() == [20240325, 20240326]


def test_uneven_rows_give_no_dates_and_say_so():
    rng = np.random.default_rng(0)
    stamps = np.sort(rng.choice(c.days(900), 120, replace=False))
    result = c.forecast(c.walk(120).assign(day=stamps), steps=2, models=["linear"])
    assert result.forecast["time"].isna().all()
    assert c.one(result)["season"] == 1
    assert c.codes(result, "day") == ["uneven_spacing"]


def test_a_few_missing_days_are_counted():
    table = c.walk(200).drop(index=[50, 51, 120]).reset_index(drop=True)
    result = c.forecast(table, steps=2, models=["linear"])
    message = result.warnings.set_index("code").loc["uneven_spacing", "message"]
    assert "2 gap(s)" in message
    assert result.forecast["time"][0].startswith("2020-07-19")


def test_the_order_of_the_file_does_not_matter():
    table = c.driven(n=150)
    mixed = table.sample(frac=1, random_state=3)
    a = c.forecast(table, steps=2)
    b = c.forecast(mixed, steps=2)
    assert a.to_dict()["series"] == b.to_dict()["series"]
    position = {day: i for i, day in enumerate(mixed["day"])}
    assert b.backtest["row"].tolist() == [position[table["day"][r]] for r in a.backtest["row"]]


def test_the_season():
    table = c.seasonal(n=160)
    known = c.one(c.forecast(table, "month", steps=2, models=["linear"]))
    assert (known["season"], known["season_decided_by"]) == (12, "spacing")
    for none in (False, 1):
        said = c.one(c.forecast(table, "month", steps=2, models=["linear"], season=none))
        assert (said["season"], said["season_decided_by"]) == (1, "declared")
        assert "last_season" not in [m["config"] for m in said["models"]]
    counted = table.assign(month=np.arange(160))
    assert c.one(c.forecast(counted, "month", steps=2, models=["linear"]))["season"] == 1
    twelve = c.one(c.forecast(counted, "month", steps=2, models=["linear"], season=12))
    assert (twelve["season"], twelve["season_decided_by"]) == (12, "declared")
    short = c.forecast(c.seasonal(n=40), "month", models=["linear"])
    assert c.one(short)["season"] == 1 and "season_not_used" in c.codes(short)


def test_older_rows_are_left_out_and_counted():
    result = c.forecast(c.walk(3100), steps=1, models=["linear"])
    rows = dict(zip(result.rows["item"], result.rows["count"]))
    assert rows["dropped_row_cap"] == 100 and rows["training"] + rows["holdout"] == 3000
    assert "older_rows_left_out" in c.codes(result)
    assert result.backtest["row"].max() == 3099


@pytest.mark.parametrize("change", [
    lambda t: t.assign(y=t["y"].round().astype(int)),
    lambda t: t.assign(y=[Decimal(str(round(v, 3))) for v in t["y"]]),
    lambda t: t.assign(y=t["y"].astype("Float64")),
    lambda t: t.assign(y=t["y"] * 1e150),
    lambda t: t.assign(y=t["y"] * 1e-150),
    lambda t: t.assign(day=t["day"].dt.strftime("%Y-%m-%d")),
    lambda t: t.assign(day=t["day"].dt.tz_localize("Europe/London")),
    lambda t: t.assign(day=np.arange(len(t)) * 0.25),
    lambda t: t.assign(big=1e300, text="same", when=t["day"], code=np.arange(len(t))),
    lambda t: t.assign(y=t["y"].where(t.index != 7, np.inf)),
    lambda t: t.assign(y=t["y"].where(t.index < 100, t["y"][99])),
    lambda t: t.assign(y=(t["y"] > 100).astype(int)),
])
def test_an_odd_table_still_gives_a_result(change):
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        result = c.forecast(change(c.walk(140)), steps=2)
    assert not heard, [str(w.message) for w in heard]
    assert np.isfinite(result.forecast["forecast"].astype(float)).all()


@pytest.mark.parametrize("code, change", [
    ("task_unsupported", lambda t: t.assign(y=np.where(t.index % 2 == 0, "a", "b"))),
    ("target_constant", lambda t: t.assign(y=1.0)),
    ("too_few_rows", lambda t: t.head(39)),
    ("time_column_invalid", lambda t: t.assign(day="soon")),
    ("non_finite_score", lambda t: t.assign(y=t["y"] * 1e200)),
])
def test_a_table_that_cannot_be_predicted_stops_by_name(code, change):
    c.stopped(code, c.forecast, change(c.walk(140)), steps=2)


def test_skill_has_no_value_where_a_simple_guess_is_exact():
    table = c.walk(200)
    table.loc[100:, "y"] = 5.0
    result = c.forecast(table, steps=2)
    assert result.headline["skill"] is None
    assert "skill_undefined" in c.codes(result)


@pytest.mark.parametrize("slope", [0.1, 1e-7, 12345.678])
def test_a_straight_line_has_no_skill_to_speak_of(slope):
    """The straight-line guess is wrong by rounding alone: null, not a number of 1e10."""
    table = c.walk(150).assign(y=7.7 + slope * np.arange(150))
    result = c.forecast(table, steps=3)
    assert result.headline["skill"] is None and "skill_undefined" in c.codes(result)
    ahead = result.forecast["forecast"].astype(float)
    np.testing.assert_allclose(ahead, 7.7 + slope * np.arange(150, 153), rtol=1e-6)
