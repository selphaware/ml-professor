"""The dates of a forecast: the calendar of the rows, on the clock they are written in (D101)."""
import datetime

import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def _made(times, steps=3, **options):
    y = 100 + np.random.default_rng(1).normal(size=len(times)).cumsum()
    return c.forecast(pd.DataFrame({"at": times, "y": y}), "at", steps=steps, models=["linear"],
                      **options)


def _monthly(day, n=80):
    """The `day` of every month from January 2015, or the month's last day where it has no such."""
    first = pd.date_range("2015-01-01", periods=n, freq="MS")
    return first + pd.to_timedelta(np.minimum(day, first.days_in_month) - 1, unit="D")


@pytest.mark.parametrize("times, unit, season, following", [
    (_monthly(30), "monthly", 12, ["2021-09-30", "2021-10-30", "2021-11-30"]),
    (_monthly(29), "monthly", 12, ["2021-09-29", "2021-10-29", "2021-11-29"]),
    (_monthly(31), "monthly", 12, ["2021-09-30", "2021-10-31", "2021-11-30"]),
    (_monthly(15), "monthly", 12, ["2021-09-15", "2021-10-15", "2021-11-15"]),
    (pd.date_range("2015-01-01", periods=81, freq="BME"), "monthly", 12,
     ["2021-10-29", "2021-11-30", "2021-12-31"]),
    (pd.date_range("2015-01-01", periods=81, freq="BMS"), "monthly", 12,
     ["2021-10-01", "2021-11-01", "2021-12-01"]),
    (pd.date_range("2015-01-01", periods=81, freq="WOM-3FRI"), "monthly", 12,
     ["2021-10-15", "2021-11-19", "2021-12-17"]),
    (pd.date_range("1960-02-01", periods=60, freq="YE-FEB"), "yearly", 1,
     ["2020-02-29", "2021-02-28", "2022-02-28"]),
    (pd.date_range("2024-01-02 16:00", periods=200, freq="B"), "business days", 5,
     ["2024-10-08 16:00", "2024-10-09 16:00", "2024-10-10 16:00"]),
])
def test_the_next_dates_follow_the_days_of_the_rows(times, unit, season, following):
    result = _made(times)
    assert (c.one(result)["spacing"], c.one(result)["season"]) == (unit, season)
    assert result.forecast["time"].tolist() == [pd.Timestamp(t).isoformat() for t in following]


def test_a_last_trading_day_moved_by_a_holiday_is_still_one():
    times = pd.date_range("2015-01-01", periods=81, freq="BME").to_series().reset_index(drop=True)
    times[3::12] -= pd.Timedelta(days=1)            # a Good Friday once a year
    times[3::12] -= pd.to_timedelta((times[3::12].dt.day_of_week == 6) * 2, unit="D")
    assert _made(times).forecast["time"][0] == "2021-10-29T00:00:00"


def test_months_with_no_day_to_carry_on_give_a_season_and_no_dates():
    rng = np.random.default_rng(4)
    first = pd.date_range("2015-01-01", periods=80, freq="MS")
    result = _made(first + pd.to_timedelta(rng.integers(24, 28, size=80), unit="D"))
    assert c.one(result)["season"] == 12
    assert result.forecast["time"].isna().all() and "no_dates_ahead" in c.codes(result)


@pytest.mark.parametrize("times, following", [
    ([int(d.strftime("%Y%m")) for d in _monthly(1)], [202109, 202110, 202111]),
    ([int(d.strftime("%Y%m%d")) for d in _monthly(31)], [20210930, 20211031, 20211130]),
    (np.arange(1960, 2025), [2025, 2026, 2027]),
    (np.arange(1960, 2025) * 1.0, [2025, 2026, 2027]),
    (np.arange(100) * 0.5, [50.0, 50.5, 51.0]),
])
def test_whole_numbers_that_are_times_are_written_as_whole_numbers(times, following, tmp_path):
    result = _made(times, out_dir=tmp_path)
    made = result.to_dict()["series"][0]
    assert [f["time"] for f in made["forecast"]] == following
    assert [type(f["time"]) for f in made["forecast"]] == [type(t) for t in following]
    assert str(following[0]) in (tmp_path / "forecast.csv").read_text().splitlines()[1].split(",")


def test_months_written_as_numbers_have_their_season():
    record = c.one(_made([int(d.strftime("%Y%m")) for d in _monthly(1)]))
    assert (record["spacing"], record["season"], record["first_time"]) == ("monthly", 12, 201501)
    # Not every whole number of six figures is a month.
    assert c.one(_made(np.arange(201501, 201601)))["spacing"] == "one apart"


ZONED = [
    ("B", "America/New_York", "business days", 5), ("D", "Europe/London", "daily", 7),
    ("MS", "Europe/London", "monthly", 12), ("MS", "Asia/Kolkata", "monthly", 12),
    ("W-FRI", "America/New_York", "weekly", 1), ("h", "Europe/London", "hourly", 24),
]


@pytest.mark.parametrize("as_text", [False, True], ids=["typed", "text"])
@pytest.mark.parametrize("freq, zone, unit, season", ZONED)
def test_a_time_zone_changes_no_date(freq, zone, unit, season, as_text):
    """The rows carry the times of their own clock, and so does the forecast."""
    clock = pd.date_range("2023-06-01", periods=123, freq=freq)
    times = clock.tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
    result = _made([t.isoformat() for t in times[:120]] if as_text else times[:120])
    plain = _made(clock[:120])
    record = c.one(result)
    assert (record["spacing"], record["season"]) == (unit, season)
    assert result.forecast["time"].tolist() == [t.isoformat() for t in clock[120:]]
    assert record["last_time"] == c.one(plain)["last_time"] == clock[119].isoformat()
    np.testing.assert_array_equal(result.forecast["forecast"], plain.forecast["forecast"])
    said = result.to_dict()["input"]["time_zone"]
    assert said == zone if not as_text else said.startswith("UTC")
    assert plain.to_dict()["input"]["time_zone"] is None


def test_hours_are_counted_through_a_change_of_the_clocks():
    """Two hours before the clocks go back in London, 01:00 comes twice."""
    times = pd.date_range("2024-10-20", periods=168, freq="h", tz="Europe/London")
    assert _made(times, steps=4).forecast["time"].tolist() == [
        "2024-10-27T00:00:00", "2024-10-27T01:00:00", "2024-10-27T01:00:00", "2024-10-27T02:00:00"]


def test_python_dates_are_read():
    days = [d.date() for d in pd.bdate_range("2024-01-01", periods=100)]
    assert isinstance(days[0], datetime.date)
    assert _made(days).forecast["time"][0] == "2024-05-20T00:00:00"


def test_a_time_past_the_end_of_the_calendar_has_no_dates():
    result = _made(pd.date_range("2262-01-01", periods=100))
    assert result.forecast["time"].isna().all() and "no_dates_ahead" in c.codes(result)


def test_messages_that_say_what_to_do():
    y = np.random.default_rng(0).normal(size=100)
    table = pd.DataFrame({"y": y}, index=pd.date_range("2024-01-01", periods=100, name="at"))
    assert "reset_index()" in c.stopped("column_not_found", c.forecast, table, "at")
    local = pd.date_range("2024-10-20", periods=400, freq="30min", tz="Europe/London")
    said = c.stopped("repeated_timestamps", _made, local.tz_localize(None))
    assert "clocks go back" in said and "group_col" in said
    assert "clocks" not in c.stopped("repeated_timestamps", _made,
                                     list(pd.date_range("2024-01-01", periods=60)) * 2)
    assert "2**63" in c.stopped("time_column_invalid", _made,
                                np.arange(100, dtype=np.uint64) + np.uint64(2 ** 63 + 5))
    money = pd.DataFrame({"day": c.days(100), "y": [f"£{v:.2f}" for v in y + 100]})
    said = c.stopped("task_unsupported", c.forecast, money)
    assert "100 of 100 values" in said and money["y"][0] in said and "currency" in said
    clash = pd.DataFrame({"day": c.days(100), "y": y, "a": ["b=c"] * 50 + ["d"] * 50,
                          "a=b": ["c"] * 50 + ["e"] * 50})
    assert "a=b=c" in c.stopped("feature_name_collision", c.forecast, clash)
