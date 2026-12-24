"""Columns that hold what comes later in another form than the later value itself (D100)."""
import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def _later(y, k):
    return pd.Series(y).shift(-k)


def _table(make, column, n=240, seed=0):
    rng = np.random.default_rng(seed)
    y = make(rng, n + 40)
    table = pd.DataFrame({"day": c.days(n + 40), "y": y, "x": np.asarray(column(y, rng))})
    return table.iloc[20:20 + n].reset_index(drop=True)


def _walk(rng, n):
    return 100 + np.cumsum(rng.normal(size=n))


def _price(rng, n):
    return 20 * np.exp(np.cumsum(rng.normal(0.01, 0.02, size=n)))


def _total(rng, n):
    """A running total of amounts that change slowly."""
    level = np.zeros(n)
    for i in range(1, n):
        level[i] = 0.95 * level[i - 1] + rng.normal(scale=20)
    return np.cumsum(np.abs(300 + level))


def _role(result, name="x"):
    record = result.columns.set_index("name").loc[name]
    return record["role"], record["reason"]


@pytest.mark.parametrize("make, column, steps", [
    (_walk, lambda y, r: _later(y, 1) - y, 3),
    (_walk, lambda y, r: _later(y, 1) - y, 1),
    (_walk, lambda y, r: _later(y, 3) - y, 3),
    (_walk, lambda y, r: _later(y, 3) - _later(y, 2), 3),
    (_walk, lambda y, r: _later(y, 3) - y, 1),            # further on than the forecast goes
    (_price, lambda y, r: _later(y, 1) / y - 1, 3),
    (_price, lambda y, r: np.log(_later(y, 1) / y), 1),
    (_walk, lambda y, r: _later(y, 23) - _later(y, 22), 30),
])
def test_a_later_change_of_the_target_is_excluded(make, column, steps):
    for seed in range(3):
        result = c.forecast(_table(make, column, seed=seed), steps=steps, models=["linear"])
        assert _role(result) == ("excluded", "suspected_leak"), seed
        said = result.warnings.set_index("code").loc["suspected_leak", "message"]
        assert "later changes" in said or "later values" in said


@pytest.mark.parametrize("make", [_walk, _price, _total])
@pytest.mark.parametrize("column", [
    lambda y, r: pd.Series(y).diff(), lambda y, r: pd.Series(y).pct_change(),
    lambda y, r: pd.Series(y).diff().rolling(5).mean(), lambda y, r: pd.Series(y).shift(1),
    lambda y, r: 2 * y + 1, lambda y, r: pd.Series(y).rolling(7).mean(),
    lambda y, r: np.arange(len(y)) % 7, lambda y, r: r.normal(size=len(y)),
])
def test_what_is_known_on_its_day_is_left_alone(make, column):
    """Today's change of a running total tells the next one well: so does the total's own past."""
    for seed in range(3):
        result = c.forecast(_table(make, column, seed=seed), steps=3, models=["linear"])
        assert _role(result)[0] == "feature", seed


@pytest.mark.parametrize("n", [60, 120])
@pytest.mark.parametrize("column", [lambda y, r: pd.Series(y).shift(11),
                                    lambda y, r: [f"m{i % 12:02d}" for i in range(len(y))]])
def test_the_calendar_is_no_leak_in_a_short_series_with_almost_no_noise(column, n):
    """What the past says is fitted on the rows that have all of it: a first year with no year
    before it would spoil the line, and the month's name would look like news."""
    def months(rng, size):
        t = np.arange(size)
        return 100 + 0.05 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(scale=0.02, size=size)
    for seed in range(4):
        table = _table(months, column, n=n, seed=seed)
        table["day"] = pd.date_range("2001-01-01", periods=n, freq="MS")
        result = c.forecast(table, steps=1, models=["linear"])
        assert _role(result)[0] == "feature", seed


@pytest.mark.parametrize("column", [
    lambda y, r: (_later(y, 1) > y).astype(int),            # up tomorrow
    lambda y, r: pd.Series(y).rolling(5, center=True).mean(),
    lambda y, r: _later(y, 1) - y + 0.3 * r.normal(size=len(y)),
])
def test_a_forecast_that_rests_on_a_column_asks_about_it(column):
    result = c.forecast(_table(_walk, column), steps=1, models=["linear"])
    assert _role(result)[0] == "feature"
    said = result.warnings.set_index("code").loc["columns_decide", "message"]
    assert "'x'" in said and "known on the date of its row" in said
    alone = c.forecast(_table(_walk, column), steps=1, models=["linear"], roles={"x": "excluded"})
    assert "columns_decide" not in c.codes(alone)


def test_the_question_is_not_asked_where_the_columns_add_little():
    result = c.forecast(_table(_walk, lambda y, r: r.normal(size=len(y))), models=["linear"])
    assert "columns_decide" not in c.codes(result)


def test_one_step_that_is_near_perfect_is_named():
    """Kept by the caller, the next change makes step 1 perfect and the mean of three not."""
    table = _table(_walk, lambda y, r: _later(y, 1) - y)
    result = c.forecast(table, steps=3, models=["linear"], roles={"x": "feature"})
    assert result.steps["skill"][0] > 0.98 > result.headline["skill"]
    said = result.warnings.set_index("code").loc["near_perfect_headline", "message"]
    assert "1 step(s) ahead" in said
