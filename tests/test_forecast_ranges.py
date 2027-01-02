"""The low and the high, and the interval of the skill, where the steps are many (D102)."""
import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


@pytest.mark.parametrize("n, low, high", [
    (10, 1, 10), (18, 1, 18), (19, 2, 18), (29, 3, 27), (30, 3, 28), (99, 10, 90), (100, 10, 91)])
def test_the_ranks_of_the_range(n, low, high):
    """`floor(0.1 (n + 1))` and `ceil(0.9 (n + 1))`, counted from one, in whole numbers."""
    from predictable_professor.series import error_range

    centred = np.arange(1.0, n + 1) - (n + 1) / 2
    found = error_range(centred[:, None], [1])
    assert found[0][0] + (n + 1) / 2 == low and found[1][0] + (n + 1) / 2 == high


def test_with_few_stretches_the_range_is_wide():
    """Eleven origins, thirty steps ahead, all of them 5 too low: one stretch, not eleven."""
    from predictable_professor.series import error_range

    errors = np.full((11, 1), 5.0)
    low, high = error_range(errors, [30])
    assert high[0] == pytest.approx(3.078 * 5, rel=1e-3) and low[0] == -high[0]
    low, high = error_range(errors, [1])            # ten stretches or more: the errors themselves
    assert (low[0], high[0]) == (0.0, 5.0)          # and the forecast is inside its range


def test_the_interval_of_a_few_blocks_is_stretched(monkeypatch):
    """As Student's t is wider than the normal curve: 3.182 against 1.960 at four blocks."""
    from predictable_professor import series

    rng = np.random.default_rng(0)
    guess = np.ones((400, 1))
    model = 0.7 + 0.2 * np.repeat(rng.normal(size=40), 10)[:, None]
    middle = 1 - model.mean()
    (low, high), _ = series.skill_interval(model, guess, 100, 0)
    (_, many), _ = series.skill_interval(model, guess, 10, 0)
    monkeypatch.setattr(series, "_students_t", lambda level, freedom: 1.0)
    (flat_low, flat_high), _ = series.skill_interval(model, guess, 100, 0)
    (_, flat_many), _ = series.skill_interval(model, guess, 10, 0)
    assert (high - middle) / (flat_high - middle) == pytest.approx(3.1824 / 1.95996, rel=1e-3)
    assert (middle - low) / (middle - flat_low) == pytest.approx(3.1824 / 1.95996, rel=1e-3)
    assert (many - middle) / (flat_many - middle) == pytest.approx(2.0227 / 1.95996, rel=1e-3)
    (_, high), _ = series.skill_interval(model * 0.1, guess, 100, 0)
    assert high <= 1.0


@pytest.mark.parametrize("n, steps", [(160, 30), (160, 12), (400, 60)])
def test_values_that_came_lie_in_the_range(n, steps):
    """Random walks, the values after the table's end kept back: about four in five at least.
    With the ranks alone 40%, 69% and 49% did."""
    inside = []
    for seed in range(25):
        y = np.random.default_rng([seed, n]).normal(size=n + steps).cumsum()
        made = c.forecast(pd.DataFrame({"day": np.arange(n), "y": y[:n]}), steps=steps,
                          models=["linear"]).forecast
        assert (made["low"] <= made["forecast"]).all() and (made["forecast"] <= made["high"]).all()
        inside.append(((made["low"] <= y[n:]) & (y[n:] <= made["high"])).mean())
    assert np.mean(inside) > 0.66


def test_a_long_forecast_of_a_short_series_is_never_called_better():
    """Fewer than four blocks: no interval, so the verdict is `unclear` at best."""
    for seed in range(12):
        y = np.random.default_rng([seed, 3]).normal(size=300).cumsum()
        head = c.one(c.forecast(pd.DataFrame({"day": np.arange(300), "y": y}), steps=25))["headline"]
        assert head["skill_low"] is None and "needs at least 100" in head["interval_reason"]
        assert head["beats_simple_guess"] in ("no", "unclear")


def test_the_simple_guess_stands_beside_the_forecast():
    table = c.seasonal(n=160)
    result = c.forecast(table, "month", steps=14)
    y, steps = table["y"].to_numpy(), result.steps
    slope = (y[-1] - y[0]) / 159
    by_hand = {"last_value": lambda h: y[-1], "drift": lambda h: y[-1] + slope * h,
               "training_mean": lambda h: y.mean(),
               "last_season": lambda h: y[159 + h - 12 * -(-h // 12)],
               "last_season_and_trend": lambda h: (y[159 + h - 12 * -(-h // 12)]
                                                   + slope * 12 * -(-h // 12))}
    want = [by_hand[g](h) for g, h in zip(steps["simple_guess"], steps["step"])]
    np.testing.assert_allclose(result.forecast["simple"].astype(float), want, rtol=1e-12)
    assert set(steps["simple_guess"]) != {"last_value"}
