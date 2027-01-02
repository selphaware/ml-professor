"""Helpers of the fourteenth pass: the `predalpha` family of `forecast()` and how far the
next row moves (spec 13.10; D103 to D107)."""
import numpy as np
import pandas as pd

import cp14_helpers as c
import predictable_professor

needs_forecast = c.needs_forecast
_made = {}


def stormy_changes(n, seed=0, calm=0.004, storm=0.02, turn=0.03):
    """Changes whose size comes in spells; which way each goes is a coin's toss."""
    rng = np.random.default_rng(seed)
    turns = np.cumsum(rng.random(n) < turn) % 2
    return rng.normal(size=n) * np.where(turns == 1, storm, calm)


def prices(n=420, seed=0):
    """A price with calm spells and storms, above zero throughout."""
    return pd.DataFrame({"day": c.days(n), "y": 100 * np.cumprod(1 + stormy_changes(n, seed))})


def gaps(n=420, seed=0):
    """The gap between two prices: it starts near zero and crosses it."""
    return pd.DataFrame({"day": c.days(n), "y": np.cumsum(50 * stormy_changes(n, seed))})


def forecast(table, **options):
    options.setdefault("models", ["predalpha"])
    options.setdefault("n_jobs", 1)
    return predictable_professor.forecast(table, "y", "day", **options)


def made(kind="prices", n=420, seed=0, steps=1):
    """One run of each made table, kept: PredAlpha walks the whole series in each."""
    key = (kind, n, seed, steps)
    if key not in _made:
        table = {"prices": prices, "gaps": gaps}[kind](n, seed)
        _made[key] = (table, forecast(table, steps=steps))
    return _made[key]


def far(result):
    record = c.one(result)["how_far"]
    assert record is not None
    return record


def said_by_predalpha(values, percent):
    """What PredAlpha says from every origin, by a loop of its own here:
    `(expected change, size, low, high)` for each."""
    from predalpha import PredAlpha

    values = np.asarray(values, dtype=float)
    changes = values[1:] / values[:-1] - 1 if percent else np.diff(values)
    model, said = PredAlpha(["market"], questions=()), []
    for origin in range(len(values)):
        if origin:
            model.update(changes[origin - 1:origin])
        one = model.forecast()
        said.append((one.change[0], one.scenarios.average(np.abs)[0], one.low[0], one.high[0]))
    return changes, np.array(said, dtype=float)


def simple_sizes_by_pandas(sizes):
    """The five simple guesses of each row's size from the rows before it, with pandas."""
    size = pd.Series(np.asarray(sizes, dtype=float))
    before = size.shift(1)
    spread = np.sqrt((size ** 2).ewm(alpha=0.06, adjust=False).mean().shift(1))
    ratio = (size / spread).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({
        "last_change": before, "last_20": before.rolling(20).mean(),
        "last_250": before.rolling(250, min_periods=60).mean(),
        "all_before": before.expanding(60).mean(),
        "fading_average": spread * ratio.expanding(60).mean().shift(1)})
