"""Nothing after an origin reaches a forecast from it, and the holdout decides nothing
(spec 13.3, 13.4). Each test changes what comes later and asks that nothing before moves."""
import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast

FAMILIES = ["linear", "tree", "forest", "boosting", "network", "sarima"]


def _shaken(table, start, seed=9):
    """The table with every value of the rows from `start` on drawn again."""
    rng = np.random.default_rng(seed)
    out = table.copy()
    later = out.index[start:]
    for name in out.columns:
        if name in ("day", "month"):
            continue
        if pd.api.types.is_numeric_dtype(out[name]):
            out.loc[later, name] = rng.normal(loc=500, scale=50, size=len(later))
        else:
            out.loc[later, name] = rng.choice(["a", "b"], size=len(later))
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_a_changed_holdout_moves_no_choice_and_no_earlier_prediction(family):
    table = c.driven(n=200, seed=3)
    cut, at = 150, 170                          # rows from 170 on are changed
    before = c.forecast(table, steps=3, models=[family], max_iter=50)
    after = c.forecast(_shaken(table, at), steps=3, models=[family], max_iter=50)
    first, second = c.one(before), c.one(after)
    assert first["training_rows"] == cut
    assert first["models"] == second["models"]
    assert first["headline"]["model"] == second["headline"]["model"]
    early = before.backtest["origin_row"] < at
    assert early.sum() > 0 and (~early).sum() > 0
    columns = ["origin_row", "step", "row", "y_pred"]
    pd.testing.assert_frame_equal(before.backtest.loc[early, columns],
                                  after.backtest.loc[early, columns], check_exact=True)


@pytest.mark.parametrize("family", ["linear", "sarima"])
def test_a_changed_holdout_leaves_the_folds_alone_with_a_season(family):
    table = c.seasonal(n=160)
    before = c.forecast(table, "month", steps=4, models=[family])
    after = c.forecast(_shaken(table, 120), "month", steps=4, models=[family])
    assert c.one(before)["models"] == c.one(after)["models"]


def test_a_column_is_read_on_the_origins_row():
    """Only `orders` of the origin's own row moves a prediction made from it."""
    table = c.driven(n=200, seed=3)
    before = c.forecast(table, steps=2, models=["linear"])
    assert c.one(before)["headline"]["inputs"] == "past values and columns"
    changed = table.copy()
    changed.loc[160, "orders"] += 5.0
    moved = before.backtest["y_pred"] != c.forecast(
        changed, steps=2, models=["linear"]).backtest["y_pred"]
    assert set(before.backtest.loc[moved, "origin_row"]) == {160}


def test_the_forecast_itself_is_fitted_on_every_row():
    """The last rows teach the final fit: a change there moves it, and no backtest fit."""
    table = c.driven(n=200, seed=3)
    changed = table.copy()
    changed.loc[180, ["y", "orders"]] = [40.0, 3.0]
    before = c.forecast(table, steps=1, models=["linear"])
    after = c.forecast(changed, steps=1, models=["linear"])
    assert before.forecast["forecast"][0] != after.forecast["forecast"][0]


def test_each_step_is_fitted_on_targets_before_the_cut(monkeypatch):
    """What the models are handed, watched: a fit of step h ends at the target cut - 1."""
    from predictable_professor import series

    seen = []
    real = series.Past.fit_rows

    def watched(self, end, step):
        rows = real(self, end, step)
        seen.append((end, step, int(rows[-1]) + step))
        return rows

    monkeypatch.setattr(series.Past, "fit_rows", watched)
    record = c.one(c.forecast(c.driven(n=200), steps=4, models=["linear"]))
    assert all(last == end - 1 for end, _, last in seen)
    ends = {end for end, _, _ in seen}
    assert ends == {*record["cv"]["fold_training_rows"], 150, 200}
