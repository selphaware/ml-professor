"""The split of a series, for every length and every number of steps it allows (spec 13.3)."""
import math

import numpy as np
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def test_every_plan_a_series_allows_holds_together():
    from predictable_professor import series

    for n in [*range(40, 140), 200, 333, 1000, 3000]:
        most = series.most_steps(n)
        assert most >= 1, n
        for steps in range(1, min(most, 60) + 1):
            for season in (1, 4, 12, 52):
                if season > 1 and not series.season_fits(n, steps, season):
                    continue
                plan = series.make_plan(n, steps, season)
                assert plan.cut == n - math.ceil(n / 4)
                origins = plan.holdout_origins
                assert len(origins) >= 10 and origins[0] == plan.cut - 1
                assert origins[-1] + steps == n - 1
                assert 1 <= len(plan.fold_ends) <= 3
                assert plan.fold_steps[0] == 1 and plan.fold_steps[-1] == steps
                for end in plan.fold_ends:
                    fold = plan.fold_origins(end)
                    assert end >= 20 and len(fold) >= 5
                    assert fold[0] == end - 1 and fold[-1] + steps == plan.cut - 1
                    assert end - steps - plan.n_lags + 1 >= 10     # rows of the thinnest fit
                    if season > 1:
                        assert end >= 2 * season + 2
                assert plan.n_lags >= 1


@pytest.mark.parametrize("n, most", [(40, 1), (60, 6), (100, 16), (144, 27)])
def test_the_most_steps(n, most):
    from predictable_professor import series

    assert series.most_steps(n) == most
    table = c.walk(n)
    assert len(c.forecast(table, steps=most, models=["linear"]).forecast) == most
    said = c.stopped("steps_too_large", c.forecast, table, steps=most + 1, models=["linear"])
    assert str(most) in said


def test_the_backtest_is_every_origin_of_the_latest_quarter():
    result = c.forecast(c.walk(100), steps=4)
    found = result.backtest[["origin_row", "step", "row"]].to_numpy().tolist()
    assert found == [[o, h, o + h] for o in range(74, 96) for h in range(1, 5)]
    record = c.one(result)
    assert (record["training_rows"], record["holdout_rows"], record["n_origins"]) == (75, 25, 22)


def test_the_simple_guesses_by_hand():
    from predictable_professor import series

    y = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 9.0, 7.0, 8.0, 6.0, 10.0])
    got = series.simple_guesses(y, [6, 7], [1, 2, 4], 7, 3)
    whole = series.simple_guesses(y, [6, 7], [3, 6], 7, 3)["last_season"]
    np.testing.assert_allclose(whole, [[7, 7], [8, 8]])     # whole seasons on: the origin itself
    slope = (7.0 - 1.0) / 6
    np.testing.assert_allclose(got["last_value"], [[7, 7, 7], [8, 8, 8]])
    np.testing.assert_allclose(got["drift"], [[7 + slope * h for h in (1, 2, 4)],
                                              [8 + slope * h for h in (1, 2, 4)]])
    np.testing.assert_allclose(got["training_mean"], np.full((2, 3), y[:7].mean()))
    # Row 7 is one season (3) after row 4, row 8 after row 5, row 10 two seasons after row 4.
    np.testing.assert_allclose(got["last_season"], [[5, 9, 5], [9, 7, 9]])
    np.testing.assert_allclose(got["last_season_and_trend"],
                               [[5 + 3 * slope, 9 + 3 * slope, 5 + 6 * slope],
                                [9 + 3 * slope, 7 + 3 * slope, 9 + 6 * slope]])
    assert "last_season" not in series.simple_guesses(y, [6], [1], 7, 1)


def test_a_tie_goes_to_the_earlier_configuration():
    from predictable_professor import series

    records = [{"status": "fitted", "cv_skill": s} for s in (None, 0.1, 0.4, 0.4, -1.0)]
    records.append({"status": "failed", "cv_skill": None})
    assert series.ranking(records) == [2, 3, 1, 4, 0]
    unscored = [{"status": "fitted", "cv_skill": None, "cv_rmse": e} for e in (2.0, 0.0, 0.0)]
    assert series.ranking(unscored) == [1, 2, 0]
