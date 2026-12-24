"""One series by default, up to five when a column tells them apart (spec 13.2; D95)."""
import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def _several(count, n=120):
    parts = [c.walk(n, seed=k).assign(shop=f"s{k}") for k in range(count)]
    return pd.concat(parts, ignore_index=True)


def test_each_series_is_predicted_as_if_it_were_alone():
    table = _several(3).sample(frac=1, random_state=1).reset_index(drop=True)
    together = c.forecast(table, steps=3, group_col="shop").to_dict()["series"]
    assert [s["name"] for s in together] == list(dict.fromkeys(table["shop"]))
    for record in together:
        own = table[table["shop"] == record["name"]].drop(columns="shop")
        alone = c.one(c.forecast(own, steps=3))
        assert {**record, "name": None} == alone


def test_the_headline_is_the_mean_of_the_series():
    result = c.forecast(_several(2), steps=2, group_col="shop")
    skills = [s["headline"]["skill"] for s in result.to_dict()["series"]]
    assert result.headline["skill"] == pytest.approx(np.mean(skills), abs=1e-15)
    assert result.headline["n_series"] == 2
    assert set(result.forecast["series"]) == {"s0", "s1"} == set(result.backtest["series"])


def test_five_run_and_six_stop():
    assert c.forecast(_several(5, 60), models=["linear"], group_col="shop"
                      ).headline["n_series"] == 5
    said = c.stopped("too_many_series", c.forecast, _several(6, 60), group_col="shop")
    assert "6 series" in said and "at most 5" in said


def test_repeated_timestamps_stop_and_say_what_to_do():
    said = c.stopped("repeated_timestamps", c.forecast, _several(2))
    assert "group_col" in said and "120 row(s)" in said
    twice = pd.concat([_several(2), _several(2).head(1)])
    said = c.stopped("repeated_timestamps", c.forecast, twice, group_col="shop")
    assert "'s0'" in said


def test_a_series_too_short_or_flat_is_named():
    short = pd.concat([_several(1), c.walk(30).assign(shop="late")])
    assert "'late'" in c.stopped("too_few_rows", c.forecast, short, group_col="shop")
    flat = pd.concat([_several(1), c.walk(60).assign(shop="still", y=2.0)])
    assert "'still'" in c.stopped("target_constant", c.forecast, flat, group_col="shop")
    empty = _several(2)
    empty.loc[3, "shop"] = None
    c.stopped("group_column_invalid", c.forecast, empty, group_col="shop")


def test_whole_number_names_are_text():
    table = _several(2, 60)
    table["shop"] = table["shop"].map({"s0": 10, "s1": 7})
    result = c.forecast(table, models=["linear"], group_col="shop")
    assert [s["name"] for s in result.to_dict()["series"]] == ["10", "7"]


def test_false_says_one_series():
    a, b = c.forecast(c.walk(80)), c.forecast(c.walk(80), group_col=False)
    assert a.to_dict()["series"] == b.to_dict()["series"]
