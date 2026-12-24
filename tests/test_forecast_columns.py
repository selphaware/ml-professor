"""The table's other columns: used where they help, screened for later values (spec 13.5, 13.6)."""
import numpy as np
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast


def _roles(result):
    return result.columns.set_index("name")


@pytest.mark.parametrize("lead", [1, 2, 5])
@pytest.mark.parametrize("shape", ["copy", "scaled", "noisy"])
def test_a_column_of_later_values_is_excluded(lead, shape):
    table = c.walk(303, seed=4)
    later = table["y"].shift(-lead)
    if shape == "scaled":
        later = later * -0.4 + 9
    if shape == "noisy":
        later = later + np.random.default_rng(0).normal(scale=0.01, size=len(later))
    table = table.assign(later=later).head(300)
    result = c.forecast(table, steps=5, models=["linear"])
    assert _roles(result).loc["later", ["role", "reason", "leak_rule"]].tolist() == [
        "excluded", "suspected_leak", "predicts_target"]
    assert c.codes(result, "later") == ["suspected_leak"]
    assert c.one(result)["headline"]["skill"] < 0.1


def test_beyond_twelve_steps_every_lead_is_still_seen():
    table = c.walk(400, seed=5)
    for lead in (7, 23, 29):                    # none of them among the twelve steps read
        table[f"lead_{lead}"] = table["y"].shift(-lead).fillna(0.0)
    result = c.forecast(table.head(360), steps=30, models=["linear"])
    assert [_roles(result).loc[f"lead_{k}", "role"] for k in (7, 23, 29)] == ["excluded"] * 3


def test_honest_columns_are_kept():
    """Its own past, the month number, a driver and noise: none is a leak."""
    for seed in range(6):
        table = c.seasonal(n=200, seed=seed)
        table["before"] = table["y"].shift(1)
        table["moving"] = table["y"].rolling(6, min_periods=1).mean()
        table["number"] = table["month"].dt.month
        table["noise"] = np.random.default_rng(seed).normal(size=len(table))
        result = c.forecast(table, "month", steps=6, models=["linear"])
        kept = _roles(result).loc[["before", "moving", "number", "noise"], "role"]
        assert (kept == "feature").all(), (seed, kept.to_dict())


def test_the_caller_can_keep_or_drop_a_column():
    table = c.walk(303, seed=4)
    table = table.assign(later=table["y"].shift(-1), side=1.0 * np.arange(303) ** 0.5).head(300)
    kept = c.forecast(table, steps=2, models=["linear"], roles={"later": "feature"})
    assert _roles(kept).loc["later", ["role", "leak_rule"]].tolist() == ["feature",
                                                                         "predicts_target"]
    assert c.codes(kept, "later") == ["leak_screen_overridden"]
    assert c.one(kept)["steps"][0]["skill"] > 0.9
    dropped = c.forecast(table, steps=2, models=["linear"],
                         roles={"side": "excluded", "later": "excluded"})
    assert _roles(dropped).loc["side", "reason"] == "excluded_by_caller"
    assert {m["inputs"] for m in c.one(dropped)["models"]} == {"past values"}
    assert dropped.to_dict()["input"]["roles"] == {"later": "excluded", "side": "excluded"}


def test_each_family_runs_without_and_with_the_columns():
    record = c.one(c.forecast(c.driven(), steps=2, models=["linear", "tree", "sarima"]))
    names = [m["config"] for m in record["models"] if m["family"] != "simple"]
    assert names == ["linear-0", "linear-1", "linear-2", "linear-0-columns", "linear-1-columns",
                     "linear-2-columns", "tree-0", "tree-0-columns", *(f"sarima-{i}"
                                                                        for i in range(8))]
    assert record["headline"]["model"].endswith("-columns")
    alone = c.one(c.forecast(c.walk(), steps=2, models=["linear"]))
    assert {m["inputs"] for m in alone["models"]} == {"past values"}


def test_missing_cells_and_levels_never_seen_are_read():
    table = c.driven(n=200)
    table.loc[::7, "orders"] = np.nan
    table.loc[190:, "kind"] = "new"
    result = c.forecast(table, steps=2, models=["linear"])
    assert np.isfinite(result.forecast["forecast"].astype(float)).all()
