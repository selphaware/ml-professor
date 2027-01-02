"""The `predalpha` family of `forecast()`, and how far the next row moves (spec 13.10)."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import cp14_helpers as c
import cp16_helpers as m
import mlp_helpers as h

pytestmark = m.needs_forecast


# ------------------------------------------------------------ the family and its name

def test_predalpha_is_a_family_to_name_and_never_a_default():
    table = c.walk(120)
    usual = c.forecast(table, models=None)
    assert "predalpha" not in usual.to_dict()["input"]["models"]
    assert c.one(usual)["how_far"] is None and len(usual.how_far) == 0
    assert list(usual.how_far.columns) == ["series", "origin_row", "row", "time", "y_true",
                                           "change", "expected_change", "size", "simple_size",
                                           "low", "high"]
    assert "predalpha" not in usual.to_dict()["meta"]["versions"]
    named = c.forecast(table, models=["predalpha", "linear"])
    assert named.to_dict()["input"]["models"] == ["linear", "predalpha"]
    assert named.to_dict()["meta"]["versions"]["predalpha"]
    said = c.stopped("input_error", c.forecast, table, models=["PredAlpha"])
    assert "predalpha" in said


def test_profile_has_no_predalpha():
    """It predicts the next row of a series: `profile()` measures rows against columns."""
    import predictable_professor

    c.stopped("input_error", predictable_professor.profile, c.walk(60), "y", time_col="day",
              group_col=False, models=["predalpha"])


def test_it_has_one_configuration_after_every_other_family():
    table, _ = m.made()
    result = m.forecast(table, models=["predalpha", "linear"])
    configs = list(result.models["config"])
    assert configs[-1] == "predalpha-0" and configs.count("predalpha-0") == 1
    record = result.models.iloc[-1]
    assert (record["family"], record["inputs"], record["status"]) == (
        "predalpha", "past values", "fitted")


# ------------------------------------------------------------ what it says is PredAlpha's

@pytest.mark.parametrize("kind, percent", [("prices", True), ("gaps", False)])
def test_every_row_is_predalphas_own_forecast_made_before_it(kind, percent):
    table, result = m.made(kind)
    changes, said = m.said_by_predalpha(table["y"], percent)
    record, lines = m.far(result), result.how_far
    assert record["change"] == ("percent" if percent else "difference")
    n = len(table)
    cut = n - -(-n // 4)
    assert list(lines["row"]) == list(range(cut, n))
    assert list(lines["origin_row"]) == list(range(cut - 1, n - 1))
    np.testing.assert_allclose(lines["y_true"], table["y"].to_numpy()[cut:], rtol=0, atol=0)
    np.testing.assert_allclose(lines["change"], changes[cut - 1:], rtol=1e-12)
    for k, key in enumerate(["expected_change", "size", "low", "high"]):
        np.testing.assert_allclose(lines[key], said[cut - 1:n - 1, k], rtol=1e-9, err_msg=key)
    assert (lines["size"] > 0).all() and (lines["low"] < lines["high"]).all()


def test_the_next_row_is_said_after_the_last_one():
    table, result = m.made()
    _, said = m.said_by_predalpha(table["y"], True)
    ahead, last = m.far(result)["next"], float(table["y"].iloc[-1])
    expected, size, low, high = said[-1]
    np.testing.assert_allclose(
        [ahead["expected_change"], ahead["size"], ahead["low_change"], ahead["high_change"]],
        [expected, size, low, high], rtol=1e-9)
    np.testing.assert_allclose([ahead["forecast"], ahead["low"], ahead["high"]],
                               [last * (1 + expected), last * (1 + low), last * (1 + high)],
                               rtol=1e-12)
    assert ahead["time"] == c.one(result)["forecast"][0]["time"]


def test_the_evidence_is_the_highest_each_pot_has_stood_at():
    from predalpha import PredAlpha

    table, result = m.made()
    whole = PredAlpha(["market"], questions=()).run(
        table["y"].pct_change().to_numpy()[1:, None])
    evidence = m.far(result)["evidence"]
    assert evidence["direction_pot"] == pytest.approx(whole.best_pot, rel=1e-9)
    assert evidence["size_pot"] == pytest.approx(whole.best_size_pot, rel=1e-9)
    # The pots have fallen back from their best: the last value is another number.
    assert whole.best_pot > np.exp(whole.log_pot[-1]) * (1 + 1e-6)
    assert whole.best_size_pot > np.exp(whole.log_size_pot[-1]) * (1 + 1e-6)


def test_a_gap_moves_by_its_change_not_by_a_share_of_itself():
    table, result = m.made("gaps")
    ahead, last = m.far(result)["next"], float(table["y"].iloc[-1])
    np.testing.assert_allclose(
        [ahead["forecast"], ahead["low"], ahead["high"]],
        [last + ahead["expected_change"], last + ahead["low_change"], last + ahead["high_change"]],
        rtol=1e-12)


def test_nothing_later_reaches_an_earlier_forecast():
    table, result = m.made()
    changed = table.copy()
    changed.loc[len(table) - 40:, "y"] = changed["y"].iloc[len(table) - 40:] * 1.5 + 3
    again = m.forecast(changed)
    keep = result.how_far["row"] < len(table) - 40
    assert keep.sum() > 50
    # Which simple guess stands beside it is chosen on the whole holdout, by design.
    said = [key for key in result.how_far.columns if key != "simple_size"]
    pd.testing.assert_frame_equal(result.how_far.loc[keep, said], again.how_far.loc[keep, said])
    assert not result.how_far.loc[~keep, said].equals(again.how_far.loc[~keep, said])


def test_values_further_ahead_carry_the_expected_change_on():
    from predictable_professor import series as engine

    for kind, percent in (("prices", True), ("gaps", False)):
        table, _ = m.made(kind)
        y = table["y"].to_numpy()
        _, said = m.said_by_predalpha(y, percent)
        runner = engine.Forecaster(y, engine.make_plan(len(y), 3, 1), None, {}, 0, 1, 1000)
        origins = np.array([200, 250, 419])
        config = {"config": "predalpha-0", "family": "predalpha", "params": {},
                  "inputs": engine.PAST}
        made = runner.predict(config, 150, origins, [1, 2, 3])
        expected = said[origins, 0]
        for k, step in enumerate([1, 2, 3]):
            want = y[origins] * (1 + expected) ** step if percent else y[origins] + step * expected
            np.testing.assert_allclose(made[:, k], want, rtol=1e-12)
        # The rows a fit ends at play no part: it learns row by row.
        np.testing.assert_array_equal(made, runner.predict(config, 400, origins, [1, 2, 3]))


def test_the_backtest_of_a_chosen_predalpha_is_its_own(monkeypatch):
    """Where the folds choose it, the values written are the walk's, from the last row too."""
    from predictable_professor import series as engine

    table = m.prices(420, seed=3)
    monkeypatch.setattr(engine, "ranking", lambda records: [
        i for i, r in enumerate(records) if r["config"] == "predalpha-0"])
    result = m.forecast(table, steps=2)
    assert c.one(result)["headline"]["model"] == "predalpha-0"
    y = table["y"].to_numpy()
    _, said = m.said_by_predalpha(y, True)
    back = result.backtest
    want = y[back["origin_row"]] * (1 + said[back["origin_row"], 0]) ** back["step"]
    np.testing.assert_allclose(back["y_pred"], want, rtol=1e-12)
    ahead = result.forecast["forecast"].to_numpy()
    np.testing.assert_allclose(ahead, y[-1] * (1 + said[-1, 0]) ** np.array([1, 2]), rtol=1e-12)


# ------------------------------------------------------------ where it cannot speak

def test_a_series_too_short_for_it_leaves_predalpha_out_and_says_so(tmp_path):
    result = m.forecast(m.prices(200), models=["linear", "predalpha"], out_dir=tmp_path)
    record = result.models.set_index("config").loc["predalpha-0"]
    assert record["status"] == "failed" and "120" in record["error"]
    message = result.warnings.loc[result.warnings["code"] == "model_failed", "message"]
    assert any("predalpha-0" in text for text in message)
    assert c.one(result)["how_far"] is None and len(result.how_far) == 0
    assert not (tmp_path / "how_far.csv").exists()
    assert c.one(result)["headline"]["model"] != "predalpha-0"


def test_the_shortest_series_it_speaks_of():
    """PredAlpha speaks from row 121 on, when it has seen more than 120 changes, and the
    first fold starts from half the training rows: 326 rows are the fewest."""
    assert c.one(m.forecast(m.prices(326)))["how_far"] is not None
    assert c.one(m.forecast(m.prices(325)))["how_far"] is None


def test_percentages_are_decided_on_the_training_rows_and_a_later_zero_is_named():
    table = m.prices(420)
    table.loc[415, "y"] = 0.0
    result = m.forecast(table, models=["linear", "predalpha"])
    record = result.models.set_index("config").loc["predalpha-0"]
    assert record["status"] == "failed" and "zero" in record["error"]
    assert c.one(result)["how_far"] is None
    low = m.prices(420)
    low.loc[10, "y"] = -1.0          # among the training rows: changes are differences
    assert m.far(m.forecast(low))["change"] == "difference"


def test_a_series_that_stands_still_is_left_out():
    table = m.prices(420)
    table.loc[100:, "y"] = np.where(np.arange(100, 420) % 2, 50.0, 60.0)
    table.loc[150:300, "y"] = 55.0
    result = m.forecast(table, models=["linear", "predalpha"])
    assert json.dumps(result.to_dict(), allow_nan=False)
    record = result.models.set_index("config").loc["predalpha-0"]
    assert record["status"] in ("fitted", "failed")
    if record["status"] == "failed":
        assert c.one(result)["how_far"] is None


# ------------------------------------------------------------ how far, from its own file

def test_the_simple_guesses_of_size_are_those_of_pandas():
    from predictable_professor import moves

    rng = np.random.default_rng(5)
    sizes = np.abs(rng.normal(size=400)) * np.where(np.arange(400) % 90 < 30, 3.0, 1.0)
    sizes[[0, 7, 200]] = 0.0
    ours, theirs = moves.simple_sizes(sizes), m.simple_sizes_by_pandas(sizes)
    assert list(ours) == list(theirs.columns) == list(moves.SIZE_GUESSES)
    for key in ours:
        np.testing.assert_allclose(ours[key], theirs[key].to_numpy(), rtol=1e-10, err_msg=key)


def test_how_far_follows_from_its_file():
    table, result = m.made("prices", n=700, seed=2)
    record, lines = m.far(result), result.how_far.reset_index(drop=True)
    sizes = np.abs(table["y"].pct_change().to_numpy()[1:])
    guesses = m.simple_sizes_by_pandas(sizes).iloc[lines["row"].to_numpy() - 1]
    actual = np.abs(lines["change"].to_numpy())
    np.testing.assert_allclose(actual, sizes[lines["row"].to_numpy() - 1], rtol=1e-12)
    errors = {key: float(np.mean((guesses[key].to_numpy() - actual) ** 2)) for key in guesses}
    best = min(errors, key=errors.get)
    model = float(np.mean((lines["size"].to_numpy() - actual) ** 2))
    assert record["simple_guess"] == best and set(record["simple_rmses"]) == set(errors)
    for key, error in errors.items():
        assert record["simple_rmses"][key] == pytest.approx(np.sqrt(error), rel=1e-9)
    assert record["skill"] == pytest.approx(1 - model / errors[best], rel=1e-9)
    assert record["rmse"] == pytest.approx(np.sqrt(model), rel=1e-12)
    assert record["simple_rmse"] == pytest.approx(np.sqrt(errors[best]), rel=1e-9)
    np.testing.assert_allclose(lines["simple_size"], guesses[best].to_numpy(), rtol=1e-9)
    inside = (lines["change"] >= lines["low"]) & (lines["change"] <= lines["high"])
    assert record["inside"] == pytest.approx(inside.mean(), rel=1e-12)
    assert 0 < record["inside"] < 1 and (lines["change"] > lines["high"]).any()
    assert record["n_rows"] == len(lines) == 175 and record["range_level"] == 0.9
    order = np.argsort(np.argsort(lines["size"].to_numpy(), kind="stable"), kind="stable")
    for group in record["groups"]:
        members = order * 5 // len(lines) == group["group"] - 1
        assert group["n_rows"] == members.sum() == 35
        assert group["predicted"] == pytest.approx(lines["size"][members].mean(), rel=1e-12)
        assert group["actual"] == pytest.approx(actual[members].mean(), rel=1e-12)
    assert [g["predicted"] for g in record["groups"]] == sorted(
        g["predicted"] for g in record["groups"])


def _walk_like(sizes, said, low=None, high=None):
    """A stand-in for PredAlpha's walk: the changes are `sizes` up and down in turn, and it
    is taken to have said `said` of each."""
    n = len(sizes) + 1
    changes = np.asarray(sizes, dtype=float) * np.where(np.arange(n - 1) % 2, -1.0, 1.0)
    full = lambda values, fill: np.r_[np.asarray(values, dtype=float), fill]
    return SimpleNamespace(
        kind="difference", changes=changes, y=np.r_[0.0, np.cumsum(changes)],
        size=full(said, 1.0), expected=np.zeros(n),
        low=full(-np.asarray(sizes) * 2 if low is None else low, -1.0),
        high=full(np.asarray(sizes) * 2 if high is None else high, 1.0),
        direction_pot=1.0, size_pot=1.0, ready=lambda origins: True,
        level=lambda origin, change: float(np.r_[0.0, np.cumsum(changes)][origin] + change))


def _how_far(walk):
    from predictable_professor import ahead, moves
    from predictable_professor import series as engine

    n = len(walk.y)
    plan = engine.make_plan(n, 1, 1)
    return moves.how_far(walk, plan, np.arange(n), lambda row: None, None, None, 0,
                         engine.skill_interval, ahead._verdict)[0]


def test_the_verdict_on_size_needs_the_whole_interval_above_zero():
    rng = np.random.default_rng(11)
    sizes = np.abs(rng.normal(size=600)) * np.where(np.arange(600) % 100 < 50, 4.0, 1.0) + 0.1
    # Said exactly: perfect, and "yes".
    perfect = _how_far(_walk_like(sizes, sizes))
    assert perfect["skill"] == pytest.approx(1.0) and perfect["beats_simple_guess"] == "yes"
    assert perfect["skill_low"] > 0 and perfect["rmse"] == 0.0
    # Said as the best simple guess says: no skill, and "no".
    from predictable_professor import moves

    guesses = moves.simple_sizes(sizes)
    for key in moves.SIZE_GUESSES:
        same = _how_far(_walk_like(sizes, np.nan_to_num(guesses[key], nan=1.0)))
        assert same["simple_rmses"][key] == pytest.approx(same["rmse"], rel=1e-9)
    best = perfect["simple_guess"]
    level = _how_far(_walk_like(sizes, np.nan_to_num(guesses[best], nan=1.0)))
    assert level["skill"] == pytest.approx(0.0, abs=1e-9) and level["beats_simple_guess"] == "no"
    # A little better on a short holdout: above zero, and not clearly so.
    noisy = 0.7 * np.nan_to_num(guesses[best], nan=1.0) + 0.3 * sizes
    short = _how_far(_walk_like(sizes[:100], noisy[:100]))
    assert short["skill"] > 0 and short["skill_low"] is None
    assert short["beats_simple_guess"] == "unclear" and short["interval_reason"]
    # A size that is known exactly beforehand: no skill to speak of.
    flat = _how_far(_walk_like(np.full(600, 2.0), np.full(600, 2.0)))
    assert flat["skill"] is None and flat["beats_simple_guess"] == "no"
    assert flat["skill_low"] is None and "no value" in flat["interval_reason"]


def test_where_it_said_nothing_of_a_held_out_row_how_far_is_not_measured(monkeypatch):
    from predictable_professor import ahead, moves
    from predictable_professor import series as engine

    sizes = np.full(400, 1.0)
    silent = _walk_like(sizes, sizes)
    silent.ready = lambda origins: bool(np.max(origins) < 350)      # nothing from row 350 on
    plan = engine.make_plan(401, 1, 1)
    assert moves.how_far(silent, plan, np.arange(401), lambda row: None, None, None, 0,
                         engine.skill_interval, ahead._verdict) == (None, None)
    # The run goes on, and says so.
    monkeypatch.setattr(moves.Moves, "ready", lambda self, origins: bool(np.max(origins) < 400))
    result = m.forecast(m.prices(420), models=["linear", "predalpha"])
    assert c.one(result)["how_far"] is None and len(result.how_far) == 0
    assert result.models.set_index("config").loc["predalpha-0", "status"] == "fitted"
    assert "how_far_not_measured" in c.codes(result)
    assert "how_far_not_measured" not in c.codes(m.made()[1])


def test_a_row_is_inside_the_range_only_between_its_low_and_its_high():
    sizes = np.full(400, 1.0)
    above = _how_far(_walk_like(sizes, sizes, low=np.full(400, -0.5), high=np.full(400, 0.5)))
    assert above["inside"] == 0.0            # every change is 1 up or 1 down
    half = _how_far(_walk_like(sizes, sizes, low=np.full(400, -0.5), high=np.full(400, 1.5)))
    assert half["inside"] == pytest.approx(0.5, abs=0.01)


# ------------------------------------------------------------ files, series, the command

def test_the_file_is_the_result_and_is_written_only_where_it_was_measured(tmp_path):
    table, _ = m.made()
    result = m.forecast(table, out_dir=tmp_path / "with")
    written = pd.read_csv(tmp_path / "with" / "how_far.csv")
    assert list(written.columns) == list(result.how_far.columns)
    for key in ("change", "expected_change", "size", "simple_size", "low", "high", "y_true"):
        np.testing.assert_allclose(written[key], result.how_far[key], rtol=1e-12)
    document = json.loads((tmp_path / "with" / "forecast.json").read_text(encoding="utf-8"))
    assert document["series"][0]["how_far"] == m.far(result)
    assert len(document["limitations"]) == 7 and len(m.far(result)["limitations"]) == 3
    assert "investment advice" in " ".join(m.far(result)["limitations"])
    c.forecast(c.walk(120), models=["linear"], out_dir=tmp_path / "without")
    assert sorted(os.listdir(tmp_path / "without")) == ["backtest.csv", "forecast.csv",
                                                        "forecast.json"]


def test_the_same_call_gives_the_same_numbers():
    table, result = m.made()
    again = m.forecast(table, n_jobs=2)
    pd.testing.assert_frame_equal(result.how_far, again.how_far)
    assert m.far(result) == m.far(again)


def test_how_far_is_of_the_next_row_whatever_the_steps():
    table, one = m.made()
    three = m.forecast(table, steps=3)
    pd.testing.assert_frame_equal(one.how_far, three.how_far)
    first, second = m.far(one), m.far(three)
    assert {k: v for k, v in first.items() if k != "next"} == {
        k: v for k, v in second.items() if k != "next"}
    assert len(three.forecast) == 3


def test_each_series_is_walked_on_its_own():
    north, south = m.prices(420, seed=1), m.gaps(420, seed=2)
    both = pd.concat([north.assign(shop="north"), south.assign(shop="south")]).sort_values(
        ["day", "shop"], kind="stable").reset_index(drop=True)
    result = m.forecast(both, group_col="shop")
    records = {s["name"]: s["how_far"] for s in result.to_dict()["series"]}
    assert records["north"]["change"] == "percent" and records["south"]["change"] == "difference"
    for name, alone in (("north", north), ("south", south)):
        solo = m.forecast(alone)
        ours = result.how_far[result.how_far["series"] == name].reset_index(drop=True)
        for key in ("change", "expected_change", "size", "low", "high"):
            np.testing.assert_allclose(ours[key], solo.how_far[key], rtol=1e-12)
        assert records[name]["skill"] == pytest.approx(m.far(solo)["skill"], rel=1e-12)
    # Rows of the table, not of a series: the two are interleaved.
    assert list(result.how_far["row"][:2]) == [630, 632]
    assert list(result.how_far["origin_row"][:2]) == [628, 630]


def test_the_command_takes_the_name_and_says_how_far(tmp_path):
    data, out = tmp_path / "prices.csv", tmp_path / "out"
    m.prices(420).to_csv(data, index=False)
    done = subprocess.run(
        [sys.executable, "-m", "predictable_professor", "forecast", "--data", str(data), "--target", "y",
         "--time-col", "day", "--models", "predalpha", "--n-jobs", "1", "--out", str(out)],
        capture_output=True, text=True, cwd=h.REPO_ROOT if hasattr(h, "REPO_ROOT") else None)
    assert done.returncode == 0, done.stderr
    assert "how far (predalpha), next row: skill" in done.stdout
    assert "how_far.csv" in done.stdout and (out / "how_far.csv").is_file()
    helped = subprocess.run([sys.executable, "-m", "predictable_professor", "forecast", "--help"],
                            capture_output=True, text=True,
                            cwd=h.REPO_ROOT if hasattr(h, "REPO_ROOT") else None)
    assert "predalpha" in helped.stdout
