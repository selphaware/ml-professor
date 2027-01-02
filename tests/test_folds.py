"""The number of folds is the caller's, and it moves nothing but the comparison of the models
(CP17; spec 2.1, steps 7 to 9, D111), task T100. F61 and F62 are here."""
import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import cp17_helpers as t
import mlp_helpers as h


@pytest.mark.parametrize("folds", [1, 0, -3, 21, 2.0, 5.5, "5", None, True, False, np.float64(5),
                                   np.bool_(True), [5]], ids=repr)
def test_another_number_of_folds_is_refused_before_anything_is_loaded(folds, tmp_path):
    out = tmp_path / "out"
    assert "folds" in t.refused(t.twice_unreadable(), folds=folds, out_dir=out)
    assert not out.exists()


@pytest.mark.parametrize("folds", [2, 3, 7, 20, np.int64(4), np.uint8(10)], ids=repr)
def test_f61_so_many_folds_everywhere(folds, tmp_path):
    out = tmp_path / "out"
    frame = t.table(n=400)
    result = t.run(frame, folds=folds, out_dir=out)
    d, n = result.to_dict(), int(folds)
    assert type(d["input"]["folds"]) is int
    assert [d["input"]["folds"], d["validation"]["n_folds"], d["cv"]["n_folds"],
            d["cv"]["n_scored_folds"], len(d["validation"]["folds"])] == [n] * 5
    assert all(len(r["fold_scores"]) == n and None not in r["fold_scores"] for r in m.models(result))
    # each training row is validated on once
    parts = d["validation"]["folds"]
    assert sum(f["validation_rows"] for f in parts) == 300
    assert all(f["training_rows"] + f["validation_rows"] == 300 for f in parts)
    assert max(f["validation_rows"] for f in parts) - min(f["validation_rows"] for f in parts) <= 2
    for r in m.models(result):
        assert r["cv_mean"] == pytest.approx(np.mean(r["fold_scores"]), rel=1e-12)
        assert r["cv_std"] == pytest.approx(np.std(r["fold_scores"], ddof=1), rel=1e-9)
    m.assert_files_match(result, out)


@pytest.mark.parametrize("task", [t.CLF, t.REG])
@pytest.mark.parametrize("folds", [2, 3, 10])
def test_f62_the_number_of_folds_moves_no_row_and_no_prediction(task, folds):
    """One setting, so the folds have nothing to choose: every part of the result that is not
    about them is the same."""
    frame = t.table(task, n=260)
    five, other = (t.run(frame, models=["linear"], folds=n) for n in (5, folds))
    assert h.holdout_rows(five) == h.holdout_rows(other)
    assert np.array_equal(t.predicted(five), t.predicted(other))
    a, b = five.to_dict(), other.to_dict()
    for part in ("rows", "task", "columns", "headline", "baselines", "warnings"):
        assert h.plain(a[part]) == h.plain(b[part]), part


def near_copy(n=320, seed=0, noise=0.24):
    """`near` is the target with a noise that puts the screen's skill of it between 0.90 and
    0.98: kept, warned about, and the warning holds that skill to three places."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    return pd.DataFrame({"near": y + noise * rng.normal(size=n), "z": rng.normal(size=n), "y": 10 + 3 * y})


@pytest.mark.parametrize("scheme", ["random", "time", "groups"])
def test_f62_the_leak_screen_reads_its_own_five_folds(scheme):
    frame = near_copy()
    said = {}
    if scheme == "time":
        frame["day"], said = h.dates(len(frame)), {"time_col": "day"}
    if scheme == "groups":
        frame["who"], said = np.arange(len(frame)) // 4, {"group_col": "who"}
    messages = {n: t.told(t.run(frame, folds=n, **said), "strong_single_column") for n in (5, 2, 3, 12)}
    assert len(messages[5]) == 1 and "near" in messages[5][0] and "0.9" in messages[5][0], messages
    assert messages[2] == messages[3] == messages[12] == messages[5]


def test_the_seed_and_the_folds_give_the_same_cut_again():
    frame = t.table(n=200)
    first, second = (t.run(frame, folds=4, seed=9) for _ in range(2))
    m.assert_same_run(first, second)
    other = t.run(frame, folds=4, seed=10)
    assert [r["fold_scores"] for r in m.models(first)] != [r["fold_scores"] for r in m.models(other)]


@pytest.mark.parametrize("n_folds", [2, 3, 8])
def test_under_time_order_each_fold_is_validated_on_the_rows_after_it_trained_on(n_folds):
    """`n` folds are `n + 1` blocks of the training rows: the first is never validated on."""
    from predictable_professor import stages

    frame = h.time_frame(n=240, seed=3)
    result = t.run(frame, time_col="date", folds=n_folds)
    parts = result.to_dict()["validation"]["folds"]
    block = 180 / (n_folds + 1)
    assert [f["fold"] for f in parts] == list(range(1, n_folds + 1))
    for k, fold in enumerate(parts, 1):
        assert abs(fold["training_rows"] - k * block) <= 1 and abs(fold["validation_rows"] - block) <= 1
    split = stages.split_time(np.arange(240), n_folds=n_folds)
    assert len(split["folds"]) == n_folds
    assert [len(f["validation"]) for f in split["folds"]] == [f["validation_rows"] for f in parts]
    assert all(max(f["training"]) < min(f["validation"]) for f in split["folds"])
    assert h.holdout_rows(result) == h.holdout_rows(t.run(frame, time_col="date"))


def test_whole_entities_stay_in_one_fold_whatever_their_number():
    from predictable_professor import stages

    who = np.repeat(np.arange(60), 5)
    for n_folds in (2, 3, 9):
        split = stages.split_random(300, groups=who, n_folds=n_folds)
        assert len(split["folds"]) == n_folds
        parts = [set(who[f["validation"]]) for f in split["folds"]]
        assert sum(len(p) for p in parts) == len(set().union(*parts))
        assert set(who[split["training"]]) == set().union(*parts)
        assert np.array_equal(split["holdout"], stages.split_random(300, groups=who)["holdout"])


def test_more_folds_than_the_entities_or_the_timestamps_left_stop_the_run():
    from predictable_professor import errors

    frame = t.table(n=200).assign(who=np.arange(200) % 10)
    assert t.run(frame, group_col="who", folds=5).to_dict()["validation"]["n_folds"] == 5
    err = m.raised(frame, group_col="who", time_col=False, folds=9)
    assert isinstance(err, errors.TooFewGroupsError) and "9" in str(err), err
    dated = h.panel_frame(n_times=16, per_time=10).rename(columns={"date": "when"})
    assert t.run(dated, time_col="when", folds=5)
    err = m.raised(dated, time_col="when", group_col=False, folds=12)
    assert isinstance(err, errors.TooFewRowsError), err
    assert "12 folds" in str(err) and "fewer" in str(err), "it says what would help"


def test_a_gap_that_leaves_a_short_first_fold_without_rows_says_that_fewer_folds_help():
    from predictable_professor import errors

    dated = h.panel_frame(n_times=160, per_time=2).rename(columns={"date": "when"})
    assert t.run(dated, time_col="when", gap=8, folds=5).to_dict()["validation"]["gap"] == 8
    err = m.raised(dated, time_col="when", group_col=False, gap=8, folds=20)
    assert isinstance(err, errors.GapError), err
    assert "20 folds" in str(err) and "fewer" in str(err), err
    err = m.raised(dated, time_col="when", group_col=False, gap=40, folds=2)
    assert isinstance(err, errors.GapError) and "folds were asked" not in str(err), err


def test_a_class_too_small_for_so_many_folds_leaves_some_unscored_and_says_which():
    """Eleven rows of a class, eight of them for training: with twelve folds four hold none."""
    frame = t.table(n=240)
    frame["y"] = np.where(np.arange(240) % 22 == 0, "rare", "common")
    result = t.run(frame, folds=12)
    d = result.to_dict()
    unscored = [f["fold"] for f in d["validation"]["folds"] if not f["scored"]]
    assert len(unscored) == 4 and d["cv"]["n_scored_folds"] == 8
    told = t.told(result, "fold_not_scored")
    assert len(told) == 4 and all(str(k) in text for k, text in zip(unscored, told)), told
    for r in m.models(result):
        assert [s is None for s in r["fold_scores"]] == [k + 1 in unscored for k in range(12)]


def test_with_fewer_folds_the_screens_own_are_named_where_they_cannot_be_read():
    """Entities of one class each: two folds each hold both classes, and of the screen's own
    five some hold one."""
    who = np.repeat(np.arange(24), 10)
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"x": rng.normal(size=240), "z": rng.normal(size=240), "who": who,
                          "y": np.where(np.isin(who, [3, 11, 17]), "rare", "common")})
    five = t.run(frame, group_col="who")
    unread = [f["fold"] for f in five.to_dict()["validation"]["folds"] if not f["scored"]]
    assert unread, "precondition: with five folds some hold one class"
    two = t.run(frame, group_col="who", folds=2)
    assert all(f["scored"] for f in two.to_dict()["validation"]["folds"])
    told = t.told(two, "fold_not_scored")
    assert len(told) == len(unread) and all("leak screen" in text for text in told), told
    assert not any("leak screen" in text for text in t.told(five, "fold_not_scored"))


def test_under_the_seam_the_folds_are_the_callers_too():
    log = h.Log()
    result = t.run(t.table(n=200), families=[h.family("rec", log)], folds=3)
    assert len(m.models(result)[0]["fold_scores"]) == 3
