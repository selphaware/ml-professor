"""T78, T79: rows, floors, the split, the folds, the models and the selection with three
or more classes (CP11 contract sections 2.1 to 2.3, 2.5 to 2.7, 3.1, 3.3, 4.4; D88 (3)).

Guards: M75 (`small_holdout` names the rarest class), M76 (a fold that lacks a class is
not scored), M78 (the models are handed codes in sorted class order).
"""
import math

import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}


def _with_counts(counts, seed=0, names=("a", "b", "c")):
    """Exactly `counts` rows of each class; `f1` carries the class."""
    means = {name: (1.0 * i, 0.0) for i, name in enumerate(names)}
    return m.kclass_frame(regions=names, counts=counts, means=means, seed=seed,
                          first_rows=tuple(reversed(names)))


# ------------------------------------------------------------ the floor (2.1)

def test_a_class_under_the_floor_stops_with_its_name_and_count(tmp_path):
    """2.1: one class of 6 rows: too_few_rows, naming how many classes are under, the
    smallest with its rows, the floor, and what would run. Nothing is dropped."""
    frame = m.kclass_frame(counts=(300, 150, 6), seed=11)
    err = m.raised(frame, out_dir=tmp_path / "out", **SAID)
    text = str(err)
    assert err.code == "too_few_rows", f"{type(err).__name__}: {err}"
    assert "1 of the 3 classes" in text, text
    assert "'west'" in text and 6.0 in m.numbers_in(text), text
    assert 10.0 in m.numbers_in(text), text
    assert "without the rows" in text and "merged into another class" in text, text
    assert h.files_in(tmp_path / "out") == []


def test_two_classes_under_the_floor_name_the_smallest_first_in_class_order():
    """2.1: two classes of 7 rows each under the floor: '2 of the 4 classes', the smallest
    the first in class order among equals ('south' before 'west')."""
    frame = m.kclass_frame(regions=("north", "east", "west", "south"),
                           counts=(200, 120, 7, 7), seed=12)
    err = m.raised(frame, **SAID)
    text = str(err)
    assert err.code == "too_few_rows", text
    assert "2 of the 4 classes" in text and "'south'" in text and "'west'" not in text, text
    assert 7.0 in m.numbers_in(text), text


def test_with_two_classes_the_floor_message_is_unchanged():
    """0, 2.1: k = 2 keeps today's message, of the rarer class (its wording is the
    implementation's own), and none of the k-class message's parts."""
    frame = h.clf_frame(200, seed=4)
    frame["y"] = 0
    frame.loc[[3, 50, 90, 120, 170], "y"] = 1
    err = m.raised(frame, **SAID)
    assert err.code == "too_few_rows"
    text = str(err)
    assert "rarer class" in text.lower() and 10.0 in m.numbers_in(text), text
    assert "of the 2 classes" not in text and "merged" not in text, text


def _late_capped(early, late, n=2500):
    """Time order, one row a day: the fast cap keeps the latest 2,000 rows. 'west' has
    `early` rows before the cap's first day and `late` after it."""
    rng = np.random.default_rng(21)
    labels = np.where(rng.random(n) < 0.5, "east", "north").astype(object)
    labels[rng.choice(np.arange(10, n - 2000 - 10), early, replace=False)] = "west"
    labels[rng.choice(np.arange(n - 2000 + 10, n - 10), late, replace=False)] = "west"
    frame = pd.DataFrame({
        "date": pd.date_range("2015-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "f1": rng.normal(size=n), "y": labels})
    return frame


@pytest.mark.parametrize("early,late,code", [
    (6, 6, "fast_profile_too_few_rows"),
    (5, 3, "too_few_rows"),
])
def test_under_the_cap_the_fast_profile_rule_holds(early, late, code):
    """2.1, 2.2: a class under the floor only because the cap left rows out is the fast
    profile's own error; when the full profile would stop too, its error is raised."""
    frame = _late_capped(early, late)
    err = m.raised(frame, time_col="date", group_col=False)
    assert err.code == code, f"{type(err).__name__}: {err}"
    if code == "too_few_rows":
        # The class floor's own message (2.1); the fast profile's error keeps the wording
        # of today's rule, which the contract does not extend to name the class.
        assert "'west'" in str(err), str(err)


# ------------------------------------------------------ the random split (2.3)

def test_the_split_is_stratified_on_every_class():
    """2.3, from the result: a holdout of ceil(n/4) rows, each class within one of a
    quarter of its rows; `validation.stratified` true."""
    frame = m.kclass_frame(617, seed=13)
    result = m.run(frame, **SAID)
    rows = h.holdout_rows(result)
    assert len(rows) == math.ceil(617 / 4) == h.rows_of(result)["holdout"]
    labels = frame["y"].to_numpy()
    for cls in m.REGIONS:
        size = int((labels == cls).sum())
        held = int((labels[rows] == cls).sum())
        assert abs(held - size / 4) < 1, (cls, held, size)
    validation = result.to_dict()["validation"]
    assert validation["scheme"] == "random" and validation["stratified"] is True
    sizes = [f["validation_rows"] for f in validation["folds"]]
    assert max(sizes) - min(sizes) <= 1


# ------------------------------------------------- a class on both sides (2.5)

def _time_table(n, west_rows, seed=31):
    rng = np.random.default_rng(seed)
    labels = np.where(rng.random(n) < 2 / 3, "east", "north").astype(object)
    labels[list(west_rows)] = "west"
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "f1": rng.normal(size=n) + (labels == "east"), "z1": rng.normal(size=n),
        "y": labels})


def test_a_class_missing_from_the_holdout_stops(tmp_path):
    """2.5: time order, 'west' only in the first 600 of 1,000 days: class_missing, the
    holdout named, the class named, how many are missing, what would run."""
    rows = list(range(5, 600, 30))
    err = m.raised(_time_table(1000, rows), time_col="date", group_col=False,
                   out_dir=tmp_path / "out")
    text = str(err)
    assert err.code == "class_missing", f"{type(err).__name__}: {err}"
    assert isinstance(err, __import__("predictable_professor").errors.ClassMissingError)
    assert "holdout" in text.lower() and "'west'" in text, text
    assert "without the rows" in text and "merged into another class" in text, text
    assert h.files_in(tmp_path / "out") == []


def test_two_classes_missing_from_the_holdout_are_counted():
    """2.5: the first missing class in class order is named, with how many are missing."""
    frame = _time_table(1000, list(range(5, 600, 30)))
    frame.loc[list(range(17, 600, 30)), "y"] = "south"
    err = m.raised(frame, time_col="date", group_col=False)
    text = str(err)
    assert err.code == "class_missing", f"{type(err).__name__}: {err}"
    assert "'south'" in text and "'west'" not in text, text
    assert "2 of the 4 classes" in text, text


def test_a_class_missing_from_the_training_rows_stops():
    """2.5: 'west' only in the last 200 of 1,000 days, so only in the holdout."""
    rows = list(range(805, 1000, 15))
    err = m.raised(_time_table(1000, rows), time_col="date", group_col=False)
    text = str(err)
    assert err.code == "class_missing", f"{type(err).__name__}: {err}"
    assert "training rows" in text and "'west'" in text, text


def test_no_fold_that_holds_every_class_stops():
    """2.6: 'west' in the last training block and the holdout only: every fold lacks it in
    its training rows or its validation rows, so no fold is scored: class_missing."""
    # 600 days: holdout the last 150, six training blocks of 75; block 6 is 375 to 449.
    rows = [380, 400, 420, 440, 460, 480, 500, 520, 540, 560]
    err = m.raised(_time_table(600, rows), time_col="date", group_col=False)
    text = str(err)
    assert err.code == "class_missing", f"{type(err).__name__}: {err}"
    assert "No fold" in text or "no fold" in text, text


def test_with_two_classes_the_same_table_is_one_class():
    """2.5, 2.6: k = 2 keeps `one_class`."""
    frame = _time_table(1000, [])
    frame["y"] = np.where(np.arange(1000) < 800, "east", frame["y"])
    frame.loc[[5, 900, 950], "y"] = "north"
    frame.loc[frame.index[:700:20], "y"] = "north"
    frame.loc[frame.index[800:], "y"] = "east"
    err = m.raised(frame, time_col="date", group_col=False)
    assert err.code == "one_class", f"{type(err).__name__}: {err}"


# ---------------------------------------------------------- folds (2.6) M76

# 600 days, one row each: the holdout is the last 150 days; the training rows are six
# blocks of 75 (days 0-74, 75-149, ..., 375-449), fold k trains on blocks 1..k and
# validates on block k+1. 'west' is in blocks 1, 3 and 5 and in the holdout.
M76_WEST = [10, 40, 160, 200, 310, 350, 460, 500, 540, 580]


def test_m76_a_fold_that_lacks_a_class_is_not_scored():
    """M76: a fold whose validation rows lack a class is not scored (2.6).

    Folds 1, 3 and 5 validate on blocks 2, 4 and 6, which hold no 'west', while their
    training rows do (block 1 holds two). With the fault those three folds are scored over
    the two classes their validation rows hold, so `scored` reads all true and every model
    has five fold scores: the assertion on [F, T, F, T, F] cannot hold.
    """
    frame = _time_table(600, M76_WEST)
    result = m.run(frame, time_col="date", group_col=False)
    folds = result.to_dict()["validation"]["folds"]
    assert [f["training_rows"] for f in folds] == [75, 150, 225, 300, 375]
    assert [f["validation_rows"] for f in folds] == [75] * 5

    # By hand: a fold is scored when both of its parts hold every class.
    labels = frame["y"].to_numpy()
    blocks = [np.arange(75 * b, 75 * (b + 1)) for b in range(6)]
    want = []
    for k in range(1, 6):
        train = np.concatenate(blocks[:k])
        has_all = {"west", "east", "north"}
        want.append(set(labels[train]) >= has_all and set(labels[blocks[k]]) >= has_all)
    assert want == [False, True, False, True, False]
    # The separation: the training rows of each unscored fold hold every class, so only
    # the reading of its validation rows leaves it out.
    assert all(set(labels[np.concatenate(blocks[:k])]) == {"west", "east", "north"}
               for k in (1, 3, 5))

    assert m.fold_scored(result) == want
    messages = s.messages(result, "fold_not_scored")
    assert len(messages) == 3, messages
    for k, text in zip((1, 3, 5), messages):
        assert str(k) in text and "lack a class" in text, text
    for model in h.models_of(result):
        if model["status"] == "fitted":
            assert [v is not None for v in model["fold_scores"]] == want, model


# ----------------------------------------------------- small holdout (2.7) M75

def test_m75_small_holdout_names_the_rarest_class():
    """M75: `small_holdout` counts the holdout rows of the rarest class (2.7).

    800 rows: a 100, b 400, c 300. The stratified holdout holds exactly a quarter of
    each: a 25, b 100, c 75. The rarest, 'a', is under 50: one warning naming 'a' and 25.
    With the fault the second class, 'b', is counted: 100 rows, no warning at all.
    """
    frame = _with_counts((100, 400, 300), seed=41)
    result = m.run(frame, **SAID)
    got = m.recompute(result)
    assert got["counts"].tolist() == [25, 100, 75]
    assert got["counts"][1] >= m.SMALL_HOLDOUT > got["counts"].min()
    found = s.messages(result, "small_holdout")
    assert len(found) == 1, h.warnings_of(result)
    assert "'a'" in found[0] and 25.0 in m.numbers_in(found[0]), found[0]
    assert "50" in found[0]


def test_the_rarest_class_among_equals_is_the_first_in_class_order():
    """2.7: a 100, b 400, c 100: 'a' and 'c' each hold 25 holdout rows; 'a' is named."""
    frame = _with_counts((100, 400, 100), seed=42)
    result = m.run(frame, **SAID)
    found = s.messages(result, "small_holdout")
    assert len(found) == 1 and "'a'" in found[0] and "'c'" not in found[0], found


def test_no_small_holdout_when_every_class_has_fifty():
    frame = _with_counts((200, 400, 240), seed=43)
    result = m.run(frame, **SAID)
    assert m.recompute(result)["counts"].min() >= 50
    assert s.messages(result, "small_holdout") == []


# ---------------------------------------------- codes handed to models (3.3) M78

def test_m78_the_models_are_handed_codes_in_sorted_class_order():
    """M78: the class codes handed to the models follow sorted class order (1.3, 3.3).

    The classes first appear as west, north, east and sort as east, north, west: the
    fault hands west 0 where it must be 2, so the codes of every fit differ from the
    sorted positions computed here.
    """
    frame = m.kclass_frame(500, seed=51)
    labels = frame["y"].tolist()
    first = list(dict.fromkeys(labels))
    assert first == ["west", "north", "east"] and first != m.SORTED_REGIONS
    log, families = s.rec()
    result = m.run(frame, families=families, **SAID)
    assert result.to_dict()["task"]["classes"] == m.SORTED_REGIONS
    fits = [ev for ev in log.events if ev["action"] == "fit"]
    assert len(fits) == 6
    for ev in fits:
        want = m.codes_of([labels[r] for r in ev["rows"]], m.SORTED_REGIONS).tolist()
        faulty = m.codes_of([labels[r] for r in ev["rows"]], first).tolist()
        assert want != faulty
        assert ev["y"] == want
        assert ev["y_index_ok"]
        assert all(type(v) is int for v in ev["y"])


def test_with_two_classes_the_models_are_handed_0_and_1():
    """0, 3.3: k = 2: 0 and 1, 1 the second class in sorted order."""
    frame = m.kclass_frame(500, seed=52)
    frame = frame[frame["y"] != "west"].reset_index(drop=True)
    labels = frame["y"].tolist()
    log, families = s.rec()
    m.run(frame, families=families, **SAID)
    for ev in log.events:
        if ev["action"] == "fit":
            assert ev["y"] == [1 if labels[r] == "north" else 0 for r in ev["rows"]]


# ------------------------------------------------------ the selection (4.4)

def test_each_fold_is_scored_by_the_macro_auc_of_its_validation_rows():
    """4.4: a fold score is roc_auc_ovr on that fold's validation rows; cv_mean their
    mean, cv_std their sample deviation; the best cv_mean is chosen."""
    frame = m.kclass_frame(400, seed=61)
    labels = frame["y"].tolist()
    log = h.Log()
    strong = m.separating_values(labels, m.SORTED_REGIONS, seed=1, strength=0.6)
    weak = m.separating_values(labels, m.SORTED_REGIONS, seed=2, strength=0.1)
    families = [m.lookup_family("weak", log, weak), m.lookup_family("strong", log, strong)]
    result = m.run(frame, families=families, **SAID)
    hold = set(h.holdout_rows(result))
    models = {r["family"]: r for r in h.models_of(result)}
    for name, values in (("weak", weak), ("strong", strong)):
        fold_preds = [o["predict"] for o in log.objects("model")
                      if o["family"] == name and not set(o["predict"]) & hold]
        assert len(fold_preds) == 5
        by_hand = sorted(m.macro_auc(m.codes_of([labels[r] for r in rows], m.SORTED_REGIONS),
                                     values[rows]) for rows in fold_preds)
        got = sorted(models[name]["fold_scores"])
        assert np.allclose(got, by_hand, rtol=0, atol=1e-12), (name, got, by_hand)
        assert abs(models[name]["cv_mean"] - float(np.mean(by_hand))) <= 1e-12
        assert abs(models[name]["cv_std"] - float(np.std(by_hand, ddof=1))) <= 1e-12
    assert models["strong"]["chosen"] and not models["weak"]["chosen"]
    assert result.to_dict()["cv"]["greater_is_better"] is True


# ----------------------------------------------------- built-in families (3.1)

def test_the_fast_families_take_k_classes():
    """3.1: the built-in families of the fast profile fit k classes; every fold scored."""
    result = m.run(m.kclass_frame(500, seed=71), **SAID)
    models = h.models_of(result)
    assert models and all(r["status"] == "fitted" for r in models), models
    for r in models:
        assert all(0.0 <= v <= 1.0 for v in r["fold_scores"])
    m.assert_headline_recomputed(result)
    assert result.headline["skill"] > 0.3


def test_the_full_profile_takes_k_classes_with_the_binary_grids():
    """3.1: the full profile on a small table, one thread: the same configurations as a
    two-class run of the same kind of table, each fitted."""
    import predictable_professor

    frame = m.kclass_frame(160, seed=72)
    multi = predictable_professor.profile(frame, "y", profile="full", n_jobs=1, **SAID)
    binary = predictable_professor.profile(frame[frame["y"] != "west"].reset_index(drop=True), "y",
                                           profile="full", n_jobs=1, **SAID)
    configs = [(r["family"], r["params"]) for r in h.models_of(multi)]
    assert configs == [(r["family"], r["params"]) for r in h.models_of(binary)]
    assert {r["family"] for r in h.models_of(multi)} == {"linear", "forest", "boosting"}
    assert all(r["status"] == "fitted" for r in h.models_of(multi)), h.models_of(multi)
    m.assert_headline_recomputed(multi)
