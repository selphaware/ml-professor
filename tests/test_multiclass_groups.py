"""T78: the grouped scheme, `duplicates="group"`, the fast cap of whole entities and a
panel under time order, with three or more classes (CP11 contract sections 2.2, 2.4;
D88 (5)).

Guards: M70 (a unit split equally between classes counts with the later class), M71
(the grouped holdout is drawn for the units of every class).
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SEEDS = range(10)


def _split(frame, seed, column="who"):
    from predictable_professor import stages

    return stages.split_random(len(frame), classes=frame["y"].to_numpy(dtype=object),
                               seed=seed, groups=frame[column].to_numpy(dtype=object))


# --------------------------------------------------------------------- M70

def _ties_table(seed=0):
    """120 units of two rows: 40 of 'a' and 'c' (one row each: a tie), 40 of 'a' only, 40
    of 'b' only. Rows shuffled."""
    rng = np.random.default_rng(seed)
    who, y = [], []
    for u in range(120):
        pair = ("a", "c") if u < 40 else (("a", "a") if u < 80 else ("b", "b"))
        who.extend([f"u{u:03d}", f"u{u:03d}"])
        y.extend(pair)
    n = len(who)
    frame = pd.DataFrame({"who": who, "f1": rng.normal(size=n), "z1": rng.normal(size=n),
                          "y": y})
    return frame.iloc[rng.permutation(n)].reset_index(drop=True)


def _tie_units_held(frame, holdout):
    names = frame["who"].tolist()
    held = {names[int(r)] for r in holdout}
    return (sum(1 for u in held if int(u[1:]) < 40),
            sum(1 for u in held if 40 <= int(u[1:]) < 80),
            sum(1 for u in held if int(u[1:]) >= 80))


def test_m70_a_unit_split_equally_counts_with_the_later_class():
    """M70: a unit whose rows are split equally between classes counts with the later
    class in class order (2.4).

    The 40 tie units count with 'c', so the units of 'c' are exactly the tie units: 80
    rows in units of 2, and property 3 holds exactly 10 of them out; the units of 'a' are
    the 40 pure ones, and 10 of them are held out too. With the fault the tie units count
    with 'a': one pool of 80 units from which 20 are drawn, the tie units among them a
    hypergeometric count that is 10 with a chance of about 0.2. Over ten seeds the counts
    (10, 10, 10) every time can then not happen but by a chance of about 1e-7.
    """
    frame = _ties_table(seed=7)
    units = frame["who"].tolist()
    unit_class = m.unit_classes(units, frame["y"].tolist(), ["a", "b", "c"])
    assert sum(1 for u, cls in unit_class.items() if cls == "c") == 40
    for seed in SEEDS:
        holdout = [int(r) for r in _split(frame, seed)["holdout"]]
        assert _tie_units_held(frame, holdout) == (10, 10, 10), seed
        m.assert_property_three_per_class(holdout, units, unit_class, where=f"seed {seed}")

    result = m.run(frame, time_col=False, group_col="who", seed=3)
    holdout = h.holdout_rows(result)
    assert _tie_units_held(frame, holdout) == (10, 10, 10)
    assert sorted(holdout) == [int(r) for r in _split(frame, 3)["holdout"]]
    assert result.to_dict()["validation"]["scheme"] == "grouped"


# --------------------------------------------------------------------- M71

def _four_class_units(seed=0, n_entities=160):
    return m.kclass_entities(n_entities, seed=seed,
                             regions=("east", "north", "south", "west"), stray=0.1)


def test_m71_the_holdout_is_drawn_for_the_units_of_every_class():
    """M71: the grouped holdout is drawn once for each class, on the units of that class
    (2.4).

    Four classes, 40 entities each. Property 3 is asserted for the units of every class,
    the third and the fourth included: with the fault no unit of 'south' or 'west' is held
    out, so property 3 fails for them (or, with no stray row of those classes held out,
    the run stops with class_missing).
    """
    frame = _four_class_units(seed=71)
    classes = ["east", "north", "south", "west"]
    units = frame["who"].tolist()
    unit_class = m.unit_classes(units, frame["y"].tolist(), classes)
    assert sorted(set(unit_class.values())) == classes
    for seed in range(5):
        holdout = [int(r) for r in _split(frame, seed)["holdout"]]
        m.assert_property_three_per_class(holdout, units, unit_class, where=f"seed {seed}")
        held_classes = {unit_class[units[r]] for r in holdout}
        assert held_classes == set(classes), (seed, held_classes)

    result = m.run(frame, time_col=False, group_col="who")
    holdout = h.holdout_rows(result)
    m.assert_property_three_per_class(holdout, units, unit_class, where="profile")
    assert {unit_class[units[r]] for r in holdout} == set(classes)


# ------------------------------------------------------- the grouped run (2.4)

def test_a_grouped_run_keeps_units_whole_and_every_class_on_both_sides():
    """2.4, 2.5, 6.1: no entity on both sides nor in two folds; every class on both sides;
    the interval of resampled entities and no p-value; the headline recomputed."""
    frame = _four_class_units(seed=72, n_entities=200)
    log, _ = s.rec()
    families = [m.wrap_family("rec", log, n_classes=4)]
    result = m.run(frame, time_col=False, group_col="who", families=families)
    names = frame["who"].tolist()
    labels = frame["y"].tolist()
    hold = set(h.holdout_rows(result))
    held_units = {names[r] for r in hold}
    train_units = {names[r] for r in range(len(frame)) if r not in hold}
    assert not held_units & train_units
    assert {labels[r] for r in hold} == {labels[r] for r in range(len(frame)) if r not in hold}
    assert len({labels[r] for r in hold}) == 4

    training = set(range(len(frame))) - hold
    fold_models = [o for o in log.objects("model") if set(o["fit"]) != training]
    assert len(fold_models) == 5
    validation_units = []
    for o in fold_models:
        assert not set(o["fit"]) & hold
        own = {names[r] for r in o["predict"]}
        assert not own & {names[r] for r in o["fit"]}
        validation_units.append(own)
    assert sum(len(v) for v in validation_units) == len(set().union(*validation_units))

    m.assert_headline_recomputed(result)
    head = result.headline
    assert head["interval_method"] == "bootstrap_groups"
    assert head["p_value"] is None and head["n_permutations"] is None


def test_a_large_unit_is_named_by_the_rows_of_the_units_of_its_class():
    """2.4: a unit of a quarter or more of the rows of the units of its class is named;
    here one 'west' unit of 30 rows among 90 rows of 'west' units."""
    rng = np.random.default_rng(73)
    sizes, labels = [30] + [3] * 20, ["west"] * 21
    sizes += [3] * 40 + [3] * 40
    labels += ["east"] * 40 + ["north"] * 40
    who, y = [], []
    for k, (size, label) in enumerate(zip(sizes, labels)):
        who.extend([f"e{k:03d}"] * size)
        y.extend([label] * size)
    n = len(who)
    frame = pd.DataFrame({"who": who, "f1": rng.normal(size=n), "y": y})
    frame = frame.iloc[rng.permutation(n)].reset_index(drop=True)
    result = m.run(frame, time_col=False, group_col="who")
    found = s.warning_records(result, s.KEPT)
    assert len(found) == 1, s.codes(result)
    text = str(found[0]["message"])
    assert 30.0 in m.numbers_in(text) and s.holds_number(text, 100 * 30 / 90, within=0.6), text
    assert s.LARGE_KEPT in text, text
    assert "e000" not in {frame["who"][r] for r in h.holdout_rows(result)}


# ---------------------------------------------------- duplicates="group" (2.4)

def test_duplicates_group_keeps_every_combination_on_one_side():
    """2.4: under `duplicates="group"` the units are the combinations of the features,
    counted with the class most of their rows hold: no combination on both sides, every
    class on both sides."""
    rng = np.random.default_rng(74)
    n = 900
    frame = pd.DataFrame({"a": rng.integers(0, 6, n), "b": rng.integers(0, 6, n)})
    names = np.array(["east", "north", "west"], dtype=object)
    frame["y"] = names[(frame["a"].to_numpy() + rng.integers(0, 2, n)) % 3]
    result = m.run(frame, time_col=False, group_col=False, duplicates="group")
    hold = set(h.holdout_rows(result))
    key = list(zip(frame["a"], frame["b"]))
    assert not {key[r] for r in hold} & {key[r] for r in range(n) if r not in hold}
    assert {frame["y"][r] for r in hold} == set(names)
    assert result.to_dict()["validation"]["scheme"] == "grouped"
    m.assert_headline_recomputed(result)


# ------------------------------------------------------- the fast cap (2.2)

def test_the_fast_cap_keeps_whole_entities_with_k_classes():
    """2.2: with an entity column the cap keeps whole entities, as for two classes."""
    frame = m.kclass_entities(650, seed=75, sizes=(4, 5), stray=0.1)
    assert len(frame) == 2600
    log, _ = s.rec()
    result = m.run(frame, time_col=False, group_col="who",
                   families=[m.wrap_family("rec", log, n_classes=3)])
    rows = h.rows_of(result)
    assert rows["dropped_row_cap"] == 600 and rows["training"] + rows["holdout"] == 2000
    hold = set(h.holdout_rows(result))
    final = max((o for o in log.objects("model")), key=lambda o: len(o["fit"]))
    kept = hold | set(final["fit"])
    assert len(kept) == 2000
    names = frame["who"].tolist()
    size = pd.Series(names).value_counts().to_dict()
    kept_count = pd.Series([names[r] for r in kept]).value_counts().to_dict()
    assert all(kept_count[u] == size[u] for u in kept_count)


# ------------------------------------------------- a panel under time order

def test_a_panel_under_time_order_with_k_classes():
    """Time order with an entity column: the split by time, the block bootstrap, the
    headline recomputed."""
    frame = m.kclass_panel(160, 5, seed=76)
    result = m.run(frame, time_col="date", group_col="who")
    doc = result.to_dict()
    assert doc["validation"]["scheme"] == "time_ordered"
    dates = frame["date"].tolist()
    hold = h.holdout_rows(result)
    assert min(dates[r] for r in hold) > max(dates[r] for r in range(len(frame))
                                             if r not in set(hold))
    m.assert_headline_recomputed(result)
    assert doc["headline"]["interval_method"] == "bootstrap_blocks"
    assert doc["headline"]["p_value"] is None
