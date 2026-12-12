"""T80: the leak screen with three or more classes (CP11 contract section 5; D88 (4)).

Guards: M72 (the direct reader is a tree of at most k leaves), M73 (columns are read by
their levels), M80 (the class reading's warning names the class the column tells apart).

The readers' skills are recomputed here with scikit-learn's trees on folds the test
builds itself (contract 5.2 names the constructors), to show that each table separates
the right reading from the faulty one.
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}
CODE = {"north": 2, "east": 7, "west": 4}


def _leak_table(n=900, seed=0):
    """The signal table with `region_code` (an exact whole-number copy), `west_flag` (1 for
    west), `refund_amount` (a number filled in only for west) and `gap_east` (a number
    empty only for east)."""
    frame = m.kclass_frame(n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    y = frame["y"].to_numpy()
    frame["region_code"] = [CODE[v] for v in y]
    frame["west_flag"] = (y == "west").astype(int)
    frame["refund_amount"] = np.where(y == "west", rng.uniform(10, 500, size=n), np.nan)
    frame["gap_east"] = np.where(y == "east", np.nan, rng.normal(size=n))
    frame["half_missing"] = np.where(rng.random(n) < 0.5, np.nan, rng.normal(size=n))
    return frame


@pytest.fixture(scope="module")
def leak_run():
    frame = _leak_table(seed=81)
    return frame, m.run(frame, **SAID)


def test_rule_1_reads_one_class_against_another(leak_run):
    """5.1: missing for more than 95% of one class and less than 5% of another: excluded
    `missing_by_class`, whichever class it is; missing at random is kept."""
    _, result = leak_run
    leaks = m.leaks(result)
    assert leaks.get("refund_amount") == "missing_by_class", leaks
    assert leaks.get("gap_east") == "missing_by_class", leaks
    assert m.column_of(result, "half_missing")["role"] == "feature"


def test_rule_2_excludes_an_exact_copy_of_the_class(leak_run):
    """5.2, 5.3: a whole-number copy of the class is excluded `predicts_target`."""
    _, result = leak_run
    assert m.leaks(result).get("region_code") == "predicts_target"


def test_honest_columns_are_quiet_features(leak_run):
    _, result = leak_run
    for name in ("f1", "f2", "z1", "colour", "half_missing"):
        record = m.column_of(result, name)
        assert record["role"] == "feature" and record["leak_rule"] is None, record
        assert not [w for w in h.records(result.warnings) if w["column"] == name], name


def test_a_column_that_gives_one_class_away_is_warned_about_and_kept(leak_run):
    """5.4: kept as a feature, one `strong_single_column` warning of the third form: the
    class, its skill and the skill over all classes."""
    _, result = leak_run
    assert m.column_of(result, "west_flag")["role"] == "feature"
    found = [w for w in h.records(result.warnings) if w["column"] == "west_flag"]
    assert [w["code"] for w in found] == ["strong_single_column"], found
    text = found[0]["message"]
    assert "'west'" in text and "1.000" in text, text
    assert any(0.0 < v < 0.9 for v in m.numbers_in(text)), text


def test_m80_the_class_warning_names_the_class_the_column_tells_apart(leak_run):
    """M80: the warning names the class the column tells from the rest (5.4).

    `west_flag` tells 'west', the last class in class order, from the rest; by hand its
    ROC AUC against "the row is west" is 1 and against "the row is east" (the first class)
    far from it. With the fault the warning names 'east'.
    """
    frame, result = leak_run
    y = frame["y"].to_numpy()
    flag = frame["west_flag"].to_numpy()
    by_class = {c: m.auc_one_against_rest(y == c, flag) for c in m.SORTED_REGIONS}
    assert by_class["west"] == 1.0 and by_class["east"] < 0.75, by_class
    assert result.to_dict()["task"]["classes"][0] == "east"
    found = [w for w in h.records(result.warnings) if w["column"] == "west_flag"]
    assert len(found) == 1, found
    text = found[0]["message"]
    assert "'west'" in text, text
    assert "'east'" not in text and "'north'" not in text, text


# ------------------------------------------------------------------- M72

def _m72_table(seed=0):
    """Time order, 400 days, one row each: 'east' and 'north' throughout, 'west' 10 rows,
    4 of them training rows (one in each of the training blocks 1, 3, 4 and 6), so no
    fold trains on five rows of it. `copy` is the class written as a number, north about
    2, west about 4, east about 7, each with a drift in time of 1e-4 a day: north and west
    upward, east downward. The values are all distinct (not read by levels)."""
    rng = np.random.default_rng(seed)
    n = 400
    y = np.where(rng.random(n) < 0.5, "east", "north").astype(object)
    y[[20, 120, 170, 270, 310, 330, 350, 365, 380, 395]] = "west"
    day = np.arange(n)
    frame = pd.DataFrame({
        "date": pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "f1": rng.normal(size=n) + (y == "north"), "z1": rng.normal(size=n), "y": y})
    frame["copy"] = np.where(y == "north", 2 + day * 1e-4,
                             np.where(y == "east", 7 + (n - day) * 1e-4, 4 + day * 1e-4))
    return frame


def _pooled_skill(x, y, folds, make):
    """2 x the macro ROC AUC - 1 of one reader over the pooled validation rows of the folds
    whose two parts hold every class; a class a fit did not hold gets 0."""
    k = int(y.max()) + 1
    truth, proba = [], []
    for train, valid in folds:
        if len(set(y[train])) < k or len(set(y[valid])) < k:
            continue
        model = make().fit(x[train].reshape(-1, 1), y[train])
        got = model.predict_proba(x[valid].reshape(-1, 1))
        full = np.zeros((len(valid), k))
        for j, code in enumerate(model.classes_):
            full[:, int(code)] = got[:, j]
        truth.append(y[valid])
        proba.append(full)
    return m.skill_of(m.macro_auc(np.concatenate(truth), np.concatenate(proba)))


def test_m72_an_exact_copy_of_a_small_class_is_excluded():
    """M72: with three or more classes the direct reader is a tree of at most k leaves and
    no minimum leaf (5.2).

    'west' has at most 3 rows in the training rows of any scored fold, so the screen's tree
    (leaves of at least 5 rows) cannot give it a leaf of its own, and a tree of one split
    cannot either (three classes, two leaves). Recomputed here on the time-ordered folds
    (six blocks of 50 training rows): the tree and the one split read the copy at a skill
    well under 0.98, the tree of three leaves at 1. With the fault only the first two are
    read, and the copy is kept.
    """
    from sklearn.tree import DecisionTreeClassifier

    frame = _m72_table(seed=0)
    result = m.run(frame, time_col="date", group_col=False)
    folds_out = result.to_dict()["validation"]["folds"]
    assert [f["training_rows"] for f in folds_out] == [50, 100, 150, 200, 250]
    assert h.rows_of(result)["training"] == 300

    y = m.codes_of(frame["y"].tolist(), m.SORTED_REGIONS)
    x = frame["copy"].to_numpy()
    blocks = [np.arange(50 * b, 50 * (b + 1)) for b in range(6)]
    folds = [(np.concatenate(blocks[:k]), blocks[k]) for k in range(1, 6)]
    assert max(int((y[train] == 2).sum()) for train, valid in folds
               if len(set(y[valid])) == 3) < 5
    tree = _pooled_skill(x, y, folds, lambda: DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=5, random_state=0))
    stump = _pooled_skill(x, y, folds, lambda: DecisionTreeClassifier(
        max_depth=1, min_samples_leaf=1, random_state=0))
    k_leaves = _pooled_skill(x, y, folds, lambda: DecisionTreeClassifier(
        max_leaf_nodes=3, min_samples_leaf=1, random_state=0))
    assert tree < 0.9 and stump < 0.9 and k_leaves == 1.0, (tree, stump, k_leaves)

    assert m.leaks(result).get("copy") == "predicts_target", m.leaks(result)
    assert m.fold_scored(result) == [False, True, True, False, True]


# ------------------------------------------------------------------- M73

def _coded_table(seed=0, n=1200, n_levels=150):
    """A text code of 150 levels, each level of one class (its class drawn in turn), the
    labels in random order: about 8 rows a level."""
    rng = np.random.default_rng(seed)
    labels = [f"L{i:03d}" for i in rng.permutation(n_levels)]
    owner = {lv: m.SORTED_REGIONS[i % 3] for i, lv in enumerate(labels)}
    y = rng.choice(np.array(m.SORTED_REGIONS, dtype=object), size=n)
    by = {c: [lv for lv in labels if owner[lv] == c] for c in m.SORTED_REGIONS}
    frame = pd.DataFrame({"f1": rng.normal(size=n) + (y == "east"), "z1": rng.normal(size=n),
                          "code": [by[c][rng.integers(len(by[c]))] for c in y], "y": y})
    return frame


def test_m73_the_class_written_as_a_code_is_excluded():
    """M73: with three or more classes a categorical column is read by its levels (5.2).

    Each level holds one class, so the reading by levels gives each validation row its
    class with share 1; the screen's tree, on the levels in sorted order with leaves of at
    least 5 rows and depth 6, cannot isolate 150 levels whose classes alternate at random.
    Recomputed here on five stratified folds of the test's own: the levels near 1, the
    tree under 0.9. With the fault only the tree reads it, and the code is kept.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.tree import DecisionTreeClassifier

    frame = _coded_table(seed=3)
    y = m.codes_of(frame["y"].tolist(), m.SORTED_REGIONS)
    order = {lv: i for i, lv in enumerate(sorted(set(frame["code"])))}
    x = np.array([order[v] for v in frame["code"]], dtype=float)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(x, y))
    tree = _pooled_skill(x, y, folds, lambda: DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=5, random_state=0))
    truth, shares = [], []
    for train, valid in folds:
        table = pd.crosstab(x[train], y[train], normalize="index")
        seen = np.isin(x[valid], table.index)
        truth.append(y[valid][seen])
        shares.append(table.loc[x[valid][seen]].to_numpy())
    levels = m.skill_of(m.macro_auc(np.concatenate(truth), np.concatenate(shares)))
    assert tree < 0.9 and levels > 0.99, (tree, levels)

    result = m.run(frame, **SAID)
    assert m.leaks(result).get("code") == "predicts_target", m.leaks(result)
    message = [w["message"] for w in h.records(result.warnings) if w["column"] == "code"]
    assert len(message) == 1 and "group_col" in message[0], message
    assert m.column_of(result, "f1")["role"] == "feature"


def test_rule_3_warns_on_the_macro_skill_with_todays_text():
    """5.3: a copy of the class with 5% of its cells drawn again at random: its macro skill
    is between 0.90 and 0.98, so it is kept with one `strong_single_column` warning of
    today's form, which names no class (no class reaches 0.98 alone)."""
    frame = m.kclass_frame(1200, seed=151)
    rng = np.random.default_rng(152)
    noisy = frame["y"].to_numpy().copy()
    flip = rng.random(len(noisy)) < 0.05
    noisy[flip] = rng.choice(np.array(m.SORTED_REGIONS, dtype=object), int(flip.sum()))
    frame["noisy_copy"] = noisy
    result = m.run(frame, **SAID)
    assert m.column_of(result, "noisy_copy")["role"] == "feature"
    found = [w for w in h.records(result.warnings) if w["column"] == "noisy_copy"]
    assert [w["code"] for w in found] == ["strong_single_column"], found
    text = found[0]["message"]
    assert any(0.90 <= v < 0.98 for v in m.numbers_in(text)), text
    assert not any(f"'{c}'" in text for c in m.SORTED_REGIONS), text
