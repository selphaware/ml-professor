"""T84: a second route for the small faults of the tenth pass that one assertion held, and
the seven gate-level faults F36 to F42 by another route than the gate's (CP11 contract
sections 8.2, 8.5).

Each test says which fault it is built to catch, and why the fault must fail it.
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}


def _units_table(spec, seed=0, column="who"):
    """One unit for each entry of `spec`, a list of (unit name, list of labels); rows
    shuffled; `f1` noise."""
    rng = np.random.default_rng(seed)
    who, y = [], []
    for name, labels in spec:
        who.extend([name] * len(labels))
        y.extend(labels)
    n = len(who)
    frame = pd.DataFrame({column: who, "f1": rng.normal(size=n), "z1": rng.normal(size=n),
                          "y": y})
    return frame.iloc[rng.permutation(n)].reset_index(drop=True)


# --------------------------------------------------------------------- M70

def test_m70_a_large_tied_unit_is_named_among_the_units_of_the_later_class():
    """M70, by the large-unit warning: one unit of 20 rows of 'a' and 20 of 'c' counts with
    'c' (2.4). The units of 'c' hold 40 + 80 = 120 rows, so it is a third of them: the
    warning says 33%. With the fault it counts with 'a', whose units hold 40 + 120 = 160
    rows: the warning would say 25%."""
    spec = [("big", ["a"] * 20 + ["c"] * 20)]
    spec += [(f"a{k:02d}", ["a"] * 4) for k in range(30)]
    spec += [(f"b{k:02d}", ["b"] * 4) for k in range(30)]
    spec += [(f"c{k:02d}", ["c"] * 4) for k in range(20)]
    frame = _units_table(spec, seed=131)
    result = m.run(frame, time_col=False, group_col="who")
    found = s.warning_records(result, s.KEPT)
    assert len(found) == 1, s.codes(result)
    text = str(found[0]["message"])
    assert 40.0 in m.numbers_in(text), text
    assert s.holds_number(text, 100 * 40 / 120, within=0.6), text
    assert not s.holds_number(text, 25.0, within=0.6), text


def test_m70_three_way_and_two_way_ties_go_to_the_last_class():
    """M70, by the split itself: units of one row each of 'a', 'b', 'c' count with 'c';
    units of two 'a' and two 'b' with 'b'. Over ten seeds property 3 holds for the units
    of each class read so; with the fault the tied units of three count with 'a', the
    units of 'c' are then only the pure ones and the draws differ."""
    from predictable_professor import stages

    spec = [(f"t{k:02d}", ["a", "b", "c"]) for k in range(40)]
    spec += [(f"d{k:02d}", ["a", "a", "b", "b"]) for k in range(30)]
    spec += [(f"a{k:02d}", ["a"] * 3) for k in range(40)]
    spec += [(f"c{k:02d}", ["c"] * 3) for k in range(10)]
    frame = _units_table(spec, seed=132)
    units = frame["who"].tolist()
    unit_class = m.unit_classes(units, frame["y"].tolist(), ["a", "b", "c"])
    assert {unit_class[f"t{k:02d}"] for k in range(40)} == {"c"}
    assert {unit_class[f"d{k:02d}"] for k in range(30)} == {"b"}
    for seed in range(10):
        split = stages.split_random(len(frame), classes=frame["y"].to_numpy(dtype=object),
                                    seed=seed, groups=frame["who"].to_numpy(dtype=object))
        m.assert_property_three_per_class([int(r) for r in split["holdout"]], units,
                                          unit_class, where=f"seed {seed}")


# --------------------------------------------------------------------- M74

def test_m74_under_the_grouped_scheme_a_resample_without_a_class_is_left_out():
    """M74, by resampled entities: 'west' is held in 3 of the 33 holdout entities, so one
    resample of the entities lacks it with a chance computed here of about 0.04; with 200
    resamples some are left out but for a chance under 1e-3. With the fault all 200 are
    used."""
    spec = [(f"w{k:02d}", ["west"] * 3) for k in range(10)]
    spec += [(f"e{k:02d}", ["east"] * 3) for k in range(60)]
    spec += [(f"n{k:02d}", ["north"] * 3) for k in range(60)]
    frame = _units_table(spec, seed=133)
    frame["f1"] = frame["f1"] + frame["y"].map({"east": 0.0, "north": 1.0, "west": 2.0})
    result = m.run(frame, time_col=False, group_col="who")
    names = frame["who"].tolist()
    held = {names[r] for r in h.holdout_rows(result)}
    with_west = sum(1 for u in held if u.startswith("w"))
    assert len(held) >= 30 and with_west >= 1
    p_lack = (1 - with_west / len(held)) ** len(held)
    assert (1 - p_lack) ** m.FAST_RESAMPLES < 1e-3, (with_west, len(held))
    head = result.headline
    assert head["interval_method"] == "bootstrap_groups"
    assert head["n_resamples_used"] < head["n_resamples"], head


# --------------------------------------------------------------------- M75

def test_m75_under_the_grouped_scheme_the_rarest_class_is_counted():
    """M75, by entities: the holdout's count of each class is the test's own, from the
    predictions; the rarest, 'west', is under 50 and named with its count, while the second
    class, 'north', holds 50 or more (with the fault: no warning)."""
    spec = [(f"w{k:02d}", ["west"] * 4) for k in range(25)]
    spec += [(f"e{k:02d}", ["east"] * 4) for k in range(80)]
    spec += [(f"n{k:02d}", ["north"] * 4) for k in range(80)]
    frame = _units_table(spec, seed=134)
    result = m.run(frame, time_col=False, group_col="who")
    counts = m.recompute(result)["counts"].tolist()
    assert counts[1] >= 50 > counts[2] and counts[2] == min(counts), counts
    found = s.messages(result, "small_holdout")
    assert len(found) == 1, h.warnings_of(result)
    assert "'west'" in found[0] and float(counts[2]) in m.numbers_in(found[0]), found[0]


# --------------------------------------------------------------------- M77

def test_m77_under_time_order_two_columns_short_fail_too():
    """M77, five classes under time order: a family that returns three columns fails; the
    other is chosen (with the fault the short one is fitted, its missing columns zero)."""
    frame = m.kclass_time(900, seed=135, regions=("a", "b", "c", "d", "e"))
    log = h.Log()
    result = m.run(frame, time_col="date", group_col=False,
                   families=[m.wrap_family("short", log, 5, width=3),
                             m.wrap_family("good", log, 5)])
    models = {r["family"]: r for r in h.models_of(result)}
    assert models["short"]["status"] == "failed" and models["good"]["status"] == "fitted"


# --------------------------------------------------------------------- M78

def test_m78_whole_number_classes_are_coded_in_numeric_order():
    """M78, declared whole-number classes 10, 2, 7, first appearing in that order: sorted
    they are 2, 7, 10 (by text they would be 10, 2, 7). Every fit is handed 2 -> 0,
    7 -> 1, 10 -> 2; with the fault 10 -> 0."""
    rng = np.random.default_rng(136)
    n = 450
    y = rng.choice([10, 2, 7], size=n)
    y[:3] = [10, 2, 7]
    frame = pd.DataFrame({"x1": y + rng.normal(size=n), "z1": rng.normal(size=n), "y": y})
    log = h.Log()
    m.run(frame, task="classification", families=[m.wrap_family("rec", log, 3)], **SAID)
    code = {2: 0, 7: 1, 10: 2}
    fits = [ev for ev in log.events if ev["action"] == "fit"]
    assert len(fits) == 6
    for ev in fits:
        assert ev["y"] == [code[int(y[r])] for r in ev["rows"]]


# --------------------------------------------------------------- M80, F39

def test_m80_a_flag_of_the_middle_class_names_that_class():
    """M80, F39: four classes, `north_flag` is 1 for 'north', the second in class order:
    a feature with one `strong_single_column` warning that names 'north' (with M80 it
    names 'east'; with F39 there is no warning)."""
    frame = m.kclass_frame(1000, seed=137, regions=("north", "east", "west", "south"),
                           shares=(0.4, 0.3, 0.2, 0.1),
                           means={"north": (0, 0), "east": (1, 0), "west": (0, 1.5),
                                  "south": (1.5, 1.5)})
    frame["north_flag"] = (frame["y"] == "north").astype(int)
    result = m.run(frame, **SAID)
    assert m.column_of(result, "north_flag")["role"] == "feature"
    found = [w for w in h.records(result.warnings) if w["column"] == "north_flag"]
    assert [w["code"] for w in found] == ["strong_single_column"], found
    assert "'north'" in found[0]["message"], found[0]["message"]
    for other in ("'east'", "'south'", "'west'"):
        assert other not in found[0]["message"]


# --------------------------------------------------------------------- M81

def test_m81_through_the_seam_the_first_class_of_noise_does_not_set_the_p_value():
    """M81, with probabilities the test chose: four classes, the first class's column pure
    noise, the others separating. By hand the first class alone gives a p-value above 0.1
    and the macro score one of at most 0.01; the reported p-value is 1/201."""
    frame = m.kclass_frame(800, seed=138, regions=("north", "east", "west", "south"),
                           shares=(0.25, 0.25, 0.25, 0.25))
    classes = ["east", "north", "south", "west"]
    values = m.separating_values(frame["y"].tolist(), classes, seed=7, strength=0.5,
                                 noise_classes=("east",))
    result = m.run(frame, families=[m.lookup_family("look", h.Log(), values)], **SAID)
    got = m.recompute(result)
    assert abs(got["values"][0] - 0.5) < 0.1, got["values"]
    first_alone = m.permutation_p_value(got["codes"], got["proba"], m.first_class_alone,
                                        n=1000, seed=8)
    macro = m.permutation_p_value(got["codes"], got["proba"], m.macro_auc, n=1000, seed=9)
    assert first_alone > 0.1 and macro <= 0.01, (first_alone, macro)
    head = result.headline
    assert head["p_value"] == 1 / (1 + head["n_permutations"])


# ------------------------------------------------------------ F36 to F42

def test_f36_the_headline_counts_each_class_equally():
    """F36: through the seam, 'west' (10% of the rows) told apart perfectly, 'north' (60%)
    not at all: the unweighted mean of the class values and the share-weighted one differ
    by more than 0.1; the headline is the first."""
    frame = m.kclass_frame(800, seed=139)
    labels = frame["y"].tolist()
    rng = np.random.default_rng(10)
    codes = m.codes_of(labels, m.SORTED_REGIONS)
    values = rng.random((len(labels), 3))
    values[:, 0] += 0.4 * (codes == 0)
    values[:, 2] += 2.0 * (codes == 2)
    result = m.run(frame, families=[m.lookup_family("look", h.Log(), values)], **SAID)
    got = m.recompute(result)
    unweighted = m.macro_auc(got["codes"], got["proba"])
    weighted = m.weighted_auc(got["codes"], got["proba"])
    assert abs(unweighted - weighted) > 0.1, (unweighted, weighted)
    assert abs(result.headline["score"] - unweighted) <= 1e-12


def test_f37_the_probability_columns_are_in_class_order():
    """F37: on the signal table 'west' is told apart best (f2 about 2.5 for it alone). The
    column written for 'west', p_2, is higher on the west rows than on the others; 'west'
    has the highest class score; the class values read from the columns reversed differ
    from the reported ones."""
    frame = m.kclass_frame(1200, seed=140)
    result = m.run(frame, **SAID)
    got = m.recompute(result)
    is_west = got["codes"] == 2
    assert got["proba"][is_west, 2].mean() > got["proba"][~is_west, 2].mean() + 0.2
    scores = m.class_scores(result)
    assert max(scores, key=scores.get) == "west", scores
    reversed_values = m.class_aucs(got["codes"], got["proba"][:, ::-1])
    assert max(abs(a - b) for a, b in zip(reversed_values, got["values"])) > 0.1


def test_f38_a_class_under_the_floor_stops_on_the_command_line(tmp_path):
    """F38: six rows of 'west': exit 3, too_few_rows naming 'west', no profile.json; with
    the fault the class is dropped and the run finishes on the other two."""
    frame = m.kclass_frame(counts=(300, 150, 6), seed=141)
    proc, out = m.run_cli(tmp_path, frame, "y", "--no-time-order", "--no-entities")
    assert proc.returncode == 3, proc.stdout
    assert "too_few_rows" in proc.stderr and "'west'" in proc.stderr, proc.stderr
    assert not (out / "profile.json").exists()


def test_f40_rule_1_with_the_telltale_class_third_in_class_order():
    """F40: a number filled in only for 'south', the third of east, north, south, west:
    by hand the first two classes are both wholly missing, so comparing them alone finds
    nothing; comparing every class finds 'south' (0% missing) against the others (100%)."""
    frame = m.kclass_frame(1000, seed=142, regions=("north", "east", "south", "west"),
                           shares=(0.3, 0.3, 0.2, 0.2))
    rng = np.random.default_rng(142)
    y = frame["y"].to_numpy()
    frame["south_amount"] = np.where(y == "south", rng.uniform(1, 100, len(frame)), np.nan)
    missing = {c: float(np.isnan(frame["south_amount"][y == c]).mean())
               for c in ("east", "north", "south", "west")}
    assert missing["east"] == missing["north"] == 1.0 and missing["south"] == 0.0
    result = m.run(frame, **SAID)
    assert m.leaks(result).get("south_amount") == "missing_by_class", m.leaks(result)


def test_f41_a_class_missing_from_the_holdout_under_the_grouped_scheme_stops():
    """F41: every row of 'z' sits in one large unit that counts with 'a' (40 of its 52
    rows), a third of the rows of the units of 'a', kept in training because smaller units
    fill the quarter: the holdout holds no 'z' and the run stops with class_missing; with
    the fault 'z' is left out of the average in silence."""
    spec = [("big", ["a"] * 40 + ["z"] * 12)]
    spec += [(f"a{k:02d}", ["a"] * 3) for k in range(40)]
    spec += [(f"b{k:02d}", ["b"] * 3) for k in range(40)]
    frame = _units_table(spec, seed=143)
    err = m.raised(frame, time_col=False, group_col="who")
    assert err.code == "class_missing", f"{type(err).__name__}: {err}"
    assert "'z'" in str(err) and "holdout" in str(err).lower(), str(err)


def test_f42_the_predictions_hold_one_probability_for_each_class():
    """F42: four declared whole-number classes through the seam: the columns are
    row, y_true, p_0 to p_3, and each p_i is the model's column i on the holdout rows."""
    rng = np.random.default_rng(144)
    n = 500
    y = rng.choice([3, 1, 4, 2], size=n)
    frame = pd.DataFrame({"x1": rng.normal(size=n), "y": y})
    values = m.separating_values(y.tolist(), [1, 2, 3, 4], seed=11)
    result = m.run(frame, task="classification",
                   families=[m.lookup_family("look", h.Log(), values)], **SAID)
    assert list(result.predictions.columns) == ["row", "y_true", "p_0", "p_1", "p_2", "p_3"]
    rows, truth, proba = m.holdout_proba(result)
    assert np.array_equal(proba, values[rows])
    assert [int(v) for v in truth] == [int(y[r]) for r in rows]
    m.assert_headline_recomputed(result)
