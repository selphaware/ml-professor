"""T81: the interval, the p-value and the statement of what the headline rests on, with
three or more classes (CP11 contract section 6; D88).

Guards: M74 (a resample that lacks a class is left out), M81 (the p-value reads every
class). Which resamples and which shuffles are drawn is open (spec 11): a count is
compared with the test's own arithmetic only where the table makes the answer certain
but for a chance computed here.
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}


def test_the_interval_is_of_the_macro_score_and_its_skill():
    """6.1: rows resampled; the score inside its interval; the skill interval is the
    score interval read as skill; no interval for a class."""
    result = m.run(m.kclass_frame(600, seed=91), **SAID)
    head = result.headline
    assert head["interval_method"] == "bootstrap_rows"
    assert head["n_resamples"] == m.FAST_RESAMPLES
    assert head["n_resamples_used"] == m.FAST_RESAMPLES
    assert head["interval_low"] <= head["score"] <= head["interval_high"]
    assert abs(head["skill_low"] - m.skill_of(head["interval_low"])) <= 1e-12
    assert abs(head["skill_high"] - m.skill_of(head["interval_high"])) <= 1e-12
    for record in head["class_scores"]:
        assert set(record) == {"class", "n_holdout", "score", "skill"}


def _p_lacks_a_class(counts):
    """The chance that a bootstrap of the rows (as many draws as rows) lacks some class,
    by inclusion and exclusion over the classes."""
    n = sum(counts)
    k = len(counts)
    total = 0.0
    for mask in range(1, 2 ** k):
        chosen = [counts[i] for i in range(k) if mask >> i & 1]
        sign = (-1) ** (len(chosen) + 1)
        total += sign * (1 - sum(chosen) / n) ** n
    return total


def test_m74_a_resample_that_lacks_a_class_is_left_out():
    """M74: a resample of the holdout that lacks a class is left out of the interval, not
    scored over the classes it holds (6.1).

    'west' has 10 rows of 240, so 2 or 3 of the 60 holdout rows. The chance that one
    resample lacks it is computed here (about 0.05 or more), so the chance that none of
    200 does is under 1e-3: `n_resamples_used` is below 200. With the fault every
    resample is scored and `n_resamples_used` is 200.
    """
    frame = m.kclass_frame(counts=(150, 80, 10), seed=92)
    result = m.run(frame, **SAID)
    counts = m.recompute(result)["counts"].tolist()
    assert sum(counts) == 60 and counts[2] in (2, 3), counts
    p_lack = _p_lacks_a_class(counts)
    assert (1 - p_lack) ** m.FAST_RESAMPLES < 1e-3, p_lack
    head = result.headline
    assert head["interval_method"] == "bootstrap_rows"
    assert m.FAST_RESAMPLES / 2 <= head["n_resamples_used"] < m.FAST_RESAMPLES, head
    assert head["interval_reason"] is None


def test_with_fewer_than_half_left_no_interval_and_the_reason_says_a_class_lacked():
    """6.1: the half rule unchanged; the reason says the others lacked a class. Time
    order: 'west' has one holdout row, on the last day, which a block of the bootstrap
    reaches less often than one resample in two."""
    n = 400
    rng = np.random.default_rng(3)
    y = np.where(rng.random(n) < 0.5, "east", "north").astype(object)
    y[[15, 60, 80, 130, 170, 200, 230, 260, 290, 399]] = "west"
    frame = pd.DataFrame({
        "date": pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "f1": rng.normal(size=n) + (y == "north"), "y": y})
    result = m.run(frame, time_col="date", group_col=False)
    head = result.headline
    assert m.recompute(result)["counts"].tolist()[2] == 1
    assert head["interval_method"] is None and head["interval_low"] is None
    assert head["n_resamples_used"] < head["n_resamples"] / 2
    assert "lacked a class" in head["interval_reason"], head["interval_reason"]
    assert head["p_value"] is None
    assert s.messages(result, "no_interval"), h.warnings_of(result)


# ------------------------------------------------------------------ p-value

def test_on_a_clear_signal_the_p_value_is_one_over_one_plus_the_shuffles():
    """6.2: no shuffle of the holdout targets reaches a skill of about 0.7."""
    result = m.run(m.kclass_frame(1200, seed=93), **SAID)
    head = result.headline
    assert head["skill"] > 0.5
    assert head["n_permutations"] == m.FAST_RESAMPLES
    assert head["p_value"] == 1 / (1 + head["n_permutations"])


def test_on_noise_the_p_value_is_near_the_tests_own():
    """6.2: four classes of noise: the p-value is the share of shuffles of the macro
    score that reach the observed skill; the test's own 2,000 shuffles agree within 0.06."""
    result = m.run(m.noise_kclass(800, seed=94), **SAID)
    got = m.recompute(result)
    mine = m.permutation_p_value(got["codes"], got["proba"], m.macro_auc, n=2000, seed=1)
    assert abs(result.headline["p_value"] - mine) <= 0.06, (result.headline["p_value"], mine)


def _first_class_is_noise(n=900, seed=81):
    """Three classes: f1 is about +2 for 'c1', about -2 for 'c2', and +2 or -2 at random
    for 'c0', the first class: c0 cannot be told from the rest, the others can."""
    rng = np.random.default_rng(seed)
    y = rng.choice(np.array(["c0", "c1", "c2"], dtype=object), size=n)
    sign = np.where(y == "c1", 1.0, np.where(y == "c2", -1.0, rng.choice([-1.0, 1.0], n)))
    return pd.DataFrame({"f1": 2 * sign + rng.normal(size=n), "z1": rng.normal(size=n),
                         "y": y})


def test_m81_the_p_value_reads_every_class():
    """M81: the p-value shuffles the holdout targets and recomputes the macro score of the
    fixed probabilities (6.2), not the first class against the rest alone.

    By hand on the run's own probabilities: the macro score is reached by no shuffle (p at
    most 0.01), the first class's score alone by many (p above 0.1). With the fault the
    reported p-value is the second.
    """
    result = m.run(_first_class_is_noise(), **SAID)
    got = m.recompute(result)
    first_alone = m.permutation_p_value(got["codes"], got["proba"], m.first_class_alone,
                                        n=1000, seed=2)
    macro = m.permutation_p_value(got["codes"], got["proba"], m.macro_auc, n=1000, seed=3)
    assert first_alone > 0.1 and macro <= 0.01, (first_alone, macro)
    head = result.headline
    assert head["p_value"] == 1 / (1 + head["n_permutations"]), head["p_value"]


# ----------------------------------------------------- the statement (6.3, 6.4)

def test_the_statement_is_on_the_macro_score():
    """6.3: each feature's shuffled skill is 2 x its shuffled score - 1, its fall the
    headline skill less that; the floor the larger of 0.05 and the half-width of the
    skill interval; the list the features whose fall reaches it."""
    result = m.run(m.kclass_frame(900, seed=95), **SAID)
    head = result.headline
    half = (head["skill_high"] - head["skill_low"]) / 2
    assert abs(head["rests_on_floor"] - max(0.05, half)) <= 1e-12
    falls = {}
    for record in h.records(result.columns):
        if record["role"] != "feature":
            continue
        assert abs(record["shuffled_skill"] - m.skill_of(record["shuffled_score"])) <= 1e-12
        assert abs(record["skill_fall"] - (head["skill"] - record["shuffled_skill"])) <= 1e-12
        falls[record["name"]] = record["skill_fall"]
    listed = [entry["column"] for entry in head["rests_on"]]
    want = sorted((n for n, f in falls.items() if f >= head["rests_on_floor"]),
                  key=lambda n: -falls[n])[:5]
    assert listed == want and "f2" in listed, (listed, falls)


def test_a_model_that_ignores_its_features_has_no_fall():
    """6.3, through the seam: probabilities that do not depend on the features: every
    shuffled score is the headline score, every fall 0, the list empty."""
    frame = m.kclass_frame(600, seed=96)
    values = m.separating_values(frame["y"].tolist(), m.SORTED_REGIONS, seed=4)
    result = m.run(frame, families=[m.lookup_family("look", h.Log(), values)], **SAID)
    head = result.headline
    for record in h.records(result.columns):
        if record["role"] == "feature":
            assert record["shuffled_score"] == head["score"], record
            assert record["skill_fall"] == 0.0, record
    assert head["rests_on"] == []


def test_a_near_perfect_headline_is_named_in_every_task():
    """6.3: a headline skill of 0.98 or more carries one near_perfect_headline warning.
    Two columns give the class only together (`pair_a` = the class code plus noise,
    `pair_b` the noise)."""
    frame = m.kclass_frame(600, seed=97)
    rng = np.random.default_rng(97)
    noise = rng.normal(size=len(frame))
    frame["pair_a"] = m.codes_of(frame["y"].tolist(), m.SORTED_REGIONS) + noise
    frame["pair_b"] = noise
    result = m.run(frame, **SAID)
    assert result.headline["skill"] >= 0.98
    found = s.warning_records(result, "near_perfect_headline")
    assert len(found) == 1 and found[0]["column"] is None, found
    assert m.leaks(result) == {}


def test_no_largest_row_and_no_extreme_value_for_a_classification():
    """6.4: the largest-row keys are null; no extreme_value names the target."""
    frame = m.kclass_frame(600, seed=98)
    result = m.run(frame, **SAID)
    doc = result.to_dict()
    for key in ("largest_row_share", "largest_row", "baseline_largest_row_share",
                "baseline_largest_row"):
        assert doc["headline"][key] is None and doc["cv"][key] is None, key
    assert all(r["largest_row_share"] is None for r in doc["models"])
    assert not [w for w in doc["warnings"] if w["code"] == "extreme_value" and w["column"] == "y"]


def test_under_time_order_no_p_value_and_a_block_interval():
    result = m.run(m.kclass_time(900, seed=99), time_col="date", group_col=False)
    head = result.headline
    assert head["interval_method"] == "bootstrap_blocks"
    assert head["p_value"] is None and head["p_value_reason"]
    m.assert_headline_recomputed(result)
