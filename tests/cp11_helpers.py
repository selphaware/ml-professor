"""Shared helpers of the tenth pass (CP11): three or more classes (D85, D88). Builds on
`mlp_helpers`, `cp3_helpers`, `cp4_helpers` and `cp7_helpers`; holds no test.

As in `cp7_helpers`, nothing here makes a statement the call did not make (D63): the
run wrappers take `time_col` and `group_col` as keywords the caller must pass, and call
the application exactly as written.

The arithmetic here is the test's own: the ROC AUC of each class against the rest is
counted by average ranks written here, never taken from the application or from
scikit-learn.

Nothing here imports `predictable_professor` at module level: each test imports the application
inside its own body.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

import cp3_helpers as c
import cp7_helpers as s
import mlp_helpers as h

# Pinned values (contract sections 2, 4 and 6).
MIN_CLASS_ROWS = 10
SMALL_HOLDOUT = 50
METRIC = "roc_auc_ovr"
LEAK_SKILL = 0.98
STRONG_SKILL = 0.90
FAST_RESAMPLES = 200

# The classes of the signal table: sorted order east, north, west; by size north, east,
# west; by first appearance (rows 0, 1, 2 are planted) west, north, east. Three orders,
# each different (contract 8.3).
REGIONS = ("north", "east", "west")
SHARES = (0.6, 0.3, 0.1)
MEANS = {"north": (0.0, 0.0), "east": (1.2, 0.0), "west": (0.0, 2.5)}
FIRST_ROWS = ("west", "north", "east")
SORTED_REGIONS = ["east", "north", "west"]


# ------------------------------------------------------------------- arithmetic

def ranks_by_hand(values):
    """Average ranks 1..n: tied values share the mean of the ranks they span."""
    values = np.asarray(values, dtype=float)
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        shared = (start + 1 + stop + 1) / 2.0
        for position in range(start, stop + 1):
            ranks[order[position]] = shared
        start = stop + 1
    return ranks


def auc_one_against_rest(is_class, score):
    """ROC AUC of `score` for the rows where `is_class` is true against the others, by the
    Mann-Whitney sum of average ranks. None when either side is empty."""
    is_class = np.asarray(is_class, dtype=bool)
    n_pos = int(is_class.sum())
    n_neg = len(is_class) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = ranks_by_hand(score)
    return float((ranks[is_class].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def class_aucs(codes, proba):
    """Each class's ROC AUC against the rest, class code order: column i of `proba` read
    for code i."""
    codes = np.asarray(codes)
    proba = np.asarray(proba, dtype=float)
    return [auc_one_against_rest(codes == i, proba[:, i]) for i in range(proba.shape[1])]


def macro_auc(codes, proba):
    """The mean of the class values, each class counting equally (contract 4.2)."""
    values = class_aucs(codes, proba)
    assert all(v is not None for v in values), values
    return float(np.mean(values))


def weighted_auc(codes, proba):
    """The class values weighted by each class's share of the rows: the reading of F36."""
    codes = np.asarray(codes)
    values = class_aucs(codes, proba)
    shares = [float(np.mean(codes == i)) for i in range(len(values))]
    return float(sum(v * w for v, w in zip(values, shares)))


def skill_of(score):
    return 2.0 * float(score) - 1.0


def permutation_p_value(codes, proba, reading, n=1000, seed=0):
    """(1 + shuffles whose skill is at least the observed) / (1 + n), with the test's own
    generator: `reading(codes, proba)` is the score that is shuffled."""
    codes = np.asarray(codes)
    rng = np.random.default_rng(seed)
    observed = skill_of(reading(codes, proba))
    near = 1e-12 * max(1.0, abs(observed))
    hits = sum(skill_of(reading(rng.permutation(codes), proba)) >= observed - near
               for _ in range(n))
    return (1 + hits) / (1 + n)


def first_class_alone(codes, proba):
    """The ROC AUC of the first class against the rest alone: the reading of M81."""
    return auc_one_against_rest(np.asarray(codes) == 0, np.asarray(proba)[:, 0])


def codes_of(labels, classes):
    """Each label's position in `classes` (sorted class order). A class that `task.classes`
    writes as text (bytes, dates, intervals: D53) is found by the label's text."""
    position = {value: i for i, value in enumerate(classes)}

    def find(v):
        try:
            if v in position:
                return position[v]
        except TypeError:
            pass
        return position.get(str(v))

    labels = list(labels)
    found = [find(v) for v in labels]
    if all(f is not None for f in found):
        return np.array(found, dtype=int)
    # The text of a class is the implementation's own: then the labels' sorted order (by
    # value, or by text where values cannot be compared) is the class order (1.3).
    distinct = list(dict.fromkeys(labels))
    assert len(distinct) == len(classes), (distinct, classes)
    try:
        ranked = sorted(distinct)
    except TypeError:
        ranked = sorted(distinct, key=str)
    rank = {v: i for i, v in enumerate(ranked)}
    return np.array([rank[v] for v in labels], dtype=int)


# -------------------------------------------------------------- reading results

def proba_columns(k):
    return [f"p_{i}" for i in range(k)]


def holdout_proba(result):
    """(row positions, y_true labels, the (n, k) matrix of the p_i columns)."""
    k = len(result.to_dict()["task"]["classes"])
    pred = result.predictions
    return ([int(r) for r in pred["row"]], list(pred["y_true"]),
            pred[proba_columns(k)].to_numpy(dtype=float))


def recompute(result):
    """The class values and the headline recomputed from `result.predictions`."""
    classes = result.to_dict()["task"]["classes"]
    _, truth, proba = holdout_proba(result)
    codes = codes_of(truth, classes)
    values = class_aucs(codes, proba)
    return {"codes": codes, "proba": proba, "values": values,
            "score": float(np.mean(values)), "counts": np.bincount(codes, minlength=len(classes))}


def assert_headline_recomputed(result, tolerance=1e-12):
    """Contract 4.1 to 4.3 and 7.1, from the predictions alone."""
    doc = result.to_dict()
    head = doc["headline"]
    classes = doc["task"]["classes"]
    k = len(classes)
    assert k >= 3, classes
    assert list(result.predictions.columns) == ["row", "y_true", *proba_columns(k)]
    got = recompute(result)
    assert np.isfinite(got["proba"]).all()
    assert head["metric"] == METRIC and doc["cv"]["metric"] == METRIC
    assert [r["class"] for r in head["class_scores"]] == classes
    for i, record in enumerate(head["class_scores"]):
        assert set(record) == {"class", "n_holdout", "score", "skill"}, record
        assert record["n_holdout"] == int(got["counts"][i]), (record, got["counts"])
        assert abs(record["score"] - got["values"][i]) <= tolerance, (record, got["values"])
        assert abs(record["skill"] - skill_of(got["values"][i])) <= tolerance, record
    assert abs(head["score"] - got["score"]) <= tolerance, (head["score"], got["score"])
    assert abs(head["skill"] - skill_of(head["score"])) <= tolerance
    assert head["baseline"] == "chance" and head["baseline_score"] == 0.5
    return got


def class_scores(result):
    return {r["class"]: r["score"] for r in result.to_dict()["headline"]["class_scores"]}


def warning_records(result, code):
    return s.warning_records(result, code)


def column_of(result, name):
    return h.columns_of(result)[name]


def leaks(result):
    """Columns excluded as suspected leaks, with their rule."""
    return {r["name"]: r["leak_rule"] for r in h.records(result.columns)
            if r["reason"] == "suspected_leak"}


def fold_scored(result):
    return [bool(f["scored"]) for f in result.to_dict()["validation"]["folds"]]


# ------------------------------------------------------------------------ tables

def kclass_frame(n=600, seed=0, regions=REGIONS, shares=SHARES, means=None, n_noise=1,
                 counts=None, target="y", first_rows=FIRST_ROWS, scale=1.0):
    """A k-class table with known signal: `f1`, `f2` drawn around each class's means,
    `z1..` noise, a text column `colour` of three levels unrelated to the target.

    The class of each row is drawn with `shares`, or with exactly `counts` rows of each
    class in random order. Rows 0, 1, 2... are set to `first_rows` so that the order in
    which the classes first appear is pinned (west, north, east by default: neither the
    sorted order nor the order of size)."""
    rng = np.random.default_rng(seed)
    means = dict(MEANS if means is None else means)
    regions = list(regions)
    if counts is not None:
        labels = np.array([r for r, m in zip(regions, counts) for _ in range(m)], dtype=object)
        labels = labels[rng.permutation(len(labels))]
        n = len(labels)
    else:
        probs = np.asarray(shares, dtype=float)
        labels = rng.choice(np.array(regions, dtype=object), size=n, p=probs / probs.sum())
    if first_rows and counts is None:
        for i, label in enumerate(first_rows):
            labels[i] = label
    elif first_rows:
        for i, label in enumerate(first_rows):
            j = next(j for j in range(i, n) if labels[j] == label)
            labels[i], labels[j] = labels[j], labels[i]
    mu = np.array([means.get(v, (0.0, 0.0)) for v in labels], dtype=float) * scale
    frame = pd.DataFrame({"f1": rng.normal(mu[:, 0], 1.0), "f2": rng.normal(mu[:, 1], 1.0)})
    for i in range(n_noise):
        frame[f"z{i + 1}"] = rng.normal(size=n)
    frame["colour"] = rng.choice(np.array(["red", "green", "blue"], dtype=object), size=n)
    frame[target] = pd.Series(labels, dtype=object)
    return frame


def noise_kclass(n=800, seed=0, regions=("east", "north", "south", "west"), target="y"):
    """Four classes of equal shares drawn independently of every feature."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                          "c": rng.normal(size=n)})
    frame[target] = pd.Series(rng.choice(np.array(regions, dtype=object), size=n),
                              dtype=object)
    return frame


def kclass_entities(n_entities=150, seed=0, regions=("east", "north", "west"), sizes=(2, 7),
                    stray=0.15, target="y"):
    """Entities `who` of 2 to 6 rows; each entity has a class and most of its rows hold
    it (a share `stray` of rows hold another class); `f1` carries the row's class."""
    rng = np.random.default_rng(seed)
    regions = list(regions)
    who, labels = [], []
    for e in range(n_entities):
        own = regions[e % len(regions)]
        for _ in range(int(rng.integers(*sizes))):
            who.append(f"c{e:03d}")
            labels.append(own if rng.random() >= stray else regions[int(rng.integers(len(regions)))])
    n = len(who)
    position = np.array([regions.index(v) for v in labels], dtype=float)
    frame = pd.DataFrame({"who": who, "f1": rng.normal(size=n) + position,
                          "z1": rng.normal(size=n)})
    frame[target] = pd.Series(labels, dtype=object)
    order = rng.permutation(n)
    return frame.iloc[order].reset_index(drop=True)


def kclass_time(n=600, seed=0, regions=("east", "north", "west"), target="y"):
    """One row a day in column `date` (text, ISO 8601); classes drawn at random in every
    period; `f1` carries the class."""
    rng = np.random.default_rng(seed)
    regions = list(regions)
    labels = rng.choice(np.array(regions, dtype=object), size=n)
    position = np.array([regions.index(v) for v in labels], dtype=float)
    frame = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "f1": rng.normal(size=n) + 1.2 * position,
        "z1": rng.normal(size=n),
    })
    frame[target] = pd.Series(labels, dtype=object)
    return frame


def kclass_panel(n_times=80, per_time=5, seed=0, regions=("east", "north", "west"),
                 target="y"):
    """A panel: `per_time` entities `who` observed on each of `n_times` dates; each row's
    class is drawn at random, `f1` carries it."""
    rng = np.random.default_rng(seed)
    regions = list(regions)
    n = n_times * per_time
    labels = rng.choice(np.array(regions, dtype=object), size=n)
    position = np.array([regions.index(v) for v in labels], dtype=float)
    frame = pd.DataFrame({
        "date": np.repeat(pd.date_range("2020-01-01", periods=n_times, freq="D")
                          .strftime("%Y-%m-%d").to_numpy(), per_time),
        "who": np.tile([f"s{j}" for j in range(per_time)], n_times),
        "f1": rng.normal(size=n) + 1.2 * position,
    })
    frame[target] = pd.Series(labels, dtype=object)
    return frame


# ------------------------------------------------------------------ seam families

class KLookupEstimator(h._FakeEstimator):
    """Predicts the (rows, k) probabilities the test chose, looked up by source row; it
    records every call. `values` has one row per source row."""

    def __init__(self, *args, values=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.values = np.asarray(values, dtype=float)

    def fit(self, X, y):
        self.log.add(self, "fit", X, y)
        return self

    def predict_proba(self, X):
        self.log.add(self, "predict", X)
        return self.values[np.asarray(X.index, dtype=int)].copy()


class KWrapEstimator(h._FakeEstimator):
    """Records every call and delegates to a multinomial logistic regression; returns
    `width` columns (k by default): with fewer the last columns are left off, with more
    columns of zeros are added. A class code the fit did not hold has probability 0."""

    def __init__(self, *args, n_classes=3, width=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_classes = int(n_classes)
        self.width = self.n_classes if width is None else int(width)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression

        self.log.add(self, "fit", X, y)
        self.inner = LogisticRegression(max_iter=1000).fit(X.to_numpy(dtype=float),
                                                           np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        self.log.add(self, "predict", X)
        got = self.inner.predict_proba(X.to_numpy(dtype=float))
        full = np.zeros((len(X), max(self.width, self.n_classes)))
        for j, code in enumerate(self.inner.classes_):
            full[:, int(code)] = got[:, j]
        return full[:, :self.width].copy()


def lookup_family(name, log, values, grid=None):
    return h.family(name, log, KLookupEstimator, grid=grid, values=values)


def wrap_family(name, log, n_classes, width=None, grid=None):
    return h.family(name, log, KWrapEstimator, grid=grid, n_classes=n_classes, width=width)


def separating_values(labels, classes, seed=0, strength=1.0, noise_classes=()):
    """Probabilities that rank each class's rows above the others in its own column
    (with noise), one row per source row; a class in `noise_classes` gets a column of
    pure noise."""
    rng = np.random.default_rng(seed)
    codes = codes_of(labels, classes)
    k = len(classes)
    values = rng.random((len(codes), k))
    for i in range(k):
        if classes[i] in noise_classes:
            continue
        values[:, i] += strength * (codes == i)
    return values


# --------------------------------------------------------------------- running

def run(frame, target="y", *, time_col, group_col, families=None, steps=None, seed=0,
        **kw):
    """`profile()` exactly as called, fast and one core by default; both statements are
    the caller's."""
    return s.run(frame, target, families=families, steps=steps, seed=seed,
                 time_col=time_col, group_col=group_col, **kw)


def raised(frame, target="y", *, time_col, group_col, families=None, **kw):
    """The `ProfileError` of the call exactly as made."""
    args = dict(h.FAST)
    args.update(kw)
    return s.raised(frame, target, families=families, time_col=time_col,
                    group_col=group_col, **args)


def run_cli(tmp_path, frame, target="y", *flags, name="table"):
    """Write `frame` to CSV and run the command line exactly as given: fast profile, one
    core, seed 0, the output in `tmp_path/out_<name>`. Returns (process, out folder)."""
    tmp_path = Path(tmp_path)
    data = tmp_path / f"{name}.csv"
    frame.to_csv(data, index=False)
    out = tmp_path / f"out_{name}"
    proc = s.run_cli(["profile", "--data", data, "--target", target, "--out", out,
                      "--profile", "fast", "--n-jobs", "1", "--seed", "0", *flags])
    return proc, out


def summary_lines(stdout):
    return [line for line in stdout.splitlines()]


def per_class_line(stdout):
    """The `per class:` lines of a summary, and whether the first comes directly after the
    `headline:` line."""
    lines = summary_lines(stdout)
    found = [k for k, line in enumerate(lines) if line.startswith("per class:")]
    after = bool(found) and found[0] > 0 and lines[found[0] - 1].startswith("headline:")
    return [lines[k] for k in found], after


def lowest_and_highest(records):
    """The lowest and the highest class by score, the first in class order among equals."""
    scores = [r["score"] for r in records]
    return records[scores.index(min(scores))], records[scores.index(max(scores))]


def assert_property_three_per_class(holdout_rows, units, unit_class, where=""):
    """Property 3 of step 7 for the units of each class (contract 2.4). `units` holds
    each row's unit, `unit_class` maps a unit to its class."""
    held = {int(r) for r in holdout_rows}
    for label in sorted(set(unit_class.values()), key=str):
        rows = [r for r in range(len(units)) if unit_class[units[r]] == label]
        s.assert_property_three([r for r in held if unit_class[units[r]] == label],
                                {r: units[r] for r in rows},
                                where=f"{where}, class {label!r}")


def unit_classes(units, labels, classes):
    """Each unit's class: the class most of its rows hold, the last in class order among
    equals (contract 2.4). `classes` in sorted order."""
    counts = {}
    for u, v in zip(units, labels):
        counts.setdefault(u, [0] * len(classes))[classes.index(v)] += 1
    out = {}
    for u, row in counts.items():
        top = max(row)
        out[u] = classes[max(i for i, m in enumerate(row) if m == top)]
    return out


def numbers_in(text):
    return c.numbers_in(text)


def holds_number(text, value, within=0.0005):
    return any(abs(x - value) <= within for x in c.numbers_in(text))
