"""The lab of the tenth pass's measurements (CP11, D85, D88): tables, runs, records.

Imported by the part scripts (`a_excluded.py` to `e_headline.py`, `g_agreement.py`);
not run by itself except as a worker, which a part script starts:

    python -B lab11.py worker <app|ref> <part> <out.jsonl> --work <dir> [--seeds 30]

A worker imports one package and runs every table of one part on it, in-process
(`profile()`, fast profile, tool seed 0, `n_jobs=1`), one JSON line per run.

- `app`: `mlprofessor` at the repo root, found from this file's location.
- `ref`: the judge's reference, `verify/reference/mlprofessor`, copied to
  `<work>/ref/mlprofessor` and imported from there with `<work>/ref` first on
  `sys.path`, in a process that never imports the application.

Each record holds what the outputs say (task, rows, each column's role and leak
rule, warnings, the headline, class scores, folds scored, the interval) and what the
leak screen read for each column with three or more classes: its macro skill and the
class the better reader tells best from the rest with that class's skill. Those two
are not in the outputs when a column is kept without a warning, so the worker wraps
the screen's own function (application: `leakage.class_readings`; reference:
`core._screen_column_multi`) and records what it returns. Nothing in either package
is changed on disk.

The work folder is `--work`, else `MLPROF_LAB_WORK`, else `mlprof-lab-cp11` in the
system's temporary folder; the interpreter is the one running the script.

Seeds: data seed k is 1115 + 100 k (k = 0..29), as spec 10.1 uses. Each table is drawn
from `numpy.random.default_rng([tag, 1115 + 100 k])`; the tag names the builder (see
`TAGS`), so two builders at one data seed draw from different streams.
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CP11 = HERE.parent
REPO = CP11.parents[2]
PY = sys.executable
DEFAULT_WORK = Path(os.environ.get("MLPROF_LAB_WORK")
                    or Path(tempfile.gettempdir()) / "mlprof-lab-cp11")

BASE_SEED = 1115
TAGS = {"a_main": 11101, "a_levels": 11102, "b_flags": 11201, "c_signal": 11301,
        "c_distance": 11302, "c_noise": 11303, "d_rare": 11401, "e_easy": 11501,
        "e_binary": 11502}

SETUPS = {
    # sorted class order east, north, west: neither the order of size nor of appearance
    "3c": {"classes": ["east", "north", "west"], "shares": [0.3, 0.6, 0.1],
           "means": {"east": (1.2, 0.0), "north": (0.0, 0.0), "west": (0.0, 2.5)},
           "codes": {"north": 2, "east": 7, "west": 4}},
    "4c": {"classes": ["east", "north", "south", "west"], "shares": [0.25] * 4,
           "means": {"east": (1.2, 0.0), "north": (0.0, 0.0), "south": (-1.2, 0.0),
                     "west": (0.0, 2.5)},
           "codes": {"north": 2, "east": 7, "south": 9, "west": 4}},
}
ORDINAL = ["1st", "2nd", "last"]          # first, second and last class in class order


def data_seed(k):
    return BASE_SEED + 100 * k


def rng_for(builder, k, *extra):
    return np.random.default_rng([TAGS[builder], data_seed(k), *extra])


def base_columns(rng, y, setup):
    """The honest columns of `signal_multi`: f1, f2 tell the classes apart; seg, n1 to
    n3 and area are irrelevant."""
    n = len(y)
    means = SETUPS[setup]["means"]
    mu = np.array([means[c] for c in y])
    return {"f1": np.round(mu[:, 0] + rng.normal(size=n), 6),
            "f2": np.round(mu[:, 1] + rng.normal(size=n), 6),
            "seg": rng.choice(list("ABCD"), size=n),
            "n1": np.round(rng.normal(size=n), 6), "n2": np.round(rng.normal(size=n), 6),
            "n3": np.round(rng.normal(size=n), 6),
            "area": rng.choice(["k1", "k2", "k3", "k4"], size=n)}


def draw_classes(rng, setup, n):
    s = SETUPS[setup]
    return rng.choice(s["classes"], size=n, p=s["shares"])


def amounts(rng, n):
    """Distinct amounts, as `refund_amount`."""
    values = np.round(rng.uniform(20, 5000, size=n), 2)
    while len(np.unique(values)) < n:
        values = np.round(rng.uniform(20, 5000, size=n), 2)
    return values


def changed_copy(rng, y, setup, share):
    """The unordered code of the class with `share` of its cells (exactly, rounded)
    moved to another class's code."""
    s = SETUPS[setup]
    codes = np.array([s["codes"][c] for c in y], dtype=float)
    n_change = int(round(share * len(y)))
    rows = rng.choice(len(y), size=n_change, replace=False)
    for r in rows:
        others = [c for c in s["classes"] if c != y[r]]
        codes[r] = s["codes"][others[rng.integers(len(others))]]
    return codes.astype(int)


def filled_for(rng, y, cls, inside, outside):
    """A number filled in for `inside` of the rows of `cls` and `outside` of the others
    (exact counts, rounded), empty elsewhere."""
    values = amounts(rng, len(y))
    filled = np.zeros(len(y), dtype=bool)
    own = np.flatnonzero(y == cls)
    rest = np.flatnonzero(y != cls)
    filled[rng.choice(own, size=int(round(inside * len(own))), replace=False)] = True
    filled[rng.choice(rest, size=int(round(outside * len(rest))), replace=False)] = True
    return np.where(filled, values, np.nan)


# ----------------------------------------------------------------------------- tables
# Each builder returns (frame, target, keyword arguments of profile(), meta).

RANDOM = {"time_col": False, "group_col": False}


def a_main(k, setup, n=1000):
    """A (1), (2), (3), (5), (6), (7): every planted column in one table (the screen reads
    each column alone, so one table serves them all)."""
    rng = rng_for("a_main", k, 0 if setup == "3c" else 1)
    s = SETUPS[setup]
    y = draw_classes(rng, setup, n)
    cols = base_columns(rng, y, setup)
    cols["a_copy"] = np.array([s["classes"].index(c) for c in y])
    cols["a_code"] = np.array([s["codes"][c] for c in y])
    cols["a_text"] = np.array([f"{c}_label" for c in y])
    for pct in (1, 2, 5):
        cols[f"a_changed_{pct:02d}"] = changed_copy(rng, y, setup, pct / 100)
    meta = {}
    picks = [s["classes"][0], s["classes"][1], s["classes"][-1]]
    for ordinal, cls in zip(ORDINAL, picks):
        cols[f"a_only_{ordinal}"] = filled_for(rng, y, cls, 1.0, 0.0)
        meta[f"a_only_{ordinal}"] = cls
        for inside, outside in ((96, 4), (90, 10), (80, 20)):
            name = f"a_mostly_{ordinal}_{inside}"
            cols[name] = filled_for(rng, y, cls, inside / 100, outside / 100)
            meta[name] = cls
    frame = pd.DataFrame(cols)
    frame["region"] = y
    return frame, "region", dict(RANDOM), meta


def a_levels(k, setup, n, levels):
    """A (4): the class as a text code of `levels` levels, each level holding one class;
    each class gets levels in proportion to its share (at least one)."""
    rng = rng_for("a_levels", k, 0 if setup == "3c" else 1, levels)
    s = SETUPS[setup]
    y = draw_classes(rng, setup, n)
    cols = base_columns(rng, y, setup)
    per = [max(1, int(round(levels * sh))) for sh in s["shares"]]
    per[int(np.argmax(per))] += levels - sum(per)
    names = rng.permutation([f"L{i:03d}" for i in range(levels)])
    pools, at = {}, 0
    for cls, count in zip(s["classes"], per):
        pools[cls] = names[at:at + count]
        at += count
    cols[f"a_levels_{levels}"] = np.array([pools[c][rng.integers(len(pools[c]))] for c in y])
    frame = pd.DataFrame(cols)
    frame["region"] = y
    return frame, "region", dict(RANDOM), {"levels_per_class": dict(zip(s["classes"], per))}


def b_flags(k, timed=False, n=1000):
    """B: an exact 0/1 flag of each class, and each with 1%, 2%, 5% of its cells flipped.
    `timed`: one row a day for n consecutive days (as `late_class`), every class drawn
    the same way throughout; run under time order."""
    setup = "3c"
    rng = rng_for("b_flags", k)
    y = draw_classes(rng, setup, n)
    cols = base_columns(rng, y, setup)
    for cls in SETUPS[setup]["classes"]:
        flag = (y == cls).astype(int)
        cols[f"b_flag_{cls}"] = flag
        for pct in (1, 2, 5):
            flipped = flag.copy()
            rows = rng.choice(n, size=int(round(pct / 100 * n)), replace=False)
            flipped[rows] = 1 - flipped[rows]
            cols[f"b_flip{pct}_{cls}"] = flipped
    frame = pd.DataFrame(cols)
    frame["region"] = y
    kwargs = dict(RANDOM)
    if timed:
        days = pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
        frame.insert(0, "date", days)
        kwargs = {"time_col": "date", "group_col": False}
    return frame, "region", kwargs, {}


def c_signal(k, setup, n=1000):
    """C (1): honest features and noise only: the base columns, three more numbers, a
    whole number of 1 to 5 (read by its levels) and a text code of 100 levels."""
    rng = rng_for("c_signal", k, 0 if setup == "3c" else 1)
    y = draw_classes(rng, setup, n)
    cols = base_columns(rng, y, setup)
    for i in (4, 5, 6):
        cols[f"n{i}"] = np.round(rng.normal(size=n), 6)
    cols["int_noise"] = rng.integers(1, 6, size=n)
    cols["code_noise"] = np.array([f"c{v:03d}" for v in rng.integers(0, 100, size=n)])
    frame = pd.DataFrame(cols)
    frame["region"] = y
    return frame, "region", dict(RANDOM), {}


DISTANCES = (2.5, 3, 4, 5, 6, 8)


def dist_name(cls, d):
    return f"sep_{cls}_{str(d).replace('.', '')}"


def c_distance(k, n=1000):
    """C (2): for each class (west 10%, east 30%, north 60%) and each distance d, an
    honest column in which that class is N(d, 1) and every other class N(0, 1)."""
    setup = "3c"
    rng = rng_for("c_distance", k)
    y = draw_classes(rng, setup, n)
    cols = base_columns(rng, y, setup)
    meta = {}
    for cls in ("west", "east", "north"):
        for d in DISTANCES:
            name = dist_name(cls, d)
            cols[name] = np.round(np.where(y == cls, d, 0.0) + rng.normal(size=n), 6)
            meta[name] = [cls, d]
    frame = pd.DataFrame(cols)
    frame["region"] = y
    return frame, "region", dict(RANDOM), meta


def c_noise(k, n=1500, columns=300):
    """C (3), E (1): as the gate's `noise_multi`: 300 noise columns, four classes drawn
    with equal shares independently of every column."""
    rng = rng_for("c_noise", k)
    frame = pd.DataFrame(np.round(rng.normal(size=(n, columns)), 6),
                         columns=[f"n{i + 1:03d}" for i in range(columns)])
    frame["region"] = rng.choice(["east", "north", "south", "west"], size=n)
    return frame, "region", dict(RANDOM), {}


RARE_ROWS = (10, 12, 15, 20, 30, 50, 100)


def d_rare(k, m, scheme, n=1000):
    """D: three classes on n rows, `west` with exactly m rows (or 'bal': each row one
    of three classes with equal chance), the others north and east 2 to 1. f1, f2 as in
    `signal_multi`, n1 and seg irrelevant.

    random: rows in drawn order. time: one row a day, the west rows at days drawn
    uniformly at random (spread evenly in expectation, present from first to last).
    grouped: entities of five rows, each entity one class; west's m rows are split
    into ceil(m / 5) entities as equal as can be, the other rows into entities of five
    (one smaller remainder), about 200 entities in all.
    """
    rng = rng_for("d_rare", k, 0 if m == "bal" else m)
    if m == "bal":
        y = rng.choice(["east", "north", "west"], size=n)
    else:
        y = np.where(rng.random(n) < 2 / 3, "north", "east").astype(object)
        y[rng.choice(n, size=m, replace=False)] = "west"
        y = y.astype(str)
    group = None
    if scheme == "grouped":
        if m == "bal":
            raise ValueError("no balanced grouped table")
        units = int(math.ceil(m / 5))
        sizes = [m // units + (1 if i < m % units else 0) for i in range(units)]
        rest = n - m
        other_sizes = [5] * (rest // 5) + ([rest % 5] if rest % 5 else [])
        labels, group = [], []
        for i, size in enumerate(sizes):
            labels += ["west"] * size
            group += [f"w{i:03d}"] * size
        for i, size in enumerate(other_sizes):
            cls = "north" if rng.random() < 2 / 3 else "east"
            labels += [cls] * size
            group += [f"u{i:03d}"] * size
        order = rng.permutation(n)
        y = np.array(labels)[order]
        group = np.array(group)[order]
    mu = np.array([SETUPS["3c"]["means"][c] for c in y])
    frame = pd.DataFrame({"f1": np.round(mu[:, 0] + rng.normal(size=n), 6),
                          "f2": np.round(mu[:, 1] + rng.normal(size=n), 6),
                          "n1": np.round(rng.normal(size=n), 6),
                          "seg": rng.choice(list("ABCD"), size=n)})
    kwargs = dict(RANDOM)
    if scheme == "time":
        frame.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq="D")
                     .strftime("%Y-%m-%d"))
        kwargs = {"time_col": "date", "group_col": False}
    elif scheme == "grouped":
        frame.insert(0, "customer", group)
        kwargs = {"time_col": False, "group_col": "customer"}
    frame["region"] = y
    return frame, "region", kwargs, {"m": m, "scheme": scheme,
                                     "west_rows": int(np.sum(y == "west"))}


def e_easy(k, easy, n=1000):
    """E (2): three classes (east 30%, north 60%, west 10%); `e1` puts the `easy` class
    at N(3, 1) and the other two at N(0, 1), so those two cannot be told apart; n1 to n3
    are noise."""
    rng = rng_for("e_easy", k, 0 if easy == "west" else 1)
    y = draw_classes(rng, "3c", n)
    frame = pd.DataFrame({"e1": np.round(np.where(y == easy, 3.0, 0.0) + rng.normal(size=n), 6),
                          "n1": np.round(rng.normal(size=n), 6),
                          "n2": np.round(rng.normal(size=n), 6),
                          "n3": np.round(rng.normal(size=n), 6)})
    frame["region"] = y
    return frame, "region", dict(RANDOM), {"easy": easy}


def e_binary(k, n=1000):
    """E (3): two classes, yes 30%, told apart by f1 (yes at N(1, 1)); n1, n2 noise."""
    rng = rng_for("e_binary", k)
    y = np.where(rng.random(n) < 0.3, "yes", "no")
    frame = pd.DataFrame({"f1": np.round((y == "yes") + rng.normal(size=n), 6),
                          "n1": np.round(rng.normal(size=n), 6),
                          "n2": np.round(rng.normal(size=n), 6)})
    frame["outcome"] = y
    return frame, "outcome", dict(RANDOM), {}


def jobs(part, seeds):
    """(table id, k, builder, args) of every run of a part."""
    out = []
    for k in range(seeds):
        if part == "a":
            for setup in ("3c", "4c"):
                out.append((f"a_main_{setup}", k, "a_main", (setup,)))
                out.append((f"a_levels40_{setup}", k, "a_levels", (setup, 400, 40)))
                out.append((f"a_levels150_{setup}", k, "a_levels", (setup, 1200, 150)))
        elif part == "b":
            out.append(("b_flags_random", k, "b_flags", (False,)))
            out.append(("b_flags_time", k, "b_flags", (True,)))
        elif part == "c":
            out.append(("c_signal_3c", k, "c_signal", ("3c",)))
            out.append(("c_signal_4c", k, "c_signal", ("4c",)))
            out.append(("c_distance", k, "c_distance", ()))
            out.append(("c_noise", k, "c_noise", ()))
        elif part == "d":
            out.append(("d_bal_random", k, "d_rare", ("bal", "random")))
            for m in RARE_ROWS:
                for scheme in ("random", "time", "grouped"):
                    out.append((f"d_{m:03d}_{scheme}", k, "d_rare", (m, scheme)))
        elif part == "e":
            out.append(("e_easy_west", k, "e_easy", ("west",)))
            out.append(("e_easy_north", k, "e_easy", ("north",)))
            out.append(("e_binary", k, "e_binary", ()))
        else:
            raise ValueError(part)
    return out


BUILDERS = {"a_main": a_main, "a_levels": a_levels, "b_flags": b_flags,
            "c_signal": c_signal, "c_distance": c_distance, "c_noise": c_noise,
            "d_rare": d_rare, "e_easy": e_easy, "e_binary": e_binary}


# ----------------------------------------------------------------------------- worker

def place_reference(work):
    """Copy the reference into <work>/ref/mlprofessor (fresh each time)."""
    target = Path(work) / "ref" / "mlprofessor"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(REPO / "verify" / "reference" / "mlprofessor", target,
                    ignore=shutil.ignore_patterns("__pycache__"))
    return target


def _import(pkg, work):
    if pkg == "app":
        sys.path.insert(0, str(REPO))
    else:
        sys.path.insert(0, str(Path(work) / "ref"))
    import mlprofessor
    where = Path(mlprofessor.__file__).resolve().parent
    expected = (REPO / "mlprofessor") if pkg == "app" else (Path(work) / "ref" / "mlprofessor")
    if where != expected.resolve():
        raise SystemExit(f"{pkg}: imported {where}, expected {expected}")
    return mlprofessor


SCREEN = {}


def _hook(pkg, mlp):
    """Record, for each column the screen reads with three or more classes, its macro
    skill and the best-told class (code, skill) of the better reader."""
    if pkg == "app":
        from mlprofessor import leakage
        original = leakage.class_readings

        def wrapped(*args, **kwargs):
            skill, by_class = original(*args, **kwargs)
            name = sys._getframe(1).f_locals["record"]["name"]
            top = int(np.argmax(by_class))
            SCREEN[name] = [float(skill), top, float(by_class[top]),
                            [float(v) for v in by_class]]
            return skill, by_class
        leakage.class_readings = wrapped
    else:
        from mlprofessor import core
        original = core._screen_column_multi

        def wrapped(*args, **kwargs):
            alone, told, one = original(*args, **kwargs)
            name = sys._getframe(1).f_locals["name"]
            SCREEN[name] = [None if alone is None else float(alone),
                            None if one is None else int(one[0]),
                            None if one is None else float(one[1]), None]
            return alone, told, one
        core._screen_column_multi = wrapped


def _extra(mlp, doc, result, builder):
    """E (2) and E (3): numbers computed from `predictions` with the package's own
    step functions."""
    import importlib
    stages = importlib.import_module("mlprofessor.stages")
    pred = result.predictions
    classes = doc["task"]["classes"]
    code = {str(c): i for i, c in enumerate(classes)}
    y = np.array([code[str(v)] for v in pred["y_true"]])
    if builder == "e_binary":
        p = pred["y_pred"].to_numpy(dtype=float)
        proba = np.column_stack([1 - p, p])
        return {"ovr": float(stages.roc_auc_ovr(y, proba)),
                "class_values": [float(v) for v in stages.class_roc_auc(y, proba)],
                "binary_auc": float(stages.roc_auc(y, p))}
    proba = pred[[f"p_{i}" for i in range(len(classes))]].to_numpy(dtype=float)
    values = [float(v) for v in stages.class_roc_auc(y, proba)]
    counts = np.bincount(y, minlength=len(classes))
    pairs = {}
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            rows = (y == i) | (y == j)
            # class i against class j alone, on their rows, by p_i (ties share ranks)
            pairs[f"{classes[i]}|{classes[j]}"] = float(stages.roc_auc(
                (y[rows] == i).astype(int), proba[rows, i]))
    return {"class_values": values, "macro": float(np.mean(values)),
            "weighted": float(np.dot(values, counts) / counts.sum()),
            "counts": counts.tolist(), "pairs": pairs}


def record(mlp, frame, target, kwargs, builder):
    SCREEN.clear()
    start = time.perf_counter()
    out = {"err": None}
    try:
        result = mlp.profile(frame, target, profile="fast", seed=0, n_jobs=1, **kwargs)
    except Exception as exc:                      # a named error is an outcome
        code = getattr(exc, "code", None)
        if code is None:
            raise
        out["err"] = [code, str(exc)]
        out["secs"] = round(time.perf_counter() - start, 2)
        out["screen"] = dict(SCREEN)
        return out
    doc = result.to_dict()
    h = doc["headline"]
    out.update(
        secs=round(time.perf_counter() - start, 2),
        task=[doc["task"]["type"], doc["task"]["decided_by"], doc["task"]["n_distinct"],
              [str(c) for c in doc["task"]["classes"]], doc["task"]["positive_class"]],
        rows={r["item"]: r["count"] for r in doc["rows"]},
        cols={c["name"]: [c["role"], c["reason"], c["leak_rule"]] for c in doc["columns"]},
        warn=[[w["code"], w["column"], w["message"]] for w in doc["warnings"]],
        head={key: h.get(key) for key in (
            "metric", "score", "skill", "model", "interval_method", "interval_low",
            "interval_high", "skill_low", "skill_high", "n_resamples", "n_resamples_used",
            "n_resamples_skill_used", "interval_reason", "p_value", "p_value_reason")},
        class_scores=h.get("class_scores"),
        scheme=doc["validation"]["scheme"],
        folds=[bool(f["scored"]) for f in doc["validation"]["folds"]],
        screen=dict(SCREEN))
    if builder in ("e_easy", "e_binary"):
        out["extra"] = _extra(mlp, doc, result, builder)
    return out


def worker(pkg, part, out_path, work, seeds):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mlp = _import(pkg, work)
    _hook(pkg, mlp)
    done = set()
    if Path(out_path).is_file():                  # resumable
        for line in Path(out_path).read_text().splitlines():
            r = json.loads(line)
            done.add((r["table"], r["k"]))
    with open(out_path, "a") as fh:
        for table, k, builder, args in jobs(part, seeds):
            if (table, k) in done:
                continue
            frame, target, kwargs, meta = BUILDERS[builder](k, *args)
            rec = {"pkg": pkg, "part": part, "table": table, "k": k, "seed": data_seed(k),
                   "builder": builder, "args": list(args), "meta": meta}
            rec.update(record(mlp, frame, target, kwargs, builder))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()


# ----------------------------------------------------------------------------- driver

def run_part(part, work=DEFAULT_WORK, seeds=30, fresh=False):
    """Run one part on both packages, two processes at once; returns {pkg: [records]}."""
    import subprocess
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    place_reference(work)
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    procs, paths = {}, {}
    for pkg in ("app", "ref"):
        paths[pkg] = work / f"{part}_{pkg}.jsonl"
        if fresh and paths[pkg].exists():
            paths[pkg].unlink()
        procs[pkg] = subprocess.Popen(
            [PY, "-B", str(HERE / "lab11.py"), "worker", pkg, part, str(paths[pkg]),
             "--work", str(work), "--seeds", str(seeds)], env=env, cwd=str(work))
    for pkg, proc in procs.items():
        if proc.wait() != 0:
            raise SystemExit(f"worker {pkg} of part {part} failed")
    return {pkg: load(path) for pkg, path in paths.items()}


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def parse_args(argv, doc):
    import argparse
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument("--work", default=str(DEFAULT_WORK))
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--per-seed", default=None,
                   help="folder for the per-seed TSV (default <work>/per_seed)")
    p.add_argument("--fresh", action="store_true", help="discard earlier runs of the part")
    a = p.parse_args(argv)
    a.per_seed = Path(a.per_seed or Path(a.work) / "per_seed")
    a.per_seed.mkdir(parents=True, exist_ok=True)
    return a


# ----------------------------------------------------------------------------- reading

def fmt(x, digits=3):
    return "-" if x is None else f"{x:+.{digits}f}"


def span(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{min(values):+.{digits}f} to {max(values):+.{digits}f}"


def warnings_of(rec, column):
    return [w for w in rec.get("warn") or [] if w[1] == column]


def outcome(rec, column):
    """'excluded:<rule>', 'warned:<form>' or 'kept', or the run's error."""
    if rec["err"]:
        return "error:" + rec["err"][0]
    role, reason, rule = rec["cols"][column]
    if role == "excluded":
        return f"excluded:{rule or reason}"
    found = [w for w in warnings_of(rec, column) if w[0] == "strong_single_column"]
    if found:
        msg = found[0][2]
        return "warned:class" if " tells class " in msg else "warned:rule3"
    other = warnings_of(rec, column)
    if other:
        return "warned:" + ",".join(sorted({w[0] for w in other}))
    return "kept" if role == "feature" else role


def warned_class(rec, column):
    """The class a class-reading warning names, or None."""
    for code, col, msg in rec.get("warn") or []:
        if col == column and code == "strong_single_column" and " tells class " in msg:
            return msg.split(" tells class ", 1)[1].split(" from the rest", 1)[0].strip("'")
    return None


def write_tsv(path, header, rows):
    with open(path, "w") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join("" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v))
                               for v in row) + "\n")


class Tee:
    """Print and keep the text, so a script can also write its report."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(text)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "worker":
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("pkg", choices=["app", "ref"])
        p.add_argument("part")
        p.add_argument("out")
        p.add_argument("--work", default=str(DEFAULT_WORK))
        p.add_argument("--seeds", type=int, default=30)
        a = p.parse_args()
        worker(a.pkg, a.part, a.out, a.work, a.seeds)
    else:
        print(__doc__)


# ----------------------------------------------------------------------------- reports

def by_table(records):
    out = {}
    for r in records:
        out.setdefault(r["table"], []).append(r)
    for rows in out.values():
        rows.sort(key=lambda r: r["k"])
    return out


def column_summary(rows, column):
    """Over the runs of one table: counts of each outcome, the macro skill and the top
    class skill ranges, and the classes a class-reading warning named."""
    counts, macro, top, named = {}, [], [], {}
    for r in rows:
        o = outcome(r, column)
        counts[o] = counts.get(o, 0) + 1
        s = (r.get("screen") or {}).get(column)
        if s:
            macro.append(s[0])
            top.append(s[2])
        c = warned_class(r, column)
        if c:
            named[c] = named.get(c, 0) + 1
    excluded = sum(v for o, v in counts.items() if o.startswith("excluded"))
    warned = sum(v for o, v in counts.items() if o.startswith("warned"))
    return {"n": len(rows), "counts": counts, "excluded": excluded, "warned": warned,
            "macro": macro, "top": top, "named": named}


def counts_text(counts):
    return ", ".join(f"{o} {v}" for o, v in sorted(counts.items()))


def per_seed_rows(records, columns_of):
    """One line per (package, table, seed, planted column)."""
    rows = []
    for r in sorted(records, key=lambda r: (r["pkg"], r["table"], r["k"])):
        for col in columns_of(r):
            s = (r.get("screen") or {}).get(col) or [None, None, None, None]
            classes = (r.get("task") or [None, None, None, None])[3]
            top = None if s[1] is None or classes is None else classes[s[1]]
            rows.append([r["pkg"], r["table"], r["k"], r["seed"], col, outcome(r, col),
                         s[0], top, s[2], warned_class(r, col)])
    return rows


PER_SEED_HEADER = ["pkg", "table", "k", "data_seed", "column", "outcome", "macro_skill",
                   "best_told_class", "class_skill", "class_named_by_warning"]
