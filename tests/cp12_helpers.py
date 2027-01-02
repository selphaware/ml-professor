"""Shared helpers of the eleventh pass (CP12): a caller's override of column roles (D90).
Builds on `mlp_helpers`, `cp3_helpers`, `cp5_helpers`, `cp7_helpers` and `cp8_helpers`;
holds no test.

As in `cp7_helpers` and `cp11_helpers`, nothing here adds anything to a call: `run`,
`raised` and `run_cli` call the application exactly as written, so a test passes
`time_col`, `group_col` and `roles` itself (D63). `roles` is passed only when a test
passes it.

The contract of the pass is `docs/change-prompts/CP12-role-override.md`; the section
numbers below are its sections.

Nothing here imports `predictable_professor` at module level: each test imports the application
inside its own body.
"""
import datetime as _dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cp3_helpers as c
import cp7_helpers as s
import cp8_helpers as e
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}

# Names fixed by the pass (contract section 7).
FEATURE = "feature"
EXCLUDED = "excluded"
BY_CALLER = "excluded_by_caller"
REFUSED = "role_override_refused"
ROLE_OVERRIDDEN = "role_overridden"
LEAK_OVERRIDDEN = "leak_screen_overridden"
SUSPECTED = "suspected_leak"
STRONG = "strong_single_column"
DATE_UNDECLARED = "date_column_undeclared"

# The signature of contract section 2, in order, with its defaults.
SIGNATURE = [
    ("data", None), ("target", None), ("task", "auto"), ("time_col", None), ("gap", 0),
    ("profile", "full"), ("seed", 0), ("out_dir", None), ("n_jobs", -1),
    ("duplicates", "error"), ("group_col", None), ("roles", None),
]

# The record keys that step 5 decides, and so that `stages.column_roles` and `profile()`
# agree on (spec 2.7; contract section 6).
STEP5_KEYS = ("name", "position", "dtype", "role", "kind", "reason", "n_missing",
              "n_coerced", "n_infinite")

# The parts of a record that stay as they would have been as a feature when the caller
# excludes it (contract section 3).
KEPT_AS_FEATURE = ("name", "position", "dtype", "kind", "n_missing", "n_coerced",
                   "n_infinite")
NULL_WHEN_EXCLUDED = ("leak_rule", "shuffled_score", "shuffled_skill", "skill_fall")


# ------------------------------------------------------------------ running

def run(frame, target="y", *, time_col, group_col, families=None, steps=None, seed=0,
        **kw):
    """`profile()` exactly as called (fast profile, one core by default); both statements
    and `roles` are the caller's."""
    return s.run(frame, target, families=families, steps=steps, seed=seed,
                 time_col=time_col, group_col=group_col, **kw)


def raised(frame, target="y", families=None, steps=None, **kw):
    """The `ProfileError` of the call exactly as made: no statement added, no second call."""
    return s.raised(frame, target, families=families, steps=steps, **kw)


def raised_any(call):
    """The exception `call()` raises, whatever its class; fails if it returns."""
    try:
        got = call()
    except Exception as exc:  # noqa: BLE001 - the test reads the class itself
        return exc
    raise AssertionError(f"no error was raised; the call returned {type(got).__name__}")


def run_cli(tmp_path, frame, target="y", *flags, name="table", fast=True):
    """Write `frame` to CSV and run the command line exactly as given (fast profile, one
    core, seed 0, the output in `tmp_path/out_<name>`). Returns (process, out folder,
    the CSV's path)."""
    tmp_path = Path(tmp_path)
    data = tmp_path / f"{name}.csv"
    frame.to_csv(data, index=False)
    out = tmp_path / f"out_{name}"
    common = ["--profile", "fast", "--n-jobs", "1", "--seed", "0"] if fast else []
    proc = s.run_cli(["profile", "--data", data, "--target", target, "--out", out,
                      *common, *flags])
    return proc, out, data


def error_line(proc):
    """The one line of standard error of a named error: `(code, message)`."""
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, proc.stderr
    assert lines[0].startswith("error: "), proc.stderr
    code, _, message = lines[0][len("error: "):].partition(": ")
    return code, message


def roles_flags(pairs):
    out = []
    for column, role in pairs:
        out.extend(["--role", f"{column}={role}"])
    return out


# ------------------------------------------------------------------ readers

def doc(result):
    return h.plain(result.to_dict())


def record(result, name):
    return h.columns_of(result)[name]


def records(result):
    return h.records(result.columns)


def warnings(result):
    return h.records(result.warnings)


def naming(result, name, code=None):
    """The warnings whose `column` is `name` (of one code, when given)."""
    return [w for w in warnings(result)
            if w["column"] == name and (code is None or w["code"] == code)]


def of_code(result, code):
    return [w for w in warnings(result) if w["code"] == code]


def input_roles(result):
    return result.to_dict()["input"]["roles"]


def without_timing(result, *more):
    return h.without(h.plain(result.to_dict()), "meta.timing", *more)


def same_predictions(a, b):
    pa, pb = a.predictions, b.predictions
    assert list(pa.columns) == list(pb.columns), (list(pa.columns), list(pb.columns))
    assert h.records(pa) == h.records(pb), "the predictions differ"


def assert_same_run(a, b, *more):
    """Two results are the same in every file and every number, but for `meta.timing`
    and the dotted keys in `more`."""
    left, right = without_timing(a, *more), without_timing(b, *more)
    for part in sorted(set(left) | set(right)):
        assert left.get(part) == right.get(part), f"part {part!r} differs"
    same_predictions(a, b)


def model_columns(log):
    """Every column name a seam model or a seam step was handed, in any call."""
    names = set()
    for event in log.events:
        names.update(event["columns"])
    return names


def reaches_models(log, name):
    """Whether the column `name`, or a level column `name=...` of it, was handed to a
    seam model or step."""
    return any(col == name or col.startswith(f"{name}=") for col in model_columns(log))


def model_fit_count(log):
    return sum(1 for ev in log.events if ev["kind"] == "model" and ev["action"] == "fit")


def assert_files_match(result, out_dir):
    """The result object and `profile.json` agree (spec 5.3 rule 5)."""
    on_disk = h.load_json_strict(Path(out_dir) / "profile.json")
    assert h.plain(result.to_dict()) == on_disk
    assert records(result) == on_disk["columns"]
    assert warnings(result) == on_disk["warnings"]
    assert h.plain(result.headline) == on_disk["headline"]


def assert_reconciles(result, frame=None):
    """The reconciliation rules of contract section 5 (spec 5.3, as amended)."""
    d = result.to_dict()
    passed = d["input"]["roles"]
    assert isinstance(passed, dict), passed
    assert set(passed.values()) <= {FEATURE, EXCLUDED}, passed
    names = [r["name"] for r in d["columns"]]
    if frame is not None:
        assert names == [str(col) for col in frame.columns]
    assert list(passed) == [n for n in names if n in passed], (
        "input.roles is not in the order of the table's columns", list(passed), names)

    suspected_named = {w["column"] for w in d["warnings"] if w["code"] == SUSPECTED}
    leak_overridden = [w["column"] for w in d["warnings"] if w["code"] == LEAK_OVERRIDDEN]
    assert len(leak_overridden) == len(set(leak_overridden)), leak_overridden
    for r in d["columns"]:
        if r["role"] == "excluded" and r["reason"] == SUSPECTED:
            assert r["leak_rule"] in ("predicts_target", "missing_by_class"), r
        elif r["role"] == "feature" and r["leak_rule"] is not None:
            assert r["leak_rule"] in ("predicts_target", "missing_by_class"), r
        else:
            assert r["leak_rule"] is None, r
        if r["reason"] == BY_CALLER:
            assert r["role"] == "excluded", r
            assert passed.get(r["name"]) == EXCLUDED, (r, passed)
            for key in NULL_WHEN_EXCLUDED:
                assert r[key] is None, (key, r)
            assert r["n_imputed"] == 0, r
    excluded_leaks = {r["name"] for r in d["columns"]
                      if r["role"] == "excluded" and r["reason"] == SUSPECTED}
    assert excluded_leaks == suspected_named, (excluded_leaks, suspected_named)
    kept_leaks = {r["name"] for r in d["columns"]
                  if r["role"] == "feature" and r["leak_rule"] is not None}
    assert kept_leaks == set(leak_overridden), (kept_leaks, leak_overridden)
    for name in kept_leaks:
        assert passed.get(name) == FEATURE, (name, passed)
    skill = d["headline"]["skill"]
    near = [w for w in d["warnings"] if w["code"] == "near_perfect_headline"]
    assert len(near) == (1 if skill is not None and skill >= 0.98 else 0), (skill, near)


# ------------------------------------------------------------------- tables

def day_numbers(n, n_days=400, seed=0, start="2019-01-01"):
    """`n` whole numbers, each a day written YYYYMMDD, drawn from `n_days` consecutive days
    independently of anything else."""
    rng = np.random.default_rng(seed)
    first = _dt.date.fromisoformat(start)
    days = [s.date_number(first + _dt.timedelta(days=int(k)))
            for k in rng.integers(0, n_days, size=n)]
    return np.array(days, dtype=np.int64)


def iso_days(n, start="2021-01-04"):
    return pd.array([d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n)],
                    dtype="str")


def text(values):
    return pd.array([str(v) for v in values], dtype="str")


def signal_reg(n=300, seed=0, n_noise=4):
    """A regression: `f1` carries the target (`y` = 2 f1 + noise), `f2`.. are noise."""
    rng = np.random.default_rng(seed)
    f1 = rng.normal(size=n)
    frame = pd.DataFrame({"f1": f1})
    for k in range(n_noise):
        frame[f"f{k + 2}"] = rng.normal(size=n)
    frame["y"] = 2.0 * f1 + rng.normal(size=n)
    return frame


def leak_reg(n=300, seed=0):
    """A regression with two exact copies of the target: `copy_a` = 3 y + 1 and `copy_b` =
    -2 y + 5; `f1` carries signal, `f2` and `f3` are noise."""
    rng = np.random.default_rng(seed)
    f1 = rng.normal(size=n)
    y = 2.0 * f1 + rng.normal(size=n)
    return pd.DataFrame({"f1": f1, "f2": rng.normal(size=n), "f3": rng.normal(size=n),
                         "copy_a": 3.0 * y + 1.0, "copy_b": -2.0 * y + 5.0, "y": y})


def codes_clf(n=300, seed=0):
    """Two classes: `f1` carries signal, `f2` noise; `batch` dates written YYYYMMDD as
    whole numbers (400 distinct days, drawn apart from the target); `row_id` counts 1 to
    `n`; `opened` a date as ISO 8601 text, one a row."""
    frame = h.clf_frame(n, seed=seed, n_noise=1)
    frame = frame.rename(columns={"x1": "f1", "z1": "f2"})
    y = frame.pop("y")
    frame["batch"] = day_numbers(n, seed=seed + 1)
    frame["row_id"] = np.arange(1, n + 1, dtype=np.int64)
    frame["opened"] = iso_days(n)
    frame["y"] = y
    return frame


def mixed(n=300, seed=0):
    """A two-class table whose columns the rules make features of several kinds: `f1`
    signal; `noise` numbers; `colour` text of three levels; `amount` numbers as text with
    a few cells that do not parse (rule 5, `values_coerced`); `spiky` numbers with two
    infinite cells and one too large for the trees (`infinite_values`); `gappy` numbers
    with missing cells."""
    rng = np.random.default_rng(seed)
    frame = h.clf_frame(n, seed=seed, n_noise=0).rename(columns={"x1": "f1"})
    y = frame.pop("y")
    frame["noise"] = rng.normal(size=n)
    frame["colour"] = text(rng.choice(["red", "green", "blue"], size=n))
    amount = [f"{v:.2f}" for v in rng.normal(100, 20, size=n)]
    for k in (3, 50, 77):
        amount[k] = "n/a"
    frame["amount"] = text(amount)
    spiky = rng.normal(size=n)
    spiky[[5, 9]] = [np.inf, -np.inf]
    spiky[11] = 1e39
    frame["spiky"] = spiky
    gappy = rng.normal(size=n)
    gappy[rng.choice(n, size=20, replace=False)] = np.nan
    frame["gappy"] = gappy
    frame["y"] = y
    return frame


def text_ids(n, prefix="C"):
    return text([f"{prefix}{k:05d}" for k in range(1, n + 1)])


def few_valued_with_copy(n=600, seed=0, name="status"):
    """`cp7_helpers.few_valued` (two text columns of 4 levels, a 0/1 target of noise) with
    `name`, a text copy of the target."""
    return e.with_copy_of_target(s.few_valued(n, (4, 4), seed=seed), name=name)


def unique_copy(frame, name="echo", target="y"):
    """`frame` with a numeric column before the target that is the target plus
    (row + 1) / (2 x rows): a near copy, unique on every row."""
    out = frame.copy()
    n = len(out)
    values = out[target].to_numpy(dtype=float) + (np.arange(n) + 1.0) / (2.0 * n)
    out.insert(list(out.columns).index(target), name, values)
    return out


def repr_in(name, message):
    return repr(str(name)) in str(message)


def numbers_in(message):
    return c.numbers_in(str(message))


def dumps(value):
    return json.dumps(value, sort_keys=True)
