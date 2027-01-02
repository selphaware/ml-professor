"""The gate of `forecast()` (spec 13; D94 to D107, D108 to D112).

It judges a package folder by its command line and its output files alone, on made series
whose right answer is known by construction. The gate of `profile()` (`smoke_test.py`) is
untouched by it, and neither reads the other.

    python verify/forecast_check.py predictable_professor            every check
    python verify/forecast_check.py predictable_professor --only forecast.exact_line
    python verify/forecast_check.py --list | --matrix
    python verify/forecast_check.py --selftest             each check seen to fail

There is no second implementation of `forecast()` here. Each broken copy is the package
beside this folder with one line of it changed (`FAULTS`); a line that is no longer there
is a harness error, never a pass. What a check compares against is counted by this file
from the made series and the two CSV files, or asked of statsmodels directly.

The bands were measured over 30 seeds (`docs/measurements/CP14/bands.txt`).
"""
import csv
import datetime
import json
import math
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

from gatekit import Gate, HarnessError  # noqa: E402

APPLICATION = HERE.parent / "predictable_professor"
SEED = 1224
BANDS = {                       # measured over 30 seeds; good and broken ranges beside them
    "seasonal": (0.15, 0.81),           # good -0.15 to 0.76 (one seed of 30 below 0.15); P6 0.90 to 0.96
    "walk": (-0.25, 0.12),              # good -0.21 to 0.04; P7 0.20 to 0.50
    "same_day": (-0.10, 0.12),          # good -0.04 to 0.03; P8 far above
    "driver_step_1": (0.30, 0.66),      # good 0.41 to 0.59; P9 0; P10 0.74 to 0.95
    # How far (D103 to D107): measured over 30 seeds, docs/measurements/CP16/bands.txt.
    "storms_skill": (-0.08, 0.22),          # good -0.021 to 0.187; P26 0.257 to 0.537; P32 below -0.61
    "storms_over_average": (0.03, 0.56),    # good 0.068 to 0.483; P32 -1.082 to -0.001
    "storms_fifths": (1.2, 8.0),            # good 1.43 to 5.00; on the steady price 0.64 to 1.16
    "steady": (-0.06, 0.04),                # good -0.026 to 0.005; P32 below -1.4
}

gate = Gate("predictable-professor-forecast")


# ------------------------------------------------------------ the made series

def _days(n, first=datetime.date(2020, 1, 1)):
    return [(first + datetime.timedelta(days=i)).isoformat() for i in range(n)]


def _months(n, year=2000):
    return [f"{year + i // 12:04d}-{i % 12 + 1:02d}-01" for i in range(n)]


def make_exact_line(rng, n=120):
    """A straight line plus twelve fixed monthly amounts: every later value is known."""
    amounts = [0, 3, 8, 5, -4, -9, -2, 6, 11, 7, -6, -3]
    return ["month", "sales"], [[m, 100 + 2 * i + 4 * amounts[i % 12]]
                                for i, m in enumerate(_months(n))]


def make_seasonal(rng, n=300):
    """A slow trend, a yearly wave and noise that carries over from month to month."""
    rows, carry = [], 0.0
    for i, month in enumerate(_months(n)):
        carry = 0.9 * carry + rng.gauss(0, 1)
        rows.append([month, round(50 + 0.1 * i + 8 * math.sin(2 * math.pi * i / 12) + carry, 6)])
    return ["month", "demand"], rows


def make_walk(rng, n=600):
    """A random walk beside a column that is today's step: nothing says where it goes."""
    rows, level = [], 100.0
    for day in _days(n):
        step = rng.gauss(0, 1)
        level += step
        rows.append([day, round(level, 6), round(step, 6)])
    return ["day", "price", "step"], rows


def make_same_day(rng, n=500):
    """The target is twice the same day's `size`, which is noise: no later day is known."""
    rows = []
    for day in _days(n):
        size = rng.gauss(0, 1)
        rows.append([day, round(2 * size + rng.gauss(0, 0.5), 6), round(size, 6)])
    return ["day", "cost", "size"], rows


def make_driver(rng, n=500):
    """The target is moved by the day before's `orders`: known one step ahead, not three."""
    rows, before = [], 0.0
    for day in _days(n):
        orders = rng.gauss(0, 1)
        rows.append([day, round(1.5 * before + rng.gauss(0, 1), 6), round(orders, 6)])
        before = orders
    return ["day", "sent", "orders"], rows


def make_look_ahead(rng, n=400):
    """A random walk, a column that is the value three rows later, and honest noise."""
    header, rows = make_walk(rng, n + 3)
    out = [[day, price, round(1.8 * rows[i + 3][1] + 32, 6), round(rng.gauss(0, 1), 6)]
           for i, (day, price, _) in enumerate(rows[:n])]
    return ["day", "price", "settled", "noise"], out


def make_next_change(rng, n=400):
    """A random walk, a column that is its change over the next row, and today's change."""
    header, rows = make_walk(rng, n + 1)
    out = [[day, price, round(rows[i + 1][1] - price, 6), step]
           for i, (day, price, step) in enumerate(rows[:n])]
    return ["day", "price", "result", "step"], out


def make_near_ahead(rng, n=160):
    """The target is noise, and `early` is its next value read badly: close enough for the leak
    screen to name it (a skill of 0.95 or so), too far for it to exclude it. So few rows that
    the number the screen says moves with the folds it reads: on 20 seeds of 20, with two or
    with ten in place of three."""
    values = [rng.gauss(0, 1) for _ in range(n + 1)]
    rows = [[day, round(values[i], 6), round(values[i + 1] + rng.gauss(0, 0.22), 6)]
            for i, day in enumerate(_days(n))]
    return ["day", "level", "early"], rows


def make_zoned(rng, n=90):
    """The 30th of each month (the last of February) at midnight in India, as text."""
    rows, level = [], 50.0
    for i in range(n):
        year, month = 2015 + i // 12, i % 12 + 1
        last = (datetime.date(year + month // 12, month % 12 + 1, 1) - datetime.timedelta(days=1)).day
        level += rng.gauss(0, 1)
        rows.append([f"{year}-{month:02d}-{min(30, last):02d}T00:00:00+05:30", round(level, 6)])
    return ["month", "level"], rows


def make_two(rng, n=200):
    """Two series in one table, their rows interleaved, a thousand apart in level."""
    first = make_seasonal(rng, n)[1]
    second = make_seasonal(rng, n)[1]
    rows = []
    for (month, a), (_, b) in zip(first, second):
        rows += [[month, "north", a], [month, "south", round(1000 + 5 * b, 6)]]
    return ["month", "shop", "demand"], rows


def make_six(rng, n=60):
    return ["day", "shop", "demand"], [[day, f"s{k}", round(rng.gauss(0, 1), 6)]
                                       for day in _days(n) for k in range(6)]


def make_short(rng, n=60):
    return ["day", "level"], [[day, round(rng.gauss(0, 1), 6)] for day in _days(n)]


def _stormy_changes(rng, n, calm=0.004, storm=0.02, turn=0.03):
    """Changes whose size comes in spells: calm days, then stormy ones, each spell lasting
    about a month. Which way a day goes is a coin's toss."""
    changes, stormy = [], False
    for _ in range(n):
        if rng.random() < turn:
            stormy = not stormy
        changes.append(rng.gauss(0, storm if stormy else calm))
    return changes


def make_storms(rng, n=1000):
    """A price with calm spells and storms: how far it moves is known in part, which way is
    not."""
    rows, price = [], 100.0
    for day, change in zip(_days(n), _stormy_changes(rng, n)):
        price *= 1 + change
        rows.append([day, round(price, 6)])
    return ["day", "price"], rows


def make_steady(rng, n=800):
    """A price whose every day is drawn alike: neither how far nor which way is known."""
    rows, price = [], 100.0
    for day in _days(n):
        price *= 1 + rng.gauss(0, 0.01)
        rows.append([day, round(price, 6)])
    return ["day", "price"], rows


def make_spread(rng, n=700):
    """The gap between two prices, with calm spells and storms. It starts at zero and crosses
    it, so a change of it is no percentage."""
    rows, gap = [], 0.0
    for day, change in zip(_days(n), _stormy_changes(rng, n)):
        gap += 50 * change
        rows.append([day, round(gap, 6)])
    return ["day", "gap"], rows


def make_short_prices(rng, n=200):
    """A steady price of 200 days: too few for PredAlpha to have spoken before the first fold."""
    return make_steady(rng, n)


DATASETS = {"exact_line": make_exact_line, "seasonal": make_seasonal, "walk": make_walk,
            "same_day": make_same_day, "driver": make_driver, "look_ahead": make_look_ahead,
            "next_change": make_next_change, "near_ahead": make_near_ahead, "zoned": make_zoned,
            "two": make_two, "six": make_six, "short": make_short,
            "storms": make_storms, "steady": make_steady, "spread": make_spread,
            "short_prices": make_short_prices}


def dataset(name, base=SEED):
    return DATASETS[name](random.Random(f"{base}-{name}"))


# ------------------------------------------------------------ the runs

def _said(*params):
    return [word for text in params for word in ("--param", text)]


RUNS = {
    "exact_line": ("exact_line", "sales", "month", ["--steps", "14", "--models", "linear,sarima"]),
    "exact_line_linear": ("exact_line", "sales", "month", ["--steps", "14", "--models", "linear"]),
    "seasonal": ("seasonal", "demand", "month", ["--steps", "6", "--models", "linear,sarima"]),
    "seasonal_again": ("seasonal", "demand", "month",
                       ["--steps", "6", "--models", "sarima,linear", "--n-jobs", "2"]),
    "sarima_alone": ("seasonal", "demand", "month", ["--steps", "6", "--models", "sarima"]),
    "walk": ("walk", "price", "day", ["--steps", "5", "--models", "linear,forest"]),
    "same_day": ("same_day", "cost", "day", ["--steps", "3", "--models", "linear"]),
    "driver": ("driver", "sent", "day", ["--steps", "3", "--models", "forest"]),
    "look_ahead": ("look_ahead", "price", "day", ["--steps", "5", "--models", "linear"]),
    "look_ahead_kept": ("look_ahead", "price", "day", ["--steps", "5", "--models", "linear",
                                                       "--role", "settled=feature"]),
    "two": ("two", "demand", "month", ["--steps", "3", "--models", "linear,sarima",
                                       "--group-col", "shop"]),
    "two_unsaid": ("two", "demand", "month", ["--steps", "3", "--models", "linear"]),
    "six": ("six", "demand", "day", ["--group-col", "shop", "--models", "linear"]),
    "short": ("short", "level", "day", ["--steps", "7", "--models", "linear"]),
    "next_change": ("next_change", "price", "day", ["--steps", "3", "--models", "linear"]),
    "zoned": ("zoned", "level", "month", ["--steps", "4", "--models", "linear"]),
    "far": ("walk", "price", "day", ["--steps", "40", "--models", "linear"]),
    "storms": ("storms", "price", "day", ["--steps", "1", "--models", "predalpha"]),
    "steady": ("steady", "price", "day", ["--steps", "1", "--models", "predalpha"]),
    "spread": ("spread", "gap", "day", ["--steps", "2", "--models", "predalpha"]),
    "short_prices": ("short_prices", "price", "day", ["--models", "linear,predalpha"]),
    # The caller's parameters and folds (CP17; D108 to D112), last.
    "asked": ("seasonal", "demand", "month",
              ["--steps", "2", "--models", "linear,sarima", "--folds", "5",
               *_said("linear.alpha=0.5:1.5:0.5", "sarima.p=1", "sarima.d=0:1:1", "sarima.q=0",
                      "sarima.P=0", "sarima.D=1", "sarima.Q=1")]),
    "asked_orders": ("seasonal", "demand", "month",
                     ["--steps", "6", "--models", "sarima",
                      *_said("sarima.p=1", "sarima.d=0", "sarima.q=0", "sarima.P=0", "sarima.D=1",
                             "sarima.Q=1", "sarima.trend=c")]),
    "near_ahead": ("near_ahead", "level", "day", ["--models", "linear"]),
    "near_ahead_folds": ("near_ahead", "level", "day", ["--models", "linear", "--folds", "2"]),
    "near_ahead_ten": ("near_ahead", "level", "day", ["--models", "linear", "--folds", "10"]),
    "storms_asked": ("storms", "price", "day",
                     ["--models", "predalpha",
                      *_said("predalpha.memory_half_lives=60x250x1000,1000x4000,60",
                             "predalpha.shrinkage=200")]),
    "drawn": ("walk", "price", "day", ["--models", "svm",
                                       *_said("svm.C=1", "svm.max_rows=100")]),
    "drew_none": ("walk", "price", "day", ["--models", "svm", *_said("svm.C=1")]),
    "unused": ("walk", "price", "day", ["--models", "linear", *_said("sarima.p=1")]),
}


def write_dataset(name, folder, base=SEED):
    path = Path(folder) / f"{name}.csv"
    header, rows = dataset(name, base)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows([header, *rows])
    return path


# The command line, and beside it the threads each library of linear algebra has when the
# package's own limit on them ends: by then the run has loaded all that it computes with.
WATCHED = """
import json, os, runpy, threadpoolctl
leave = threadpoolctl.threadpool_limits.__exit__

def look_and_leave(self, *error):
    seen = [[i["filepath"], i["num_threads"]] for i in threadpoolctl.threadpool_info()
            if i["user_api"] == "blas"]
    with open(os.environ["FORECAST_CHECK_THREADS"], "w", encoding="utf-8") as handle:
        json.dump(seen, handle)
    return leave(self, *error)

threadpoolctl.threadpool_limits.__exit__ = look_and_leave
runpy.run_module("predictable_professor", run_name="__main__", alter_sys=True)
"""


def launch(package, name, data, out):
    """One run of the command line. Returns the finished process."""
    dataset_name, target, time_col, options = RUNS[name]
    # One thread, but for the second of the two equal runs: the libraries it starts with would
    # take four, and the package itself must hold them to what it was asked for (D17, D97).
    watched = name == "seasonal_again"
    threads = "4" if watched else "1"
    how = ["-c", WATCHED] if watched else ["-m", "predictable_professor"]
    env = {**os.environ, "PYTHONPATH": str(Path(package).parent), "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
           "FORECAST_CHECK_THREADS": str(Path(out).parent / "threads.json")}
    jobs = [] if "--n-jobs" in options else ["--n-jobs", "1"]
    return subprocess.run(
        [sys.executable, *how, "forecast", "--data", str(data), "--target", target,
         "--time-col", time_col, *options, *jobs, "--out", str(out)],
        cwd=str(Path(package).parent), env=env, capture_output=True, text=True, timeout=600)


@gate.setup
def start(ctx):
    package = Path(ctx.deliverable).resolve()
    if package.name != "predictable_professor":
        raise HarnessError(f"the deliverable must be a folder named predictable_professor, not {package}")
    work = ctx.artifacts / "forecast"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    names = list(RUNS)
    data = {name: write_dataset(name, work) for name in {RUNS[r][0] for r in names}}
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        done = pool.map(lambda r: (r, launch(package, r, data[RUNS[r][0]], work / r)), names)
        ctx.state["runs"] = dict(done)
    ctx.state["work"] = work


class Result:
    """What one finished run wrote, beside the series it was given."""

    def __init__(self, ctx, name):
        done = ctx.state["runs"].get(name)
        if done is None:
            raise HarnessError(f"run {name} was not started")
        ctx.require(done.returncode == 0,
                    f"run {name} ended with exit code {done.returncode}: {done.stderr[-600:]}")
        folder = ctx.state["work"] / name
        for file in ("forecast.json", "forecast.csv", "backtest.csv"):
            ctx.require((folder / file).is_file(), f"run {name} wrote no {file}")
        self.doc = json.loads((folder / "forecast.json").read_text(encoding="utf-8"))
        self.backtest = _read(folder / "backtest.csv")
        self.forecast = _read(folder / "forecast.csv")
        self.header, self.rows = dataset(RUNS[name][0])
        self.target = self.header.index(RUNS[name][1])
        self.time = self.header.index(RUNS[name][2])

    def series(self, at=0):
        return self.doc["series"][at]

    def values(self, only=None):
        """`[(row, value)]` of the target, of one series when `only` names it."""
        return [(i, float(row[self.target])) for i, row in enumerate(self.rows)
                if only is None or only in row]


def _read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean(values):
    return sum(values) / len(values)


def _stopped(ctx, name, code):
    done = ctx.state["runs"][name]
    ctx.require(done.returncode == 3 and f"error: {code}:" in done.stderr,
                f"run {name} should stop with {code} (exit code 3); it ended with "
                f"{done.returncode}: {(done.stderr or done.stdout)[-400:]}")
    ctx.require(not (ctx.state["work"] / name / "forecast.json").exists(),
                f"run {name} stopped and still wrote forecast.json")
    return done.stderr


def _codes(doc, column=None):
    return [w["code"] for w in doc["warnings"] if column is None or w["column"] == column]


def _simple(values, cut, position, step, season):
    """The simple guesses for `step` rows after `position`, by hand."""
    slope = (values[cut - 1] - values[0]) / (cut - 1)
    out = {"last_value": values[position], "drift": values[position] + slope * step,
           "training_mean": _mean(values[:cut])}
    if season > 1:
        seasons = math.ceil(step / season)
        out["last_season"] = values[position + step - seasons * season]
        out["last_season_and_trend"] = out["last_season"] + slope * seasons * season
    return out


def check(check_id, runs, catches=(), doc=""):
    """A check, with the runs it reads named in what `--list` prints."""
    return gate.check(check_id, catches=catches, doc=f"{doc} [{', '.join(runs)}]")


# ------------------------------------------------------------ the checks

@check("forecast.exact_line", ["exact_line", "exact_line_linear"], catches=["P1", "P2"],
       doc="a line plus a fixed season is continued exactly, on the next months' dates")
def exact_line(ctx):
    for name in ("exact_line", "exact_line_linear"):
        result = Result(ctx, name)
        n = len(result.rows)
        later = make_exact_line(None, n + 14)[1][n:]
        ctx.require(len(result.forecast) == 14,
                    f"{name}: {len(result.forecast)} forecast rows, expected 14")
        for made, (month, value) in zip(result.forecast, later):
            ctx.require(made["time"][:10] == month,
                        f"{name}: step {made['step']} is dated {made['time']}, expected {month}: "
                        "the next timestamps follow the last row's")
            ctx.require(abs(float(made["forecast"]) - value) < 1.0,
                        f"{name}: step {made['step']} ({month}) is {made['forecast']}, and the "
                        f"series can only go on to {value}: the forecast does not start from the "
                        "last row, or a step is not one row")


@check("forecast.split_by_time", ["seasonal"], catches=["P3"],
       doc="the backtest is of the latest quarter alone, from every origin that sees all steps")
def split_by_time(ctx):
    result = Result(ctx, "seasonal")
    n, steps = len(result.rows), 6
    cut = n - math.ceil(n / 4)
    expected = [(o, h, o + h) for o in range(cut - 1, n - steps) for h in range(1, steps + 1)]
    found = [(int(r["origin_row"]), int(r["step"]), int(r["row"])) for r in result.backtest]
    ctx.require(found == expected,
                f"the backtest holds {len(found)} predictions, first {found[:1]}, last "
                f"{found[-1:]}; expected {len(expected)}, first {expected[0]}, last {expected[-1]}")
    for r in result.backtest:
        ctx.require(float(r["y_true"]) == float(result.rows[int(r["row"])][result.target]),
                    f"y_true of row {r['row']} is not the target of that row")
    ends = result.series()["cv"]["fold_training_rows"]
    ctx.require(max(ends) + steps <= cut, f"a selection fold reaches the holdout: {ends}")


@check("forecast.skill_recomputed", ["seasonal", "walk"], catches=["P4", "P5"],
       doc="skill at each step, and its mean, recomputed from the files against five simple guesses")
def skill_recomputed(ctx):
    for name in ("seasonal", "walk"):
        result = Result(ctx, name)
        series = result.series()
        values = [v for _, v in result.values()]
        cut, season = series["training_rows"], series["season"]
        skills = []
        for record in series["steps"]:
            step = record["step"]
            rows = [r for r in result.backtest if int(r["step"]) == step]
            model = _mean([(float(r["y_true"]) - float(r["y_pred"])) ** 2 for r in rows])
            guesses = {}
            for r in rows:
                for key, guess in _simple(values, cut, int(r["origin_row"]), step, season).items():
                    guesses.setdefault(key, []).append((float(r["y_true"]) - guess) ** 2)
            errors = {key: _mean(squares) for key, squares in guesses.items()}
            skills.append(1 - model / min(errors.values()))
            ctx.require(set(record["simple_rmses"]) == set(errors),
                        f"{name}: the simple guesses are {sorted(record['simple_rmses'])}, "
                        f"expected {sorted(errors)}")
            ctx.require(abs(record["skill"] - skills[-1]) < 1e-9,
                        f"{name}, step {step}: skill is {record['skill']}, and the files give "
                        f"{skills[-1]} against {min(errors, key=errors.get)}")
        ctx.require(abs(series["headline"]["skill"] - _mean(skills)) < 1e-9,
                    f"{name}: the headline skill is {series['headline']['skill']}; the mean of "
                    f"the steps is {_mean(skills)}")
        ctx.require(abs(result.doc["headline"]["skill"] - _mean(skills)) < 1e-9,
                    f"{name}: the table's headline is not its one series'")


@check("forecast.season_learned", ["seasonal"], catches=["P6"],
       doc="a monthly wave is a season of 12, and is predicted better than any simple guess")
def season_learned(ctx):
    result = Result(ctx, "seasonal")
    series = result.series()
    ctx.require(series["season"] == 12 and series["season_decided_by"] == "spacing"
                and series["spacing"] == "monthly",
                f"season {series['season']} decided by {series['season_decided_by']}, spacing "
                f"{series['spacing']}; expected 12, spacing, monthly")
    ctx.require_between(series["headline"]["skill"], *BANDS["seasonal"], "seasonal skill")
    ctx.require(series["headline"]["beats_simple_guess"] == "yes",
                "a series with a season and carry-over is said not to beat a simple guess")


@check("forecast.no_skill_on_a_walk", ["walk"], catches=["P7"],
       doc="a random walk is not predicted, and the result says so")
def no_skill_on_a_walk(ctx):
    result = Result(ctx, "walk")
    headline = result.series()["headline"]
    ctx.require_between(headline["skill"], *BANDS["walk"], "random walk skill")
    ctx.require(headline["beats_simple_guess"] != "yes",
                "a random walk is said to be predicted better than a simple guess")


@check("forecast.columns_as_known", ["same_day"], catches=["P8"],
       doc="a column is used as it stands on the origin's row, never on the predicted row")
def columns_as_known(ctx):
    headline = Result(ctx, "same_day").series()["headline"]
    ctx.require_between(headline["skill"], *BANDS["same_day"], "same-day column skill")


@check("forecast.columns_used", ["driver"], catches=["P9", "P10"],
       doc="a column that moves the next row's target is used at step 1, and says nothing at step 3")
def columns_used(ctx):
    series = Result(ctx, "driver").series()
    ctx.require(series["headline"]["inputs"] == "past values and columns",
                f"the chosen model reads {series['headline']['inputs']}; `orders` moves the next "
                "day's target")
    ctx.require_between(series["steps"][0]["skill"], *BANDS["driver_step_1"],
                        "skill one step ahead of a known driver")
    ctx.require(series["steps"][2]["skill"] < 0.12,
                f"skill three steps ahead is {series['steps'][2]['skill']}; nothing is known there")


@check("forecast.look_ahead_excluded", ["look_ahead", "look_ahead_kept"], catches=["P11"],
       doc="a column holding a later value is excluded and named; the caller can keep it")
def look_ahead_excluded(ctx):
    result = Result(ctx, "look_ahead")
    roles = {c["name"]: c for c in result.doc["columns"]}
    ctx.require(roles["settled"]["role"] == "excluded"
                and roles["settled"]["reason"] == "suspected_leak",
                f"`settled` is the target three rows later; its role is {roles['settled']}")
    ctx.require("suspected_leak" in _codes(result.doc, "settled"), "no warning names `settled`")
    ctx.require(roles["noise"]["role"] == "feature", f"`noise` was lost: {roles['noise']}")
    kept = Result(ctx, "look_ahead_kept")
    role = {c["name"]: c for c in kept.doc["columns"]}["settled"]
    ctx.require(role["role"] == "feature" and role["leak_rule"] == "predicts_target"
                and "leak_screen_overridden" in _codes(kept.doc, "settled"),
                f"`settled`, named a feature by the caller, is not kept and named: {role}")


@check("forecast.chosen_by_folds", ["seasonal", "walk", "driver"], catches=["P12"],
       doc="the model used is the one with the best score on the folds, the first among equals")
def chosen_by_folds(ctx):
    for name in ("seasonal", "walk", "driver"):
        series = Result(ctx, name).series()
        scored = [m for m in series["models"] if m["status"] == "fitted" and m["cv_skill"] is not None]
        best = max(scored, key=lambda m: m["cv_skill"])
        chosen = [m["config"] for m in series["models"] if m["chosen"]]
        ctx.require(chosen == [best["config"]] == [series["headline"]["model"]],
                    f"{name}: {chosen} was used; the folds put {best['config']} first")


@check("forecast.sarima_is_statsmodels", ["sarima_alone"], catches=["P13"],
       doc="the SARIMA forecast is that of statsmodels, fitted here on the same rows")
def sarima_is_statsmodels(ctx):
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    result = Result(ctx, "sarima_alone")
    series = result.series()
    ctx.require(series["headline"]["family"] == "sarima",
                f"{series['headline']['model']} was chosen on a series SARIMA fits")
    params = next(m["params"] for m in series["models"] if m["chosen"])
    values = [v for _, v in result.values()]
    centre = _mean(values)
    spread = math.sqrt(_mean([(v - centre) ** 2 for v in values]))
    differenced = params["order"][1] + params["seasonal_order"][1] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = SARIMAX([(v - centre) / spread for v in values], order=params["order"],
                         seasonal_order=params["seasonal_order"],
                         trend="n" if differenced else "c").fit(disp=0, maxiter=1000)
        theirs = [float(v) * spread + centre for v in fitted.forecast(6)]
    for made, value in zip(result.forecast, theirs):
        ctx.require(abs(float(made["forecast"]) - value) < 0.05 * spread,
                    f"step {made['step']}: the tool says {made['forecast']}, statsmodels fitted on "
                    f"the whole series says {value}")


@check("forecast.series_kept_apart", ["two", "two_unsaid", "six"], catches=["P14", "P15", "P16"],
       doc="two series are predicted apart; unsaid, or more than five, the run stops")
def series_kept_apart(ctx):
    result = Result(ctx, "two")
    ctx.require([s["name"] for s in result.doc["series"]] == ["north", "south"],
                f"the series are {[s['name'] for s in result.doc['series']]}")
    for name in ("north", "south"):
        own = result.values(name)
        rows, values = [i for i, _ in own], [v for _, v in own]
        cut = len(values) - math.ceil(len(values) / 4)
        for r in (r for r in result.backtest if r["series"] == name):
            origin, step = rows.index(int(r["origin_row"])), int(r["step"])
            ctx.require(rows[origin + step] == int(r["row"]),
                        f"{name}: step {step} from row {r['origin_row']} is row {r['row']}, not "
                        f"the series' own row {rows[origin + step]}")
            guesses = _simple(values, cut, origin, step, 12).values()
            ctx.require(any(abs(float(r["y_simple"]) - g) < 1e-6 for g in guesses),
                        f"{name}: the simple guess {r['y_simple']} is not of its own past")
        low, high = min(values) - 20, max(values) + 20
        made = [float(f["forecast"]) for f in result.forecast if f["series"] == name]
        ctx.require(len(made) == 3 and all(low < v < high for v in made),
                    f"{name} lies between {low:.0f} and {high:.0f}; its forecast is {made}")
    said = _stopped(ctx, "two_unsaid", "repeated_timestamps")
    ctx.require("group_col" in said, "the stop does not say how to name the series")
    _stopped(ctx, "six", "too_many_series")


@check("forecast.next_change_excluded", ["next_change"], catches=["P21"],
       doc="a column of the target's next change is excluded, and one of today's change is not")
def next_change_excluded(ctx):
    result = Result(ctx, "next_change")
    roles = {c["name"]: (c["role"], c["reason"]) for c in result.doc["columns"]}
    ctx.require(roles["result"] == ("excluded", "suspected_leak"),
                f"`result` is the price's change over the next row, and is {roles['result']}: the "
                "models are given the last price, so its next change gives the next price away")
    ctx.require(roles["step"][0] == "feature",
                f"`step` is today's own change, known today, and is {roles['step']}")


@check("forecast.dates_on_the_tables_clock", ["zoned"], catches=["P22"],
       doc="rows on the 30th at midnight in India go on on the 30th, by the table's own clock")
def dates_on_the_tables_clock(ctx):
    result = Result(ctx, "zoned")
    made = [r["time"] for r in result.forecast]
    want = ["2022-07-30T00:00:00", "2022-08-30T00:00:00", "2022-09-30T00:00:00", "2022-10-30T00:00:00"]
    ctx.require(made == want, f"the next months are {made}; the rows stand on the 30th, so they are "
                              f"{want}")
    one = result.series()
    ctx.require((one["season"], one["spacing"]) == (12, "monthly"),
                f"the rows are monthly with a season of 12, and are read as {one['spacing']} with "
                f"{one['season']}")
    ctx.require(result.doc["input"]["time_zone"] == "UTC+05:30",
                f"the result does not say whose clock its times are on: {result.doc['input']['time_zone']}")


@check("forecast.few_stretches", ["far"], catches=["P23", "P24"],
       doc="40 steps ahead on a holdout of 150 rows: the range is wide and holds its forecast, and "
           "no interval is given on fewer than four blocks")
def few_stretches(ctx):
    result = Result(ctx, "far")
    origins, steps = result.series()["n_origins"], result.doc["input"]["steps"]
    ctx.require(2 <= origins / steps < 4, f"{origins} origins at {steps} steps: this check needs "
                                          "two blocks or three, too few for an interval")
    for made in result.forecast:
        step, middle = int(made["step"]), float(made["forecast"])
        low, high = middle - float(made["low"]), float(made["high"]) - middle
        errors = [float(r["y_true"]) - float(r["y_pred"]) for r in result.backtest
                  if int(r["step"]) == step]
        typical = math.sqrt(_mean([e * e for e in errors]))
        ctx.require(low >= 0 and high >= 0,
                    f"step {step}: the forecast {middle} is outside its own range")
        if origins / step < 10:
            ctx.require(min(low, high) > 1.28 * typical,
                        f"step {step}: {origins} origins hold {origins / step:.1f} stretches of {step} "
                        f"rows, and the range reaches {min(low, high):.3f} to a side where the typical "
                        f"error is {typical:.3f}: too narrow for four in five")
    head = result.series()["headline"]
    ctx.require(head["skill_low"] is None and head["interval_reason"],
                f"{origins} origins hold {origins / steps:.1f} blocks of {steps} rows, and an interval is given: "
                f"{head['skill_low']} to {head['skill_high']}")
    ctx.require(head["beats_simple_guess"] != "yes", "`yes` is said with no interval")


@check("forecast.range_of_errors", ["seasonal"], catches=["P17"],
       doc="the low and high are the forecast plus the holdout's own errors, four in five of them")
def range_of_errors(ctx):
    result = Result(ctx, "seasonal")
    for made in result.forecast:
        errors = sorted(float(r["y_true"]) - float(r["y_pred"]) for r in result.backtest
                        if r["step"] == made["step"])
        low = float(made["low"]) - float(made["forecast"])
        high = float(made["high"]) - float(made["forecast"])
        inside = sum(low - 1e-9 <= e <= high + 1e-9 for e in errors) / len(errors)
        ctx.require(0.8 <= inside <= 0.9,
                    f"step {made['step']}: {inside:.0%} of the holdout's errors lie in the range "
                    "given; four in five are promised")


@check("forecast.too_far_stops", ["short"], catches=["P18"],
       doc="more steps than the series can be judged on stops the run and names the most")
def too_far_stops(ctx):
    said = _stopped(ctx, "short", "steps_too_large")
    ctx.require(" 6" in said, f"60 rows allow 6 steps; the message is {said[-300:]}")


@check("forecast.same_again", ["seasonal", "seasonal_again"], catches=["P19", "P20"],
       doc="the same call, with the models in another order, two threads asked for and libraries that "
           "start with four, gives the same files")
def same_again(ctx):
    first, second = (ctx.state["work"] / n for n in ("seasonal", "seasonal_again"))
    Result(ctx, "seasonal"), Result(ctx, "seasonal_again")
    for file in ("forecast.csv", "backtest.csv"):
        ctx.require((first / file).read_bytes() == (second / file).read_bytes(),
                    f"{file} differs between two identical calls")
    # Every number of every configuration, not only those of the chosen one.
    documents = [json.loads((folder / "forecast.json").read_text(encoding="utf-8"))
                 for folder in (first, second)]
    for document in documents:
        document["meta"].pop("timing"), document["meta"].pop("n_jobs")
    for part in documents[0]:
        ctx.require(documents[0][part] == documents[1][part],
                    f"{part} of forecast.json differs between two identical calls")
    # The threads themselves: on some processors four give the numbers of one.
    seen = json.loads((ctx.state["work"] / "threads.json").read_text(encoding="utf-8"))
    ctx.require(len(seen) > 0 and all(count == 1 for _, count in seen),
                f"the libraries of linear algebra ran on {[count for _, count in seen]} threads, "
                "where each must have one; a limit reaches only what is loaded when it is set")


# ------------------------------------------------------------ how far (spec 13.10)

def _changes(values, kind):
    if kind == "percent":
        return [b / a - 1 for a, b in zip(values, values[1:])]
    return [b - a for a, b in zip(values, values[1:])]


def _simple_sizes(sizes, k):
    """The five simple guesses of `sizes[k]` from the sizes before it, by hand."""
    before = sizes[:k]
    variance, ratios = sizes[0] ** 2, []
    for j in range(1, k + 1):
        if j > 1:
            variance = 0.94 * variance + 0.06 * sizes[j - 1] ** 2
        if j < k and variance > 0:
            ratios.append(sizes[j] / math.sqrt(variance))
    return {"last_change": before[-1], "last_20": _mean(before[-20:]),
            "last_250": _mean(before[-250:]), "all_before": _mean(before),
            "fading_average": math.sqrt(variance) * _mean(ratios)}


def _far(ctx, name):
    """A finished run's `how_far`, its lines of `how_far.csv`, and the series."""
    result = Result(ctx, name)
    far = result.series()["how_far"]
    ctx.require(far is not None, f"run {name} names predalpha on a series long enough for it, "
                                 "and its result holds no how_far")
    path = ctx.state["work"] / name / "how_far.csv"
    ctx.require(path.is_file(), f"run {name} wrote no how_far.csv")
    return result, far, _read(path), [v for _, v in result.values()]


def _close(a, b, tolerance=1e-9):
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


@check("moves.is_predalpha", ["storms", "spread"], catches=["P26", "P27", "P29", "P32"],
       doc="what is said of each holdout row, and of the next one, is PredAlpha's own forecast "
           "made before that row, of percentage changes or of differences as the series needs")
def is_predalpha(ctx):
    import numpy as np
    from predalpha import PredAlpha

    for name, kind in (("storms", "percent"), ("spread", "difference")):
        result, far, lines, values = _far(ctx, name)
        ctx.require(far["change"] == kind,
                    f"{name}: changes are read as {far['change']}; "
                    + ("every value is above zero, so they are percentages" if kind == "percent"
                       else "the series crosses zero, so they are differences"))
        changes = _changes(values, kind)
        model, said = PredAlpha(["market"], questions=()), {}
        for origin in range(len(values)):
            if origin:
                model.update(np.array([changes[origin - 1]]))
            made = model.forecast()
            said[origin] = (float(made.change[0]), float(made.scenarios.average(np.abs)[0]),
                            float(made.low[0]), float(made.high[0]))
        for line in lines:
            row = int(line["row"])
            ctx.require(int(line["origin_row"]) == row - 1,
                        f"{name}: row {row} is predicted from row {line['origin_row']}")
            found = tuple(float(line[key]) for key in ("expected_change", "size", "low", "high"))
            ctx.require(all(_close(a, b) for a, b in zip(found, said[row - 1])),
                        f"{name}, row {row}: the file says {found}; PredAlpha, handed the rows "
                        f"before it and no other, says {said[row - 1]}")
            ctx.require(_close(float(line["change"]), changes[row - 1]),
                        f"{name}, row {row}: its change is {line['change']}, not {changes[row - 1]}")
        last, ahead = len(values) - 1, far["next"]
        found = (ahead["expected_change"], ahead["size"], ahead["low_change"], ahead["high_change"])
        ctx.require(all(_close(a, b) for a, b in zip(found, said[last])),
                    f"{name}: the next row is said to be {found}; PredAlpha after the last row "
                    f"says {said[last]}")
        on = (lambda c: values[last] * (1 + c)) if kind == "percent" else (lambda c: values[last] + c)
        levels = (ahead["forecast"], ahead["low"], ahead["high"])
        ctx.require(all(_close(a, on(c)) for a, c in zip(levels, (found[0], found[2], found[3]))),
                    f"{name}: the next value and its range {levels} are not the last value "
                    f"{values[last]} moved by the changes {found}")


@check("moves.how_far_recomputed", ["storms"], catches=["P25", "P30", "P31"],
       doc="how far is of the holdout rows alone, and its skill, its simple guess, its share "
           "inside the range and its fifths are recomputed from how_far.csv by hand")
def how_far_recomputed(ctx):
    result, far, lines, values = _far(ctx, "storms")
    n = len(values)
    cut = n - math.ceil(n / 4)
    ctx.require([int(line["row"]) for line in lines] == list(range(cut, n)),
                f"how_far.csv holds rows {lines[0]['row']} to {lines[-1]['row']} ({len(lines)}); "
                f"the holdout is rows {cut} to {n - 1}")
    sizes = [abs(c) for c in _changes(values, "percent")]
    actual = [sizes[int(line["row"]) - 1] for line in lines]
    model = _mean([(float(line["size"]) - a) ** 2 for line, a in zip(lines, actual)])
    guesses = {}
    for line, a in zip(lines, actual):
        for key, guess in _simple_sizes(sizes, int(line["row"]) - 1).items():
            guesses.setdefault(key, []).append((guess - a) ** 2)
    errors = {key: _mean(squares) for key, squares in guesses.items()}
    best = min(errors, key=errors.get)
    ctx.require(set(far["simple_rmses"]) == set(errors),
                f"the simple guesses of size are {sorted(far['simple_rmses'])}, expected "
                f"{sorted(errors)}")
    for key, error in errors.items():
        ctx.require(_close(far["simple_rmses"][key], math.sqrt(error), 1e-7),
                    f"the error of the simple guess {key} is {far['simple_rmses'][key]}; by hand "
                    f"it is {math.sqrt(error)}")
    ctx.require(far["simple_guess"] == best and _close(far["skill"], 1 - model / errors[best], 1e-7),
                f"skill is {far['skill']} against {far['simple_guess']}; the file gives "
                f"{1 - model / errors[best]} against {best}, the best of the five")
    inside = _mean([float(line["low"]) <= float(line["change"]) <= float(line["high"])
                    for line in lines])
    ctx.require(_close(far["inside"], inside),
                f"the range is said to have held {far['inside']} of the rows; it held {inside}")
    ranked = sorted(range(len(lines)), key=lambda i: (float(lines[i]["size"]), i))
    for group in far["groups"]:
        members = [i for place, i in enumerate(ranked)
                   if place * 5 // len(lines) == group["group"] - 1]
        ctx.require(group["n_rows"] == len(members)
                    and _close(group["actual"], _mean([actual[i] for i in members]))
                    and _close(group["predicted"], _mean([float(lines[i]["size"]) for i in members])),
                    f"fifth {group['group']} of the rows by the size expected is {group}; the "
                    f"file gives {len(members)} rows with a mean size of "
                    f"{_mean([actual[i] for i in members])}")
    head = result.series()["headline"]
    ctx.require(head["beats_simple_guess"] != "yes",
                "which way a made price goes is a coin's toss, and the value is said to be "
                "predicted better than a simple guess")


@check("moves.size_found", ["storms"], catches=["P26", "P32"],
       doc="where calm spells and storms follow each other, the size PredAlpha expects is "
           "better than the long-run average and the days it calls stormy move more, and it is "
           "no better than a model that has not seen the day can be")
def size_found(ctx):
    _, far, _, _ = _far(ctx, "storms")
    ctx.require_between(far["skill"], *BANDS["storms_skill"],
                        "skill of the size over the best simple guess")
    over = 1 - (far["rmse"] / far["simple_rmses"]["all_before"]) ** 2
    ctx.require_between(over, *BANDS["storms_over_average"], "skill of the size over the long-run average")
    fifths = far["groups"][4]["actual"] / far["groups"][0]["actual"]
    ctx.require_between(fifths, *BANDS["storms_fifths"],
                        "the stormiest fifth's mean size over the calmest fifth's")


@check("moves.no_size_skill_on_steady", ["steady"], catches=["P32"],
       doc="where every day is drawn alike, the size is not said to be predictable")
def no_size_skill_on_steady(ctx):
    _, far, _, _ = _far(ctx, "steady")
    ctx.require_between(far["skill"], *BANDS["steady"], "skill of the size on a steady price")
    ctx.require(far["beats_simple_guess"] != "yes",
                "a price whose days are all drawn alike is said to have a predictable size")


@check("moves.left_out_and_only_when_named", ["short_prices", "walk"], catches=["P28", "P33"],
       doc="on a series too short for it PredAlpha is left out and named, and how far is "
           "measured only where predalpha was named")
def left_out_and_only_when_named(ctx):
    result = Result(ctx, "short_prices")
    series = result.series()
    record = next((m for m in series["models"] if m["config"] == "predalpha-0"), None)
    ctx.require(record is not None, "predalpha was named and the models table has no predalpha-0")
    ctx.require(record["status"] == "failed" and "120" in (record["error"] or ""),
                f"200 rows: PredAlpha has said nothing before the first fold, and its record is "
                f"{record['status']}: {record['error']}")
    ctx.require(any(w["code"] == "model_failed" and "predalpha-0" in w["message"]
                    for w in result.doc["warnings"]), "no warning says predalpha-0 was left out")
    ctx.require(series["how_far"] is None
                and not (ctx.state["work"] / "short_prices" / "how_far.csv").exists(),
                "how far is given for a series PredAlpha said nothing of")
    plain = Result(ctx, "walk")
    ctx.require(plain.series()["how_far"] is None
                and not (ctx.state["work"] / "walk" / "how_far.csv").exists()
                and "predalpha" not in plain.doc["meta"]["versions"],
                "run walk names linear and forest, and PredAlpha ran all the same")


# ------------------------------------------------------------ what the caller sets (CP17)

def _of_family(series, family):
    return [m for m in series["models"] if m["family"] == family]


@check("params.only_asked_run", ["asked"], catches=["P34"],
       doc="the settings asked for run, every combination of them and no other, for a family of "
           "profile() and for sarima")
def only_asked_run(ctx):
    result = Result(ctx, "asked")
    series = result.series()
    linear = [m["params"] for m in _of_family(series, "linear")]
    ctx.require(linear == [{"alpha": 0.5}, {"alpha": 1.0}, {"alpha": 1.5}],
                f"linear.alpha=0.5:1.5:0.5 ran {linear}")
    orders = [(m["params"]["order"], m["params"]["seasonal_order"]) for m in _of_family(series, "sarima")]
    ctx.require(orders == [([1, 0, 0], [0, 1, 1, 12]), ([1, 1, 0], [0, 1, 1, 12])],
                f"p 1, d 0 to 1, q 0, P 0, D 1, Q 1 on a season of 12 ran {orders}")
    said = result.doc["input"]["params"]
    want = {"linear": {"alpha": [0.5, 1.0, 1.5]},
            "sarima": {"p": [1], "d": [0, 1], "q": [0], "P": [0], "D": [1], "Q": [1]}}
    ctx.require(said == want, f"input.params is {said}; the values that ran are {want}")


@check("folds.as_asked", ["asked", "seasonal"], catches=["P35"],
       doc="five folds where five are asked for, spread evenly between the first and the last of "
           "the usual three, and the same rows held out")
def folds_as_asked(ctx):
    asked, usual = Result(ctx, "asked"), Result(ctx, "seasonal")
    ends = asked.series()["cv"]["fold_training_rows"]
    scored = {len(m["fold_skills"]) for m in asked.series()["models"] if m["status"] == "fitted"}
    ctx.require(asked.doc["input"]["folds"] == 5 and len(ends) == 5 and scored == {5},
                f"--folds 5: input.folds is {asked.doc['input']['folds']}, the folds end at {ends}, "
                f"and the models have {scored} fold scores")
    gaps = [b - a for a, b in zip(ends, ends[1:])]
    ctx.require(min(gaps) > 0 and max(gaps) - min(gaps) <= 1, f"the folds end at {ends}")
    cut = asked.series()["training_rows"]
    ctx.require(ends[-1] + 2 <= cut, f"a fold reaches the holdout: {ends}, held out from {cut}")
    ctx.require(cut == usual.series()["training_rows"] and usual.doc["input"]["folds"] == 3
                and len(usual.series()["cv"]["fold_training_rows"]) == 3,
                "with nothing said there are three folds and the same rows held out")


@check("params.orders_fitted", ["asked_orders"], catches=["P36"],
       doc="the SARIMA fitted is the one asked for: its forecast is that of statsmodels, given the "
           "same orders and the same constant")
def orders_fitted(ctx):
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    result = Result(ctx, "asked_orders")
    series = result.series()
    ctx.require(series["headline"]["model"] == "sarima-0",
                f"{series['headline']['model']} was chosen on a series this SARIMA fits")
    values = [v for _, v in result.values()]
    centre = _mean(values)
    spread = math.sqrt(_mean([(v - centre) ** 2 for v in values]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = SARIMAX([(v - centre) / spread for v in values], order=(1, 0, 0),
                         seasonal_order=(0, 1, 1, 12), trend="c").fit(disp=0, maxiter=1000)
        theirs = [float(v) * spread + centre for v in fitted.forecast(6)]
    for made, value in zip(result.forecast, theirs):
        ctx.require(abs(float(made["forecast"]) - value) < 0.02 * spread,
                    f"step {made['step']}: the tool says {made['forecast']}; statsmodels, with the "
                    f"orders (1, 0, 0) and (0, 1, 1, 12) and a constant, says {value}")


@check("folds.move_no_verdict", ["near_ahead", "near_ahead_folds", "near_ahead_ten"],
       catches=["P37"],
       doc="a column close to the next value is judged by the leak screen the same, by the same "
           "number, whatever number of folds compares the models")
def folds_move_no_verdict(ctx):
    said = []
    for name in ("near_ahead", "near_ahead_folds", "near_ahead_ten"):
        result = Result(ctx, name)
        said.append([(w["code"], w["message"]) for w in result.doc["warnings"]
                     if w["column"] == "early"])
        roles = {c["name"]: (c["role"], c["leak_rule"]) for c in result.doc["columns"]}
        said[-1].append(roles["early"])
    ctx.require(len(said[0]) > 1, "`early` is the next value with a little noise, and nothing "
                                  "names it")
    ctx.require(said[0] == said[1] == said[2],
                f"with three folds the screen says {said[0]}; with two, {said[1]}; with ten, "
                f"{said[2]}: it has folds of its own")


@check("moves.settings_reach_it", ["storms_asked"], catches=["P38", "P40"],
       doc="each setting of PredAlpha asked for is the one that runs, and how far is said by the one "
           "whose sizes came closest on the rows before the holdout, never on the holdout")
def settings_reach_it(ctx):
    import numpy as np
    from predalpha import PredAlpha, Settings

    result, far, lines, values = _far(ctx, "storms_asked")
    # On this series the last of the three is the best of them before the holdout and the
    # worst on it, and the second the other way about.
    lives = [(60.0, 250.0, 1000.0), (1000.0, 4000.0), (60.0,)]
    ran = [m["params"] for m in _of_family(result.series(), "predalpha")]
    ctx.require(ran == [{"shrinkage": 200.0, "memory_half_lives": list(v)} for v in lives],
                f"the settings that ran are {ran}")
    changes = np.array(_changes(values, "percent"))
    cut = len(values) - math.ceil(len(values) / 4)
    first = result.series()["cv"]["fold_training_rows"][0]
    said, before = [], []
    for pair in lives:
        model = PredAlpha(["market"], questions=(),
                          settings=Settings(shrinkage=200.0, memory_half_lives=pair))
        sizes = []
        for origin in range(len(values)):
            if origin:
                model.update(changes[origin - 1:origin])
            sizes.append(float(model.forecast().scenarios.average(np.abs)[0]))
        said.append(sizes)
        before.append(float(_mean([(sizes[t] - abs(changes[t])) ** 2
                                   for t in range(first - 1, cut - 1)])))
    best = min(range(3), key=before.__getitem__)
    ctx.require(far["model"] == f"predalpha-{best}",
                f"how far is said by {far['model']}; before the holdout the sizes of predalpha-{best} "
                f"came closest (mean squared errors {before})")
    for line in lines:
        row = int(line["row"])
        ctx.require(_close(float(line["size"]), said[best][row - 1]),
                    f"row {row}: the size written is {line['size']}; PredAlpha with the setting "
                    f"{lives[best]} says {said[best][row - 1]}")


@check("svm.rows_drawn_named", ["drawn", "drew_none"], catches=["P39"],
       doc="a support vector machine that used a draw of its rows says so, and one that used them "
           "all does not")
def rows_drawn_named(ctx):
    drawn, whole = Result(ctx, "drawn"), Result(ctx, "drew_none")
    told = [w["message"] for w in drawn.doc["warnings"] if w["code"] == "svm_rows_drawn"]
    ctx.require(len(told) == 1 and "100" in told[0] and "max_rows" in told[0],
                f"600 rows, at most 100 of them in a fit, and the warnings that say so are {told}")
    ctx.require("svm_rows_drawn" not in _codes(whole.doc), "every row was used, and a draw is named")


@check("params.unused_stops", ["unused"], catches=["P41"],
       doc="a parameter of a family that does not run stops the call")
def unused_stops(ctx):
    said = _stopped(ctx, "unused", "input_error")
    ctx.require("sarima" in said and "models" in said, f"the message is {said[-300:]}")


# ------------------------------------------------------------ the broken copies

FAULTS = {
    "P1": ("the forecast starts from the last training row, not from the last row", "ahead.py",
           "    last = np.array([plan.n_rows - 1])\n", "    last = np.array([plan.cut - 1])\n"),
    "P2": ("a model of step h is fitted on targets h + 1 rows later", "series.py",
           "            change = self.y[fit_rows + step] - self.y[fit_rows]\n",
           "            change = self.y[np.minimum(fit_rows + step + 1, len(self.y) - 1)] - "
           "self.y[fit_rows]\n"),
    "P3": ("the holdout is the latest tenth, not the latest quarter", "series.py",
           "    cut = n_rows - (-(-n_rows // 4))\n    last = ",
           "    cut = n_rows - (-(-n_rows // 10))\n    last = "),
    "P4": ("skill is measured against the training mean alone", "series.py",
           "    names = list(guess_mse)\n", "    names = ['training_mean']\n"),
    "P5": ("the headline is the best step's skill, not the mean of the steps", "series.py",
           "    return float(np.mean(known)) if known else None\n",
           "    return float(np.max(known)) if known else None\n"),
    "P6": ("the season is worked out and never used", "ahead.py",
           '    return season, "spacing" if spacing["regular"] else "none", None\n',
           '    return 1, "spacing" if spacing["regular"] else "none", None\n'),
    "P7": ("the past a model reads holds the next value", "series.py",
           "        latest = self.y[origins]\n        changes = [latest - ",
           "        latest = self.y[origins]\n        ahead = self.y[np.minimum(origins + 1, "
           "len(self.y) - 1)]\n        changes = [ahead - "),
    "P8": ("the other columns are read on the predicted row", "series.py",
           "known = self.columns ", "known = self.columns.shift(-step) "),
    "P9": ("the other columns are never given to a model", "series.py",
           "[:2 if has_columns else 1]", "[:1]"),
    "P10": ("the chosen model is fitted on every row before the holdout is scored", "ahead.py",
            "            predicted = runner.predict(configs[index], plan.cut, origins, steps)\n",
            "            predicted = runner.predict(configs[index], plan.n_rows, origins, steps)\n"),
    "P11": ("the columns are not screened for later values", "ahead.py",
            "    if not kinds:\n        return found\n    cut = plan.cut\n",
            "    return found\n    cut = plan.cut\n"),
    "P12": ("the worst configuration on the folds is used", "series.py",
            '                                         -(records[i]["cv_skill"] or 0.0), i))\n',
            '                                         (records[i]["cv_skill"] or 0.0), i))\n'),
    "P13": ("the SARIMA parameters are never estimated: its starting values are used",
            "sarima.py", "maxiter=self.max_iter, cov_type", "maxiter=0, cov_type"),
    "P14": ("the rows of all series are read as one", "ahead.py",
            "np.flatnonzero(codes == code))", "np.flatnonzero((codes == code) | (codes == codes[0])"
            " & (keys < keys[len(keys) // 2])))"),
    "P15": ("repeated timestamps go ahead in silence", "ahead.py",
            "        if same:\n", "        if same and False:\n"),
    "P16": ("any number of series is taken", "ahead.py",
            "        if len(found) > MAX_SERIES:\n", "        if len(found) > 1000:\n"),
    "P17": ("the range is half as wide as the errors", "ahead.py",
            "    low, high = engine.error_range(actual - predicted, steps)\n",
            "    low, high = engine.error_range((actual - predicted) / 2, steps)\n"),
    "P18": ("a series too short for the steps asked is judged on what is left", "series.py",
            "    return min(n_holdout - MIN_ORIGINS + 1,", "    return max(n_holdout - 2,"),
    "P19": ("the result depends on the number of threads asked for", "ahead.py",
            '                part["name"], part["y"], part["rows"],',
            '                part["name"], part["y"] * (1 + 1e-9 * n_jobs), part["rows"],'),
    "P20": ("the libraries are loaded after their threads are limited: the first call of a "
            "process computes on every core", "ahead.py",
            "    started = time.perf_counter()\n    _load_libraries(families)\n",
            "    started = time.perf_counter()\n"),
    "P21": ("the leak screen reads a column against later values alone, not later changes",
            "ahead.py", "            for change, shares in changes]\n",
            "            for change, shares in changes[:0]]\n"),
    "P22": ("the calendar is read in UTC, whatever clock the table is written in", "spacing.py",
            "    local = keys if local is None else np.asarray(local)\n", "    local = keys\n"),
    "P23": ("the range is the ranks of the errors however few stretches the holdout holds",
            "series.py", "    few = stretches < MIN_STRETCHES\n", "    few = stretches < 0\n"),
    "P24": ("an interval is given on two blocks", "series.py",
            "MIN_BLOCKS = 4 ", "MIN_BLOCKS = 2 "),
    # How far, and the predalpha family (D103 to D107).
    "P25": ("how far is scored against the long-run average alone, not the best of five guesses",
            "moves.py", "    known = [key for key in SIZE_GUESSES if np.all(np.isfinite(guesses[key]))]\n",
            '    known = ["all_before"]\n'),
    "P26": ("the size set against a row is the one PredAlpha gave after it had seen that row",
            "moves.py", "    actual, said = np.abs(change), moves.size[origins]\n",
            "    actual, said = np.abs(change), moves.size[held]\n"),
    "P27": ("changes are read as percentages whatever the series holds", "moves.py",
            "    return PERCENT if float(np.min(y[:cut])) > 0 else DIFFERENCE\n",
            "    return PERCENT\n"),
    "P28": ("before PredAlpha has anything to say it is taken to expect no change", "moves.py",
            "            self.said[origin] = said.change[0], size, said.low[0], said.high[0]\n",
            "            self.said[origin] = np.nan_to_num([said.change[0], size, said.low[0], "
            "said.high[0]])\n"),
    "P29": ("the next row is forecast by PredAlpha as it stood at the end of the training rows",
            "moves.py", "    last = plan.n_rows - 1\n", "    last = plan.cut - 1\n"),
    "P30": ("how far is measured on training rows as well as the holdout", "moves.py",
            "    held = np.arange(plan.cut, plan.n_rows) ",
            "    held = np.arange(plan.cut - plan.cut // 4, plan.n_rows) "),
    "P31": ("a row counts as inside the range when it is above the low, whatever the high",
            "moves.py",
            "    inside = (change >= moves.low[origins]) & (change <= moves.high[origins])\n",
            "    inside = change >= moves.low[origins]\n"),
    "P32": ("the size is that of the change PredAlpha expects, not the size it expects of the "
            "change", "moves.py",
            "            size = said.scenarios.average(np.abs)[0]\n",
            "            size = abs(said.change[0])\n"),
    "P33": ("how far is measured whether or not predalpha was named", "ahead.py",
            "    if walks:\n",
            '    walks = walks or {"predalpha-0": runner.walk()}\n    if walks:\n'),
    # The caller's parameters and folds (CP17; D108 to D112).
    "P34": ("params is written to input.params and not applied: the usual settings run", "series.py",
            "    asked = asked or {}\n", "    asked = {}\n"),
    "P35": ("folds is written to input.folds and three folds run all the same", "ahead.py",
            "        plan = engine.make_plan(n, steps, used, folds)\n",
            "        plan = engine.make_plan(n, steps, used)\n"),
    "P36": ("the orders asked for are listed, and one that never changes is fitted", "sarima.py",
            '        self.order = tuple(int(n) for n in params["order"])\n',
            "        self.order = (0, 0, 1)\n"),
    "P37": ("the leak screen reads the folds the caller asked for, not its own three", "series.py",
            "_fold_ends(first, last, N_FOLDS))\n", "_fold_ends(first, last, n_folds))\n"),
    "P38": ("of several settings of PredAlpha, the one that did best on the holdout says how far",
            "ahead.py", "moves.closest_in_size(walks, plan.fold_ends[0], plan.cut)",
            "moves.closest_in_size(walks, plan.cut, plan.n_rows)"),
    "P39": ("a fit of the svm used a draw of its rows and nothing says so", "ahead.py",
            "    if drawn is not None:\n", "    if False:\n"),
    "P40": ("PredAlpha's settings are listed and never reach it", "moves.py",
            "settings=Settings(**(given or {}))", "settings=Settings()"),
    "P41": ("a parameter of a family that does not run is dropped in silence", "params.py",
            "        if family not in families:\n", "        if False:\n"),
}


def copy_package(tmp, fault=None):
    """The package beside this folder in a folder of its own, with one fault put in."""
    target = Path(tmp) / "predictable_professor"
    shutil.copytree(APPLICATION, target, ignore=shutil.ignore_patterns("__pycache__"))
    if fault is not None:
        _, file, line, instead = FAULTS[fault]
        text = (target / file).read_text(encoding="utf-8")
        if text.count(line) != 1:
            raise HarnessError(f"fault {fault}: its line is found {text.count(line)} times in "
                               f"{file}, expected once; bring FAULTS up to date")
        (target / file).write_text(text.replace(line, instead), encoding="utf-8", newline="\n")
    return target


@gate.good_fixture
def good(tmp):
    return copy_package(tmp)


def _broken(fault):
    def build(tmp):
        return copy_package(tmp, fault)
    build.__name__ = f"broken_{fault}"
    return build


for _fault, (_what, *_rest) in FAULTS.items():
    gate.failure_mode(_fault, _what)(_broken(_fault))


if __name__ == "__main__":
    gate.main()
