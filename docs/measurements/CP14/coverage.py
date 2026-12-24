"""How often the value that came lay between `low` and `high`: made series, 60 seeds, with
the next six values kept back. Four in five is what the range is built to hold.
    python docs/measurements/CP14/coverage.py > docs/measurements/CP14/coverage.txt
"""
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "verify"), str(ROOT)]
import pandas as pd  # noqa: E402

import forecast_check as gate  # noqa: E402

CASES = {"seasonal, 120 rows": (gate.make_seasonal, 120), "seasonal, 300 rows": (gate.make_seasonal, 300),
         "random walk, 120 rows": (gate.make_walk, 120), "random walk, 600 rows": (gate.make_walk, 600)}


def one(job):
    import mlprofessor

    name, seed = job
    make, n = CASES[name]
    header, rows = make(random.Random(f"coverage-{seed}"), n + 6)
    table = pd.DataFrame(rows, columns=header)[header[:2]]
    made = mlprofessor.forecast(table.head(n), header[1], header[0], steps=6,
                                models=["linear", "sarima"], n_jobs=1).forecast
    came = table[header[1]].to_numpy()[n:]
    return name, [bool(lo <= v <= hi) for lo, v, hi in zip(made["low"], came, made["high"])]


if __name__ == "__main__":
    found = {name: [] for name in CASES}
    with ProcessPoolExecutor(2) as pool:
        for name, inside in pool.map(one, [(n, s) for n in CASES for s in range(60)]):
            found[name].append(inside)
    print("series                   all steps   step 1 ... step 6   (60 series each)")
    for name, rows in found.items():
        steps = [sum(r[k] for r in rows) / len(rows) for k in range(6)]
        print(f"{name:24s} {sum(steps) / 6:8.0%}    " + "  ".join(f"{s:4.0%}" for s in steps))
