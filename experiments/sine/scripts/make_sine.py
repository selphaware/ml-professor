"""Build a synthetic table whose target is a sine of one feature, with a known answer.

y = sin(x) + e, where x ~ Uniform(0, 2*pi*PERIODS) and e ~ Normal(0, SIGMA).
Five other columns are drawn independently of y and carry nothing.

Because x covers whole periods, Var(sin x) = 0.5, so the best skill any model can
have against the training-mean baseline is 0.5 / (0.5 + SIGMA**2). The script
writes that ceiling to build_info.json beside the table.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 3000
PERIODS = 4
SIGMA = 0.3
NOISE_COLS = 4
CATEGORIES = ["a", "b", "c", "d"]


def build(seed):
    """Return the table for one seed."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi * PERIODS, N_ROWS)
    table = {"x": x}
    for i in range(1, NOISE_COLS + 1):
        table[f"noise_{i}"] = rng.normal(0.0, 1.0, N_ROWS)
    table["noise_cat"] = rng.choice(CATEGORIES, N_ROWS)
    table["y"] = np.sin(x) + rng.normal(0.0, SIGMA, N_ROWS)
    return pd.DataFrame(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="folder for the CSV")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"sine_seed{args.seed}.csv"
    # A fixed line ending, so the file and its SHA-256 are the same on Windows and Linux.
    build(args.seed).to_csv(path, index=False, lineterminator="\n")

    info = {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed": args.seed,
        "rows": N_ROWS,
        "formula": "y = sin(x) + Normal(0, sigma)",
        "x_range": [0.0, 2 * np.pi * PERIODS],
        "periods": PERIODS,
        "sigma": SIGMA,
        "signal_columns": ["x"],
        "noise_columns": [f"noise_{i}" for i in range(1, NOISE_COLS + 1)] + ["noise_cat"],
        "skill_ceiling": 0.5 / (0.5 + SIGMA ** 2),
    }
    (args.out / f"build_info_seed{args.seed}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
