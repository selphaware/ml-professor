"""How often `yes` is said of a random walk, which nothing can predict (D102). The default
families unless some are named.
    python docs/measurements/CP15/false_yes.py ROWS STEPS SEEDS [FAMILY,...]
"""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from mlprofessor import forecast  # noqa: E402

warnings.simplefilter("ignore")

n, steps, seeds = map(int, sys.argv[1:4])
families = sys.argv[4].split(",") if len(sys.argv) > 4 else None
said, began = {"yes": 0, "unclear": 0, "no": 0}, time.time()
for seed in range(seeds):
    y = np.cumsum(np.random.default_rng([seed, n, steps, 7]).normal(size=n))
    head = forecast(pd.DataFrame({"t": np.arange(n), "y": y}), "y", "t", steps=steps, n_jobs=1,
                    models=families).to_dict()["series"][0]["headline"]
    said[head["beats_simple_guess"]] += 1
print(n, "rows,", steps, "steps,", families or "default families", said, f"{time.time() - began:.0f}s", flush=True)
