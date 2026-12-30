import sys, time, warnings; sys.path.insert(0, "/home/claude/ml-professor"); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import mlprofessor
rng = np.random.default_rng(0); n = 500
t = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=n, freq="h"), "y": np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(size=n) * .3})
for given in ({"p": 1}, {"p": 1, "P": 1, "D": 0, "Q": 1}, {"p": 2, "q": 2, "P": 2, "D": 0, "Q": 1}):
    a = time.perf_counter()
    r = mlprofessor.forecast(t, "y", "t", steps=3, models=["sarima"], params={"sarima": given}, folds=2)
    print(given, f"{time.perf_counter() - a:.1f}s", [(m["config"], m["status"]) for m in r.to_dict()["series"][0]["models"] if m["family"] == "sarima"], flush=True)
