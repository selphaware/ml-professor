"""What the rows of a fit are worth: skill and seconds at 1,000 to 10,000 rows (one thread)."""
import json, time, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
from svm_grid import auc
warnings.simplefilter("ignore")
GRID = [(1, "scale"), (10, "scale"), (10, 0.1), (10, 0.01), (100, 0.01), (100, 0.001)]
def one(name):
    t = pd.read_csv(f"/home/claude/work/pmlb/{name}.tsv.gz", sep="\t"); y = t.pop("target").to_numpy(); X = t.to_numpy(float)
    rows = np.random.default_rng(1).permutation(len(y)); test = rows[-4000:]; out = []
    classify = np.issubdtype(y.dtype, np.integer) and len(np.unique(y)) <= 30
    with threadpool_limits(1):
        for n in (1000, 2000, 5000, 10000):
            if n > len(y) - 4000: break
            fit = rows[:n]; m, s = X[fit].mean(0), X[fit].std(0); s[s == 0] = 1
            A, B = (X[fit] - m) / s, (X[test] - m) / s
            best, sec = -9, []
            for C, g in GRID:
                t0 = time.perf_counter()
                if classify:
                    e = SVC(C=C, gamma=g).fit(A, y[fit]); k = auc(y[test], e.decision_function(B), np.unique(y))
                else:
                    mu, sd = y[fit].mean(), y[fit].std(); e = SVR(C=C, gamma=g).fit(A, (y[fit] - mu) / sd)
                    k = 1 - np.mean((e.predict(B) * sd + mu - y[test]) ** 2) / np.mean((y[test] - mu) ** 2)
                sec.append(time.perf_counter() - t0); best = max(best, k)
            out.append((n, round(float(best), 3), round(sum(sec), 1), round(max(sec), 1)))
    return name, out
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for name, out in pool.map(one, ["adult", "magic", "letter", "215_2dplanes", "344_mv", "537_houses", "574_house_16H", "564_fried"]):
            print(f"{name:14s}", "  ".join(f"{n}: skill {k} in {s}s (slowest {m}s)" for n, k, s, m in out), flush=True)
