"""Which six settings of a support vector machine cover public tables best.

Each table: up to 2,000 rows to fit, up to 3,000 to score, features standardised on the
fit's rows, a regression's target standardised too. Every setting of a wide grid is scored
(2 x AUC - 1, its mean over the classes with three or more, or 1 - MSE / MSE of the mean).
"""
import glob, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
warnings.simplefilter("ignore")

KERNELS = [("rbf", C, g) for C in (0.1, 1, 10, 100) for g in (0.1, 0.3, 1, 3)] + [("linear", C, 1) for C in (0.01, 0.1, 1)] + \
          [("poly", C, 1) for C in (0.1, 1, 10)] + [("sigmoid", C, 1) for C in (0.1, 1)]

def load(path, seed=0):
    t = pd.read_csv(path, sep="\t")
    y = t.pop("target").to_numpy()
    X = t.to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(y))
    n = min(2000, int(0.6 * len(y)))
    fit, test = rows[:n], rows[n:n + 3000]
    mean, sd = X[fit].mean(0), X[fit].std(0); sd[sd == 0] = 1
    X = (X - mean) / sd
    classify = np.issubdtype(y.dtype, np.integer) and len(np.unique(y)) <= 30 and "_SWD" not in path or path.split("/")[-1].split(".")[0] in ("letter",)
    return X[fit], y[fit], X[test], y[test], classify

def auc(y, d, classes):
    if len(classes) == 2:
        return 2 * roc_auc_score(y == classes[1], d) - 1
    return float(np.mean([2 * roc_auc_score(y == c, d[:, i]) - 1 for i, c in enumerate(classes)]))

def one(path):
    name = path.split("/")[-1].split(".")[0]
    X, y, Xt, yt, classify = load(path)
    out = {"table": name, "rows": len(y), "cols": X.shape[1], "task": "classes" if classify else "number", "skill": {}, "seconds": {}}
    scale = 1 / (X.shape[1] * X.var())
    with threadpool_limits(1):
        for kernel, C, g in KERNELS:
            t0 = time.perf_counter()
            if classify:
                classes = np.unique(y)
                m = SVC(kernel=kernel, C=C, gamma=scale * g, max_iter=5_000_000).fit(X, y)
                s = auc(yt, m.decision_function(Xt), classes)
            else:
                mu, sd = y.mean(), y.std()
                m = SVR(kernel=kernel, C=C, gamma=scale * g, max_iter=5_000_000).fit(X, (y - mu) / sd)
                s = 1 - np.mean((m.predict(Xt) * sd + mu - yt) ** 2) / np.mean((yt - mu) ** 2)
            out["skill"][f"{kernel}|{C}|{g}"] = float(s)
            out["seconds"][f"{kernel}|{C}|{g}"] = time.perf_counter() - t0
    return out

if __name__ == "__main__":
    paths = sorted(glob.glob("/home/claude/work/pmlb/*.tsv.gz"))
    with ProcessPoolExecutor(2) as pool:
        res = []
        for r in pool.map(one, paths):
            res.append(r)
            best = max(r["skill"], key=r["skill"].get)
            print(f"{r['table']:26s} {r['task']:8s} {r['rows']:5d}x{r['cols']:<3d} best {best:14s} {r['skill'][best]:.3f}  C1/scale {r['skill']['rbf|1|1']:.3f}  linear {r['skill']['linear|1|1']:.3f}  slowest {max(r['seconds'].values()):.1f}s", flush=True)
    json.dump(res, open("svm_grid.json", "w"), indent=1)
