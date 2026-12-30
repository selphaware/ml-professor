"""The same tables: a fixed gamma of 0.01 and 0.1 beside 'scale', and the time at 5,000 rows."""
import glob, json, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
from svm_grid import load, auc
warnings.simplefilter("ignore")
K = [("rbf", C, g) for C in (1, 10, 100) for g in (0.001, 0.01, 0.1)]
def one(path):
    name = path.split("/")[-1].split(".")[0]
    X, y, Xt, yt, classify = load(path)
    out = {"table": name, "task": "classes" if classify else "number", "rows": len(y), "skill": {}, "seconds": {}}
    with threadpool_limits(1):
        for kernel, C, g in K:
            t0 = time.perf_counter()
            if classify:
                m = SVC(kernel=kernel, C=C, gamma=g, max_iter=5_000_000).fit(X, y); s = auc(yt, m.decision_function(Xt), np.unique(y))
            else:
                mu, sd = y.mean(), y.std()
                m = SVR(kernel=kernel, C=C, gamma=g, max_iter=5_000_000).fit(X, (y - mu) / sd)
                s = 1 - np.mean((m.predict(Xt) * sd + mu - yt) ** 2) / np.mean((yt - mu) ** 2)
            out["skill"][f"{kernel}|{C}|={g}"] = float(s); out["seconds"][f"{kernel}|{C}|={g}"] = time.perf_counter() - t0
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        res = list(pool.map(one, sorted(glob.glob("/home/claude/work/pmlb/*.tsv.gz"))))
    json.dump(res, open("svm_fixed.json", "w"))
