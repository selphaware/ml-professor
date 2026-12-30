"""The lasso family: skill and time of each strength, on the public tables, as they are and with 40 noise columns."""
import glob, json, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
from svm_grid import load, auc
warnings.simplefilter("ignore")
A = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3); C = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0)
def one(job):
    path, wide = job
    name = path.split("/")[-1].split(".")[0]
    X, y, Xt, yt, classify = load(path)
    if wide:
        rng = np.random.default_rng(5); k = min(300, len(y)); X, y = X[:k], y[:k]
        X = np.hstack([X, rng.normal(size=(len(X), 40))]); Xt = np.hstack([Xt, rng.normal(size=(len(Xt), 40))])
        if classify and min(np.unique(y, return_counts=True)[1]) < 5: return None
    out = {"table": name + ("+noise" if wide else ""), "task": "classes" if classify else "number", "rows": len(y), "cols": X.shape[1], "skill": {}, "seconds": {}, "iter": {}}
    classes = np.unique(y)
    if classify and len(np.unique(yt)) != len(classes): return None
    with threadpool_limits(1):
        for v in (C if classify else A):
            t0 = time.perf_counter()
            if classify:
                m = LogisticRegression(l1_ratio=1.0, solver="saga", C=v, max_iter=1000, random_state=0).fit(X, y)
                p = m.predict_proba(Xt); s = auc(yt, p[:, 1] if len(classes) == 2 else p, classes); it = int(np.max(m.n_iter_))
            else:
                mu, sd = y.mean(), y.std(); m = Lasso(alpha=v, max_iter=1000).fit(X, (y - mu) / sd)
                s = 1 - np.mean((m.predict(Xt) * sd + mu - yt) ** 2) / np.mean((yt - mu) ** 2); it = int(m.n_iter_)
            out["skill"][str(v)] = float(s); out["seconds"][str(v)] = time.perf_counter() - t0; out["iter"][str(v)] = it
        if classify:
            r = max(auc(yt, (lambda p: p[:, 1] if len(classes) == 2 else p)(LogisticRegression(C=c, max_iter=1000).fit(X, y).predict_proba(Xt)), classes) for c in (1, .001, .01, .1, 10, 100))
        else:
            mu = y.mean(); r = max(1 - np.mean((Ridge(alpha=a).fit(X, y).predict(Xt) - yt) ** 2) / np.mean((yt - mu) ** 2) for a in (1, .01, .1, 10, 100, 1000))
    out["linear"] = float(r)
    return out
if __name__ == "__main__":
    jobs = [(p, w) for p in sorted(glob.glob("/home/claude/work/pmlb/*.tsv.gz")) for w in (False, True)]
    with ProcessPoolExecutor(2) as pool:
        res = [r for r in pool.map(one, jobs) if r]
    json.dump(res, open("lasso_grid.json", "w"))
    for r in res:
        b = max(r["skill"], key=r["skill"].get)
        print(f"{r['table']:34s} {r['task']:8s} {r['rows']:5d}x{r['cols']:<3d} best {b:7s} {r['skill'][b]:.3f} | linear family {r['linear']:.3f} | slowest {max(r['seconds'].values()):.1f}s | iterations {list(r['iter'].values())}")
