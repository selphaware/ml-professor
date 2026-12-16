"""Candidate settings for the neural network family (D67, D75): time and iterations of one fit.
One thread (the tool holds BLAS to one thread), features standardised, pinned libraries."""
import sys, time, json, warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.exceptions import ConvergenceWarning

def table(n, p, task, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    k = max(3, p // 5)
    lin = X[:, :k] @ rng.normal(size=k) / np.sqrt(k)
    non = np.sin(2 * X[:, 0]) * X[:, 1] + (X[:, 2] > 0.5) * X[:, 3]          # what a linear model cannot fit
    s = lin + non + rng.normal(size=n)
    y = (s > np.median(s)).astype(int) if task == "clf" else 1000.0 + 250.0 * s  # a raw, large-scale regression target
    return X, y

def score(task, est, X, y, scale=None):
    if task == "clf":
        return 2 * roc_auc_score(y, est.predict_proba(X)[:, 1]) - 1
    pred = est.predict(X)
    if scale is not None:
        pred = pred * scale[1] + scale[0]
    return 1 - mean_squared_error(y, pred) / np.var(y)

CONFIGS = [
    ("h32", dict(hidden_layer_sizes=(32,), alpha=1e-4)),
    ("h100", dict(hidden_layer_sizes=(100,), alpha=1e-4)),
    ("h100_a0.01", dict(hidden_layer_sizes=(100,), alpha=1e-2)),
    ("h64x32", dict(hidden_layer_sizes=(64, 32), alpha=1e-4)),
]
STOPS = [("loss_plateau", dict(early_stopping=False)), ("early_stopping", dict(early_stopping=True))]
rows = []
sizes = [tuple(int(v) for v in a.split("x")) for a in sys.argv[2].split(",")]
with threadpool_limits(limits=1):
    for task in sys.argv[1].split(","):
        for n, p in sizes:
            X, y = table(n, p, task, 0)
            cut = int(0.75 * n)
            Xtr, Xho, ytr, yho = X[:cut], X[cut:], y[:cut], y[cut:]
            mu, sd = (ytr.mean(), ytr.std()) if task == "reg" else (0.0, 1.0)
            # yardsticks
            for name, est in (("linear", LogisticRegression(max_iter=1000) if task == "clf" else Ridge()),
                              ("boosting", (HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor)(early_stopping=False, random_state=0))):
                t = time.perf_counter(); est.fit(Xtr, ytr); dt = time.perf_counter() - t
                rows.append(dict(task=task, n=n, p=p, config=name, stop="", target="raw", seconds=round(dt, 2), n_iter=None, hit_cap=None, holdout_skill=round(float(score(task, est, Xho, yho)), 4)))
                print(rows[-1], flush=True)
            for cname, cfg in CONFIGS:
                for sname, stop in STOPS:
                    for target in (("raw", "standardised") if task == "reg" else ("raw",)):
                        cls = MLPClassifier if task == "clf" else MLPRegressor
                        est = cls(max_iter=1000, random_state=0, **cfg, **stop)
                        yfit = (ytr - mu) / sd if target == "standardised" else ytr
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            t = time.perf_counter(); est.fit(Xtr, yfit); dt = time.perf_counter() - t
                        hit = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                        sk = score(task, est, Xho, yho, (mu, sd) if target == "standardised" else None)
                        rows.append(dict(task=task, n=n, p=p, config=cname, stop=sname, target=target, seconds=round(dt, 2), n_iter=int(est.n_iter_), hit_cap=hit, holdout_skill=round(float(sk), 4)))
                        print(rows[-1], flush=True)
json.dump(rows, open(sys.argv[3], "w"), indent=1)
