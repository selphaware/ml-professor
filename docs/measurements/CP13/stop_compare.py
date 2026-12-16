"""The stopping rule put to the owner on 2026-12-16: the tables of mlp_time.py, three settings."""
import sys, time, json, warnings, numpy as np
sys.path.insert(0, ".")
from mlp_funcs import table, score
from threadpoolctl import threadpool_limits
from sklearn.neural_network import MLPClassifier, MLPRegressor
warnings.simplefilter("ignore")
SET = {"B: early, patience 10, lr 0.001": dict(early_stopping=True, n_iter_no_change=10),
       "A: early, patience 30, lr 0.01": dict(early_stopping=True, n_iter_no_change=30, learning_rate_init=0.01)}
rows = []
with threadpool_limits(limits=1):
    for task in ("clf", "reg"):
        for n, p in ((5000, 20), (20000, 50)):
            X, y = table(n, p, task, 0); cut = int(0.75 * n)
            Xtr, Xho, ytr, yho = X[:cut], X[cut:], y[:cut], y[cut:]
            mu, sd = (ytr.mean(), ytr.std()) if task == "reg" else (0.0, 1.0)
            for name, kw in SET.items():
                for hid in ((100,), (32,), (64, 32)):
                    cls = MLPClassifier if task == "clf" else MLPRegressor
                    t = time.perf_counter()
                    m = cls(hidden_layer_sizes=hid, max_iter=1000, random_state=0, **kw).fit(Xtr, (ytr - mu) / sd if task == "reg" else ytr)
                    dt = time.perf_counter() - t
                    sk = score(task, m, Xho, yho, (mu, sd) if task == "reg" else None)
                    rows.append(dict(task=task, n=n, p=p, setting=name, hidden=list(hid), seconds=round(dt, 2), passes=int(m.n_iter_), holdout_skill=round(float(sk), 4)))
                    print(rows[-1], flush=True)
json.dump(rows, open("stop_compare.json", "w"), indent=1)
