"""Pilot for `network_rare`: one network fit per configuration, good rule against F57, by
the reference's own _Network, on candidate constructions. Holdout skill = 2 AUC - 1."""
import sys, json, warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/home/claude/ml-professor/verify/reference")
from mlprofessor import core

def table(n, shift, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    p = 0.4 / (1 + np.exp(-(2 * X[:, 0] - X[:, 1] - shift)))
    return X, (rng.random(n) < p).astype(int)

out = {}
with threadpool_limits(limits=1), warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for n, shift in [(2000, 1.5), (3000, 1.5), (3000, 3.0)]:
        rows = []
        for seed in range(8):
            X, y = table(n, shift, seed); cut = int(0.75 * n)
            lin = 2 * roc_auc_score(y[cut:], LogisticRegression().fit(X[:cut], y[:cut]).predict_proba(X[cut:])[:, 1]) - 1
            res = {"share": round(float(y.mean()), 3), "linear": round(lin, 3)}
            for rule in (None, "F57"):
                core.BROKEN = rule
                sk = []
                for hid in ((100,), (32,), (64, 32)):
                    m = core._Network(True, hid, 0.0001, 0, 1000).fit(X[:cut], y[:cut])
                    sk.append(round(2 * roc_auc_score(y[cut:], m.predict_proba(X[cut:])[:, 1]) - 1, 3))
                res["good" if rule is None else "F57"] = sk
            rows.append(res); print(n, shift, res, flush=True)
        out[f"{n}_{shift}"] = rows
json.dump(out, open("/home/claude/scratch/cp13_judge/d93/pilot.json", "w"), indent=1)
