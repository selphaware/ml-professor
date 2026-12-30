"""What a fit that is stopped after so many steps is worth, beside the same fit with no limit."""
import sys, time, warnings
import numpy as np
from sklearn.svm import SVC, SVR
from sklearn.metrics import roc_auc_score
warnings.simplefilter("ignore")
def data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 20)); s = 0.6 * X[:, 0] - 0.4 * X[:, 1] ** 2 + 0.3 * X[:, 2] + rng.normal(size=n)
    return X, s
for kind, C, n in (("class", 1000, 1000), ("number", 1000, 1000), ("class", 100, 5000)):
    X, s = data(n, 0); Xt, st = data(4000, 1)
    made = []
    for cap in (-1, 10_000_000, 1_000_000, 100_000):
        m = SVC(C=C, kernel="linear", max_iter=cap) if kind == "class" else SVR(C=C, kernel="linear", max_iter=cap)
        y = (s > 0).astype(int) if kind == "class" else (s - s.mean()) / s.std()
        at = time.time(); m.fit(X, y); took = time.time() - at
        d = m.decision_function(Xt) if kind == "class" else m.predict(Xt)
        score = roc_auc_score(st > 0, d) if kind == "class" else 1 - np.mean((d * s.std() + s.mean() - st) ** 2) / np.mean((st - s.mean()) ** 2)
        made.append(d)
        print(f"{kind} C {C} n {n} cap {cap:>9}: {took:6.1f} s, {np.max(m.n_iter_):>10} steps, score on new rows {score:.4f}, correlation with the full fit {np.corrcoef(made[0], d)[0, 1]:.4f}", flush=True)
