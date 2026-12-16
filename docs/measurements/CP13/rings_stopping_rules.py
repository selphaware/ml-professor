import time, warnings, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
warnings.simplefilter("ignore")
SET = {
 "early, patience 10 (as proposed)": dict(early_stopping=True, n_iter_no_change=10),
 "early, patience 30": dict(early_stopping=True, n_iter_no_change=30),
 "early, patience 50": dict(early_stopping=True, n_iter_no_change=50),
 "early, patience 10, lr 0.01": dict(early_stopping=True, n_iter_no_change=10, learning_rate_init=0.01),
 "early, patience 30, lr 0.01": dict(early_stopping=True, n_iter_no_change=30, learning_rate_init=0.01),
 "loss plateau (sklearn default)": dict(early_stopping=False),
}
res = {k: [] for k in SET}; boost = []
with threadpool_limits(limits=1):
    for seed in range(8):
        rng = np.random.default_rng(seed); n = 1500
        X = rng.normal(size=(n, 4)); r = np.hypot(X[:, 0], X[:, 1])
        y = (((r > 0.8) & (r < 1.6)) ^ (rng.random(n) < 0.05)).astype(int)
        tr, ho = slice(0, 1125), slice(1125, n)
        b = HistGradientBoostingClassifier(early_stopping=False, random_state=seed).fit(X[tr], y[tr])
        boost.append(2 * roc_auc_score(y[ho], b.predict_proba(X[ho])[:, 1]) - 1)
        for k, kw in SET.items():
            best = None
            for hid in ((100,), (32,), (64, 32)):
                t = time.perf_counter()
                m = MLPClassifier(hidden_layer_sizes=hid, max_iter=1000, random_state=seed, **kw).fit(X[tr], y[tr])
                s = 2 * roc_auc_score(y[ho], m.predict_proba(X[ho])[:, 1]) - 1
                res[k].append((hid, s, m.n_iter_, time.perf_counter() - t))
print("boosting skill: min %.2f median %.2f" % (min(boost), np.median(boost)))
for k, rows in res.items():
    for hid in ((100,), (32,), (64, 32)):
        sub = [r for r in rows if r[0] == hid]
        s = [r[1] for r in sub]; it = [r[2] for r in sub]; tm = [r[3] for r in sub]
        print(f"{k:34s} {str(hid):9s} skill min {min(s):5.2f} med {np.median(s):5.2f} max {max(s):5.2f} | passes {min(it):4d}-{max(it):4d} | sec med {np.median(tm):5.2f} max {max(tm):5.2f}")
