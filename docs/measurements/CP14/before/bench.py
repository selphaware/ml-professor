"""Which model predicts ahead best? One fit on the first 75%, every forecast origin in the last 25%.
Settings are chosen inside the training rows only (their last quarter)."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
sys.path.insert(0, ".")
from mlprofessor.models import _Network
from series import load; from sarima_css import Sarima, candidates

class Net:
    def __init__(s): pass
    def fit(s, X, y):
        s.sc = StandardScaler().fit(X); s.n = _Network("regression", {"hidden_layer_sizes":[32],"alpha":0.01}, 0, 300).fit(s.sc.transform(X), y); return s
    def predict(s, X): return s.n.predict(s.sc.transform(X))
GRID = {
 "linear": [lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in (0.01, 1.0, 100.0)],
 "forest": [lambda l=l: RandomForestRegressor(100, max_features=1/3, min_samples_leaf=l, random_state=0) for l in (1, 5)],
 "boosting": [lambda n=n: HistGradientBoostingRegressor(max_leaf_nodes=n, learning_rate=.05, max_iter=200, early_stopping=False, random_state=0) for n in (7, 31)],
 "network": [Net],
}
def lagmat(y, o, L): return np.stack([y[o - k] for k in range(L)], 1)
def direct(make, y, cut, o, hs, L, change):
    out = np.zeros((len(o), len(hs))); X = lagmat(y, o, L)
    for j, h in enumerate(hs):
        t = np.arange(L - 1, cut - h)             # target position t+h stays inside the training part
        m = make().fit(lagmat(y, t, L), y[t + h] - (y[t] if change else 0))
        out[:, j] = m.predict(X) + (y[o] if change else 0)
    return out
def recursive(make, y, cut, o, hs, L, change):
    t = np.arange(L - 1, cut - 1); m = make().fit(lagmat(y, t, L), y[t + 1] - (y[t] if change else 0))
    X = lagmat(y, o, L); out = np.zeros((len(o), len(hs)))
    for h in range(1, max(hs) + 1):
        p = m.predict(X) + (X[:, 0] if change else 0)
        if h in hs: out[:, list(hs).index(h)] = p
        X = np.column_stack([p, X[:, :-1]])
    return out
def actual(y, o, hs): return np.stack([y[o + h] for h in hs], 1)
def one(name, y, m):
    t0 = time.time(); n = len(y); cut = int(n * .75); H = {4: 8, 12: 12, 24: 24, 48: 48, 10: 10, 11: 11}.get(m, 12)
    H = min(H, (n - cut) // 2); hs = sorted({h for h in (1, 2, 3, 6, 12, 24, 48) if h <= H} | {H})
    L = min(max(12, m + 1), cut // 4); inner = int(cut * .75)
    o_test = np.arange(cut - 1, n - max(hs)); o_val = np.arange(max(inner - 1, L - 1), cut - max(hs))
    A, V = actual(y, o_test, hs), actual(y, o_val, hs); preds, val, secs = {}, {}, {}
    def base(o, c):
        b = {"last_value": np.repeat(y[o][:, None], len(hs), 1), "train_mean": np.full((len(o), len(hs)), y[:c].mean())}
        if m > 1: b["seasonal_naive"] = np.stack([y[o + h - m * int(np.ceil(h / m))] for h in hs], 1)
        return b
    for k, v in base(o_test, cut).items(): preds["b:" + k] = v
    bv = {k: ((v - V) ** 2).mean(0) for k, v in base(o_val, inner).items()}
    ref_val = np.min(np.stack(list(bv.values())), 0); score = lambda P, T, r: float(np.mean(((P - T) ** 2).mean(0) / r))
    for fam, grid in GRID.items():
        for strat, fn in (("direct", direct), ("recursive", recursive)):
            for change in (False, True):
                if fam == "network" and not (change and strat == "recursive"): continue
                key = f"{fam}/{strat}/{'change' if change else 'level'}"; t = time.time()
                try:
                    vs = [score(fn(g, y, inner, o_val, hs, L, change), V, ref_val) for g in grid]
                    preds[key] = fn(grid[int(np.argmin(vs))], y, cut, o_test, hs, L, change); val[key] = min(vs)
                except Exception as e: print(name, key, "failed", repr(e)[:80], flush=True)
                secs[key] = time.time() - t
    t = time.time(); vs = []
    for od, so in candidates(m):
        try: vs.append(score(Sarima(od, so, m).fit(y[:inner]).forecast(y, o_val, max(hs))[:, [h - 1 for h in hs]], V, ref_val))
        except Exception: vs.append(np.inf)
    b = int(np.argmin(vs)); od, so = candidates(m)[b]
    preds["sarima"] = Sarima(od, so, m).fit(y[:cut]).forecast(y, o_test, max(hs))[:, [h - 1 for h in hs]]; val["sarima"] = vs[b]; secs["sarima"] = time.time() - t
    core = ["linear/direct/change", "forest/direct/change", "boosting/direct/change", "sarima"]
    core = [k for k in core if k in preds]
    order = sorted(core, key=lambda k: val[k])
    preds["avg:all4"] = np.mean([preds[k] for k in core], 0)
    preds["avg:best2"] = np.mean([preds[k] for k in order[:2]], 0)
    preds["avg:best3"] = np.mean([preds[k] for k in order[:3]], 0)
    preds["pick:one of 4"] = preds[order[0]]
    mse = {k: ((v - A) ** 2).mean(0).tolist() for k, v in preds.items()}
    print(f"{name} {time.time()-t0:.0f}s", flush=True)
    return dict(name=name, n=n, m=m, hs=hs, mse=mse, val=val, secs=secs, sarima=[od, so])
if __name__ == "__main__":
  S = load(); items = sorted(S.items(), key=lambda kv: -len(kv[1][0]))
  res = Parallel(n_jobs=2, batch_size=1)(delayed(one)(k, y, m) for k, (y, m) in items)
  json.dump(res, open("results.json", "w"))
