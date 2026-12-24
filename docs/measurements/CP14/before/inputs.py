"""Which form of the past should linear and forest be given? Direct, one model per step, target = change from the origin."""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from bench import GRID, load, lagmat, actual
def cols(y, o, h, m, kind, L):
    if kind == "raw": return lagmat(y, o, L)
    if kind == "diff": return np.column_stack([y[o]] + [y[o] - y[o - k] for k in range(1, L)])
    # short: twelve recent changes, and the values round one and two seasons before the step being predicted
    out = [y[o]] + [y[o] - y[o - k] for k in range(1, min(12, L))]
    if m > 1:
        c = int(np.ceil(h / m))
        for s in (c, c + 1):
            for j in (-1, 0, 1):
                k = s * m - h + j
                if k >= 0 and k < L2(m, h): out.append(y[o - k] - y[o])
        out.append(y[o] - y[o - m])
    return np.column_stack(out)
def L2(m, h): return (int(np.ceil(h / m)) + 1) * m + 2
def one(name, y, m):
    n = len(y); cut = int(n*.75); H = min({4:8,24:24,48:48,10:10,11:11}.get(m,12), (n-cut)//2)
    hs = sorted({h for h in (1,2,3,6,12,24,48) if h <= H} | {H}); inner = int(cut*.75)
    Lr = min(max(12, m+1), cut//4); o_t = np.arange(cut-1, n-max(hs)); o_v = np.arange(inner-1, cut-max(hs)); A = actual(y, o_t, hs); V = actual(y, o_v, hs)
    B = [np.repeat(y[o_t][:,None], len(hs), 1), np.full(A.shape, y[:cut].mean())]
    if m > 1: B.append(np.stack([y[o_t + h - m*int(np.ceil(h/m))] for h in hs], 1))
    base = np.min([((b-A)**2).mean(0) for b in B], 0); out = {}
    for fam in ("linear","forest","boosting"):
        for kind in ("raw","diff","short"):
            def run(make, c, o):
                P = np.zeros((len(o), len(hs)))
                for j, h in enumerate(hs):
                    lo = (L2(m, h) if m > 1 else 12) if kind == "short" else Lr - 1
                    lo = min(lo, c//2); t = np.arange(lo, c - h)
                    if kind == "short" and m > 1 and lo < L2(m,h) - 1: raise ValueError("short")
                    P[:, j] = make().fit(cols(y, t, h, m, kind, Lr if kind != "short" else 12), y[t+h]-y[t]).predict(cols(y, o, h, m, kind, Lr if kind != "short" else 12)) + y[o]
                return P
            try:
                vs = [float((((run(g, inner, o_v)-V)**2).mean(0)/((y[o_v][:,None]-V)**2).mean(0)).mean()) for g in GRID[fam]]
                out[f"{fam}/{kind}"] = float((((run(GRID[fam][int(np.argmin(vs))], cut, o_t)-A)**2).mean(0)/base).mean())
            except Exception as e: out[f"{fam}/{kind}"] = None; print(name, fam, kind, repr(e)[:60])
    return name, out
if __name__ == "__main__":
    R = dict(Parallel(n_jobs=2, batch_size=1)(delayed(one)(k, y, m) for k, (y, m) in sorted(load().items(), key=lambda kv: -len(kv[1][0]))))
    import pandas as pd
    T = pd.DataFrame(R).astype(float); ok = T.dropna(axis=1); print(ok.shape, list(set(T)-set(ok)))
    print(pd.DataFrame({"gmean": np.exp(np.log(ok).mean(axis=1)), "median": ok.median(axis=1), "beats": (ok<1).sum(axis=1), "gmean w/o hourly": np.exp(np.log(ok.drop(columns="vg_temp_hourly", errors="ignore")).mean(axis=1))}).round(3))
