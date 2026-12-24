import numpy as np, warnings, itertools, pandas as pd; warnings.filterwarnings("ignore")
from series import load; from sarima_css import Sarima
S = load()
SEAS = [((2,0,1),(0,0,0)),((0,1,1),(0,0,0)),((1,1,1),(0,0,0)),((1,0,0),(0,1,1)),((0,1,1),(0,1,1)),((1,1,1),(0,1,1)),((2,0,1),(0,1,1)),((1,0,1),(1,0,1))]
NON = [((1,0,0),(0,0,0)),((2,0,1),(0,0,0)),((0,1,1),(0,0,0)),((1,1,1),(0,0,0)),((2,1,2),(0,0,0)),((0,2,2),(0,0,0))]
def rule(kind, od, so):
    k = od[1] + so[1]
    return {"never above 0": k == 0, "up to 1": k <= 1, "seasonal only": k == 0 or (od[1] == 0 and so[1] == 1)}[kind]
rows = []
for name, (y, m) in S.items():
    n = len(y); cut = int(n*.75); H = min({4:8,24:24,48:48,10:10,11:11}.get(m,12), (n-cut)//2); hs = np.arange(H); inner = [int(cut*f) for f in (.5,.65,.8)]
    def rel(od, so, c, end, k):
        o = np.arange(c-1, end-H); F = Sarima(od, so, m, const=k).fit(y[:c]).forecast(y, o, H); A = np.stack([y[o+h+1] for h in hs],1)
        B = [np.repeat(y[o][:,None],H,1)] + ([np.stack([y[o+h+1-m*int(np.ceil((h+1)/m))] for h in hs],1)] if m>1 else [])
        return float((((F-A)**2).mean(0)/np.maximum(np.min([((b-A)**2).mean(0) for b in B],0),1e-300)).mean())
    for kind in ("never above 0","up to 1","seasonal only"):
        vals = []
        for od, so in (SEAS if m > 1 else NON):
            v = []
            for c in inner:
                try: v.append(rel(od, so, c, cut, rule(kind, od, so)))
                except Exception: pass
            vals.append(np.mean(v) if v else np.inf)
        b = int(np.argmin(vals)); od, so = (SEAS if m > 1 else NON)[b]
        try: rows.append((name, kind, rel(od, so, cut, n, rule(kind, od, so)), str((od, so))))
        except Exception as e: rows.append((name, kind, np.nan, "failed"))
D = pd.DataFrame(rows, columns=["s","k","r","cfg"]); T = D.pivot(index="s", columns="k", values="r"); print(T.round(3).to_string()); print(np.exp(np.log(T.dropna()).mean())); print(D[D.k=="up to 1"].cfg.value_counts())
