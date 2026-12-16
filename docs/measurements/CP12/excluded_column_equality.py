import sys, json, hashlib
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd
import mlprofessor
rng = np.random.default_rng(5)
n = 1200
f = rng.normal(size=(n, 5))
y = 2 * f[:, 0] + rng.normal(size=n)
full = pd.DataFrame(f, columns=[f"f{i}" for i in range(1, 6)])
full.insert(0, "rid", np.arange(1, n + 1))   # id_like, excluded, first column
full["y"] = y
dropped = full.drop(columns=["rid"])
out = {}
for name, frame in (("with", full), ("without", dropped)):
    r = mlprofessor.profile(frame, "y", time_col=False, group_col=False, profile=sys.argv[1], seed=0, n_jobs=1)
    out[name] = (r.headline["score"], r.headline["model"], hashlib.md5(r.predictions.to_csv().encode()).hexdigest(),
                 [c for c in r.columns.loc[r.columns.role=="feature","skill_fall"]])
print(out["with"][:3] == out["without"][:3], out["with"][3] == out["without"][3])
print(out["with"][:3])
