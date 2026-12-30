import json, itertools, numpy as np
res = json.load(open("lasso_grid.json"))
for task in ("number", "classes"):
    rows = [r for r in res if r["task"] == task]; keys = list(rows[0]["skill"])
    S = np.array([[r["skill"][k] for k in keys] for r in rows]); best = S.max(1)
    reg = lambda ks: (round(float(np.mean(best - S[:, [keys.index(k) for k in ks]].max(1))), 4), round(float(np.max(best - S[:, [keys.index(k) for k in ks]].max(1))), 3))
    print(task, len(rows), "lasso minus linear family, mean", round(float(np.mean([max(r['skill'].values()) - r['linear'] for r in rows])), 4))
    for size in (3, 4, 5, 6):
        ks = min(itertools.combinations(keys, size), key=lambda k: reg(k)[0]); print("  ", size, ks, reg(ks))
    if task == "classes":
        for ks in (("0.03","0.1","0.3","1.0"), ("0.01","0.03","0.1","0.3","1.0"), ("0.003","0.01","0.03","0.1","0.3","1.0"), ("0.01","0.03","0.1","0.3","1.0","10.0")): print("  ", ks, reg(ks))
