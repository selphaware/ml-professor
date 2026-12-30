import json, itertools, numpy as np
a = json.load(open("svm_grid.json")); b = json.load(open("svm_fixed.json"))
for r, s in zip(a, b):
    assert r["table"] == s["table"]; r["skill"].update(s["skill"]); r["seconds"].update(s["seconds"])
keys = [k for k in a[0]["skill"] if k.split("|")[2] == "1" or "=" in k]
allk = list(a[0]["skill"])
for task in ("number", "classes", "both"):
    rows = [r for r in a if task == "both" or r["task"] == task]
    S = np.array([[r["skill"][k] for k in keys] for r in rows]); best = np.array([max(r["skill"].values()) for r in rows])
    reg = lambda ks: float(np.mean(best - S[:, [keys.index(k) for k in ks]].max(1)))
    print(task)
    for size in (2, 3, 4):
        ks = min(itertools.combinations(keys, size), key=reg); print("  ", size, ks, round(reg(ks), 4))
    for ks in (["rbf|1|1","rbf|10|1","rbf|100|1","linear|1|1"], ["rbf|1|1","rbf|10|1","rbf|1|=0.01","rbf|10|=0.01","rbf|100|=0.01","rbf|100|1"], ["rbf|1|1","rbf|10|1","rbf|100|1","rbf|1|=0.01","rbf|10|=0.01","rbf|100|=0.01"], ["rbf|1|1","rbf|10|1","rbf|10|=0.01","rbf|100|=0.01"], ["rbf|1|1","rbf|10|1","rbf|1|=0.01","rbf|10|=0.01"], ["rbf|1|1","rbf|0.1|1","rbf|10|1","rbf|0.1|1","rbf|1|=0.01","rbf|10|=0.01"], ["rbf|1|1","rbf|10|1","rbf|10|=0.01","rbf|100|=0.01","linear|0.1|1"]):
        sec = [sum(r["seconds"][k] for k in ks) for r in rows if r["rows"] >= 1386]
        print("  ", ks, round(reg(ks), 4), f"seconds median {np.median(sec):.1f} max {max(sec):.1f}")
print("six")
rows = a
S = np.array([[r["skill"][k] for k in keys] for r in rows]); best = np.array([max(r["skill"].values()) for r in rows])
reg = lambda ks: float(np.mean(best - S[:, [keys.index(k) for k in ks]].max(1)))
base = ["rbf|1|1"]
pool = [k for k in keys if k.startswith("rbf") and k != "rbf|1|1"]
for size in (3, 4, 5):
    c = sorted(itertools.combinations(pool, size), key=lambda ks: reg(base + list(ks)))[:4]
    for ks in c: print("  ", size + 1, base + list(ks), round(reg(base + list(ks)), 4))
for ks in (["rbf|1|1","rbf|10|1","rbf|10|=0.1","rbf|10|=0.01","rbf|100|=0.01","rbf|100|=0.001"],["rbf|1|1","rbf|10|1","rbf|1|=0.1","rbf|10|=0.01","rbf|100|=0.01","rbf|100|=0.001"]):
    sec = [sum(r["seconds"][k] for k in ks) for r in rows if r["rows"] >= 1386]
    print("  ", ks, round(reg(ks), 4), f"seconds median {np.median(sec):.1f} max {max(sec):.1f}")
