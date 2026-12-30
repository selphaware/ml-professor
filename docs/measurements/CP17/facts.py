"""Counts quoted in spec 10.15, from the files of the measurements."""
import json, re, statistics as st
a = json.load(open("svm_grid.json")); b = json.load(open("svm_fixed.json"))
best = {}
for r, s in zip(a, b):
    r["skill"].update(s["skill"]); k = max(r["skill"], key=r["skill"].get).split("|")[0]; best[k] = best.get(k, 0) + 1
print("settings", len(a[0]["skill"]), "best kernel", best, "tables", len(a), {t: sum(r["task"] == t for r in a) for t in ("number", "classes")})
six = ["rbf|1|1", "rbf|10|1", "rbf|10|=0.1", "rbf|10|=0.01", "rbf|100|=0.01", "rbf|100|=0.001"]
loss = [max(r["skill"].values()) - max(r["skill"][k] for k in six) for r in a]
print("six: mean loss", round(st.mean(loss), 4), "max", round(max(loss), 4), "above 0.01:", sum(x > .01 for x in loss))
r = json.load(open("lasso_grid.json"))
A = ('0.0001', '0.0003', '0.001', '0.01', '0.03', '0.1'); C = ('0.01', '0.03', '0.1', '0.3', '1.0', '10.0')
from pathlib import Path
import sys; sys.path.insert(0, "/home/claude/ml-professor")
from mlprofessor import models
for task, grid in (("number", "regression"), ("classes", "classification")):
    usual = [f for f in models.builtin_families(grid, "full", ("lasso",), 1000)][0]["grid"]
    print(task, usual)
    keys = [str(g.get("alpha", g.get("C"))) for g in usual]
    rows = [x for x in r if x["task"] == task]
    loss = [max(x["skill"].values()) - max(x["skill"][k] for k in keys) for x in rows]
    print("  tables", len(rows), "loss mean", round(st.mean(loss), 5), "max", round(max(loss), 5))
    for noisy in (False, True):
        some = [max(x["skill"][k] for k in keys) - x["linear"] for x in rows if x["table"].endswith("+noise") == noisy]
        print("  noise" if noisy else "  plain", len(some), "lasso minus linear mean", round(st.mean(some), 4), "min", round(min(some), 4), "max", round(max(some), 4), "lasso ahead on", sum(x > 0 for x in some))
drops = []; capped = {"0.0001": 0, "0.001": 0}
for line in open("saga_tol.txt"):
    got = re.findall(r"C([\d.]+) tol([\d.]+): ([\d.]+) it (\d+)", line)
    by = {(c, t): (float(s), int(i)) for c, t, s, i in got}
    for (c, t), (s, i) in by.items():
        capped[t] += i >= 1000
        if t == "0.0001": drops.append(s - by[(c, "0.001")][0])
print("saga", len(drops), "capped", capped, "lower by at most", max(drops), "higher by at most", -min(drops), "within .001:", sum(abs(d) < .001 for d in drops))
f = json.load(open("bands/found.json"))
big = [max(abs(g[3]["falls"][n]) for n in ("n1", "n2", "n3")) for g in f if g[0] == "lasso_signal" and g[1] == "F64"]
print("F64 largest fall per seed: min", min(big), "max", max(big), len(big))
