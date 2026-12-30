"""Full-profile calls with neither new argument: the build before and this one, on tables of every scheme."""
import sys, json, subprocess
CODE = r'''
import sys, json, warnings; sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, mlprofessor as m
out = {}
rng = np.random.default_rng(3); n = 700
x = rng.normal(size=(n, 5)); t = pd.DataFrame(x, columns=list("abcde")); t["g"] = rng.choice(["u", "v", "w"], n)
t["who"] = np.repeat(np.arange(n // 5), 5); t["day"] = pd.date_range("2020-01-01", periods=n)
t["y"] = x[:, 0] * x[:, 1] + x[:, 2] + rng.normal(size=n) * .5; t["k"] = np.where(t.y > 0, "yes", "no"); t["r"] = np.where(t.y > 1.8, "yes", "no")
t["m3"] = pd.cut(t.y, [-99, -1, .5, 99], labels=["lo", "mid", "hi"]).astype(str)
for target in ("y", "k", "r", "m3"):
    u = t.drop(columns=[c for c in ("y", "k", "r", "m3") if c != target])
    for name, kw in {"random": dict(time_col=False, group_col=False), "grouped": dict(time_col=False, group_col="who"), "time": dict(time_col="day", group_col=False), "all": dict(time_col=False, group_col=False, models=["linear", "tree", "forest", "boosting", "network"])}.items():
        v = u if name in ("grouped",) else u.drop(columns=["who"])
        if name != "time": v = v.drop(columns=["day"])
        r = m.profile(v, target, n_jobs=int(sys.argv[2]), **kw); d = r.to_dict(); d["meta"].pop("timing"); d["meta"].pop("n_jobs")
        for k in ("folds", "params"): d["input"].pop(k, None)
        out[target + " " + name] = [d, r.predictions.to_dict("list")]
json.dump(out, open(sys.argv[3], "w"), default=str)
'''
py = "/home/claude/mlprof_venv/bin/python"
ps = [subprocess.Popen([py, "-c", CODE, folder, jobs, out]) for folder, jobs, out in (("/home/claude/work/base", "1", "/tmp/a.json"), ("/home/claude/ml-professor", "1", "/tmp/b.json"))]
[p.wait() for p in ps]
subprocess.run([py, "-c", CODE, "/home/claude/ml-professor", "2", "/tmp/c.json"])
a, b, c = (json.load(open(f"/tmp/{k}.json")) for k in "abc")
print(len(a), "calls;", "differ from before:", [k for k in a if a[k] != b[k]], "differ at two threads:", [k for k in b if b[k] != c[k]])
