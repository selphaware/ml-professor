"""forecast() with neither new argument: the build before and this one; then the new inputs."""
import sys, json, subprocess, time
CODE = r'''
import sys, json, warnings; sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, mlprofessor as m
out = {}
rng = np.random.default_rng(3)
def series(n, freq, season):
    t = np.arange(n); y = 100 + .3 * t + 10 * np.sin(2 * np.pi * t / season) + np.cumsum(rng.normal(size=n)); d = rng.normal(size=n)
    return pd.DataFrame({"day": pd.date_range("2015-01-01", periods=n, freq=freq), "y": y + 3 * np.r_[0, d[:-1]], "driver": d, "noise": rng.normal(size=n)})
month, daily = series(180, "MS", 12), series(500, "D", 7)
price = pd.DataFrame({"day": pd.date_range("2015-01-01", periods=600), "y": 100 * np.exp(np.cumsum(rng.normal(size=600) * .01 * (1 + (np.arange(600) // 60 % 2))))})
two = pd.concat([month.assign(s="a"), month.assign(s="b", y=month.y[::-1].to_numpy())])
for name, (t, kw) in {"month 6": (month, dict(steps=6)), "daily 1": (daily, dict(steps=1)), "daily all": (daily.iloc[:300], dict(steps=3, models=["linear", "tree", "forest", "boosting", "network", "sarima"])), "price": (price, dict(steps=2, models=["linear", "predalpha"])), "two": (two, dict(steps=3, group_col="s", season=False))}.items():
    r = m.forecast(t, "y", "day", n_jobs=int(sys.argv[2]), **kw); d = r.to_dict(); d["meta"].pop("timing"); d["meta"].pop("n_jobs")
    for k in ("folds", "params"): d["input"].pop(k, None)
    out[name] = [d, r.backtest.astype(str).to_dict("list")]
json.dump(out, open(sys.argv[3], "w"), default=str)
'''
py = "/home/claude/mlprof_venv/bin/python"
ps = [subprocess.Popen([py, "-c", CODE, folder, "1", out]) for folder, out in (("/home/claude/work/base", "/tmp/fa.json"), ("/home/claude/ml-professor", "/tmp/fb.json"))]
[p.wait() for p in ps]
a, b = (json.load(open(f"/tmp/f{k}.json")) for k in "ab")
print(len(a), "calls; differ from before:", [k for k in a if a[k] != b[k]])
