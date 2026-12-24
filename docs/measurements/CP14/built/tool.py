"""The built tool on the 29 public series: each family alone, the default set, and every family."""
import sys, json, time, warnings, runpy; sys.path.insert(0,".")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
S = runpy.run_path("tool_series.py")["load"]()
H = {4:8, 24:24, 48:24, 10:10, 11:11}
def one(name, models):
    import mlprofessor
    y, m = S[name]; t = pd.DataFrame({"t": np.arange(len(y)), "y": y}); steps = min(H.get(m,12), len(y)//4-9)
    a = time.time()
    try:
        d = mlprofessor.forecast(t, "y", "t", steps=steps, season=m if m>1 else False, models=models, n_jobs=1).to_dict()
        s = d["series"][0]; h = s["headline"]
        return dict(name=name, models="+".join(models) if models else "default", skill=h["skill"], low=h["skill_low"], model=h["model"], beats=h["beats_simple_guess"], n=s["n_rows"], season=s["season"], steps=steps, secs=round(time.time()-a,1), w=[w["code"] for w in d["warnings"]], failed=[(r["config"], r["error"][:50]) for r in s["models"] if r["status"]=="failed"], step_skills=[r["skill"] for r in s["steps"]], cov=None)
    except Exception as e: return dict(name=name, models="+".join(models) if models else "default", error=repr(e)[:200])
sets = [None, ["linear"],["forest"],["boosting"],["sarima"],["network"],["linear","forest","boosting"]]
if len(sys.argv) > 1: sets = [None]
jobs = [(n, ms) for n in sorted(S, key=lambda k: -len(S[k][0])) for ms in sets]
R = Parallel(n_jobs=2, batch_size=1)(delayed(one)(*j) for j in jobs)
json.dump(R, open("tool.json","w"))
D = pd.DataFrame(R); print(D[D.models=="default"][["name","n","season","steps","skill","low","model","beats","secs","failed"]].to_string())
if "error" in D: print(D[D.error.notna()][["name","models","error"]].to_string())
T = D.pivot(index="name", columns="models", values="skill"); print(T.round(2).to_string())
print("typical error against the best simple guess (geometric mean of 1-skill), median, series with skill above 0")
print(pd.DataFrame({"gmean": np.exp(np.log(1-T).mean()), "median": (1-T).median(), "above0": (T>0).sum(), "worst": (1-T).max(), "secs": D.groupby("models").secs.sum()}).round(3).to_string())
