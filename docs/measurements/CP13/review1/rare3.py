import sys, json, warnings
side = sys.argv[1]
sys.path.insert(0, {"app": "/home/claude/ml-professor", "ref": "/home/claude/ml-professor/verify/reference"}[side])
import numpy as np, pandas as pd, mlprofessor
def lin(seed, n=2000, share=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); z = 1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=n)
    df = pd.DataFrame(X, columns=["x1", "x2", "n1", "n2"]); df["y"] = np.where(z > np.quantile(z, 1 - share), "yes", "no")
    return df
out = open(f"rare3_{side}.jsonl", "a")
shares = [float(s) for s in sys.argv[4].split(",")]
for seed in range(int(sys.argv[2]), int(sys.argv[3])):
    for share in shares:
        df = lin(seed, share=share); rec = {"seed": seed, "share": share}
        for models in (["network"], ["linear"]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = mlprofessor.profile(df, "y", time_col=False, group_col=False, n_jobs=1, models=models).to_dict()
            h = d["headline"]
            rec[models[0]] = {"skill": round(h["skill"], 4), "low": round(h["skill_low"], 3), "high": round(h["skill_high"], 3), "p": h["p_value"], "model": h["model"], "codes": [w["code"] for w in d["warnings"]]}
        out.write(json.dumps(rec) + "\n"); out.flush()
