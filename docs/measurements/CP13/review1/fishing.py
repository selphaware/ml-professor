"""Pure noise, two classes: one run per models list on the same seed (the same holdout); the best of them against the one run that names all five."""
import sys, json, warnings
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd, mlprofessor
lists = [None, ["linear"], ["tree"], ["forest"], ["boosting"], ["network"], ["linear", "tree", "forest", "boosting", "network"]]
out = open("fishing.jsonl", "a")
for k in range(int(sys.argv[1]), int(sys.argv[2])):
    rng = np.random.default_rng(1000 + k); n = 300
    df = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef")); df["y"] = rng.integers(0, 2, n)
    for models in lists:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = mlprofessor.profile(df, "y", time_col=False, group_col=False, n_jobs=1, models=models).to_dict()
        h = d["headline"]
        out.write(json.dumps({"k": k, "models": models, "skill": h["skill"], "p": h["p_value"], "low": h["skill_low"], "model": h["model"], "codes": [w["code"] for w in d["warnings"]], "holdout_rows": sorted(json.loads(json.dumps(d["rows"]))[-1].values()) if False else None}) + "\n"); out.flush()
