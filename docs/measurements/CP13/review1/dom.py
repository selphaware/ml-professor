import sys, warnings, time
side = sys.argv[1]
sys.path.insert(0, {"app": "/home/claude/ml-professor", "ref": "/home/claude/ml-professor/verify/reference"}[side])
import numpy as np, pandas as pd, mlprofessor, mlprofessor.errors
df = pd.read_csv("/home/claude/ml-professor/verify/artifacts/data/dominant_entity.csv")
for kw in (dict(models=["network"]), dict(models=["linear", "network"]), dict(models=["network"], max_iter=50)):
    t = time.time()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            d = mlprofessor.profile(df, "amount", time_col=False, group_col="customer", n_jobs=1, **kw).to_dict()
        except mlprofessor.errors.ProfileError as e:
            print(side, kw, e.code, str(e)[:200]); continue
    h = d["headline"]
    print(side, kw, "%.0fs" % (time.time() - t), "skill %.3f" % h["skill"], h["model"], "| rows", [(r["item"], r["count"]) for r in d["rows"] if r["item"] in ("training", "holdout")])
    for w in d["warnings"]:
        if w["code"] in ("not_converged", "selection_not_made", "model_failed"): print("    W", w["code"], w["message"][:230])
    cats = {}
    for w in rec: cats[w.category.__name__ + ": " + str(w.message)[:80]] = cats.get(w.category.__name__ + ": " + str(w.message)[:80], 0) + 1
    print("    python warnings:", cats)
    print("    models:", [(m["config"], m["status"], None if m["cv_mean"] is None else round(m["cv_mean"], 3), [None if s is None else round(s, 2) for s in m["fold_scores"]]) for m in d["models"] if m["family"] == "network"][:3])
