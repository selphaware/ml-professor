from common import *
out = open(f"rare_{SIDE}.jsonl", "a")
jobs = [("rare05", s, 0.05) for s in range(12, 18)] + [("rare02", s, 0.02) for s in range(8, 16)]
for name, seed, share in jobs:
    df = rare_table(seed, share)
    for m in (["linear"], ["network"]):
        r = run(df, models=m)
        cvbest = max(x[2] for x in r["models"]) if "models" in r else None
        r.pop("doc", None)
        r.update(table=name, dseed=seed, models_arg=m, cv_best=cvbest)
        out.write(json.dumps(r, default=str) + "\n"); out.flush()
