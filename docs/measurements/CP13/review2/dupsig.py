from common import *
for seed in (0, 1):
    base = rare_table(seed, 0.3, n=400)
    df = pd.concat([base, base], ignore_index=True)
    for dup in ("group", "keep"):
        for m in (["linear"], ["network"]):
            r = run(df, models=m, duplicates=dup)
            d = r.pop("doc", None)
            print(json.dumps(dict(seed=seed, dup=dup, models=m, skill=r.get("skill"), model=r.get("model"), warn=r.get("warn"), nc=r.get("nc"), secs=r.get("secs"), err=r.get("error"))), flush=True)
    r = run(base, models=["network"]); r.pop("doc", None)
    print(json.dumps(dict(seed=seed, dup="single table", models=["network"], skill=r.get("skill"), warn=r.get("warn"), secs=r.get("secs"))), flush=True)
    r = run(base, models=["linear"]); r.pop("doc", None)
    print(json.dumps(dict(seed=seed, dup="single table", models=["linear"], skill=r.get("skill"), warn=r.get("warn"), secs=r.get("secs"))), flush=True)
