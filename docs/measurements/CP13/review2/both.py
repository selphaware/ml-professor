from common import *
import sys
share = float(sys.argv[1])
for seed in map(int, sys.argv[2:]):
    df = rare_table(seed, share)
    for m in (["linear"], ["network"], ["linear", "network"]):
        r = run(df, models=m)
        cv = {x[0]: round(x[2], 4) for x in r["models"]}
        best_lin = max((v for k, v in cv.items() if k.startswith("linear")), default=None)
        best_net = max((v for k, v in cv.items() if k.startswith("network")), default=None)
        print(json.dumps(dict(share=share, seed=seed, models=m, skill=round(r["skill"], 3), model=r["model"], ci=[round(c, 2) for c in r["ci"]],
              cv_best_linear=best_lin, cv_best_network=best_net, warn=r["warn"], secs=r["secs"])), flush=True)
