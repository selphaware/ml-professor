from common import *
import sys
out = open(f"rare_{SIDE}.jsonl", "a")
def three(seed, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    z = 1.5 * x[:, 0] - x[:, 1] + rng.logistic(size=n)
    w = x[:, 2] - 0.5 * x[:, 0] + rng.logistic(size=n)
    y = np.full(n, "main", dtype=object)
    y[z > np.quantile(z, 0.95)] = "a_rare"
    y[(w > np.quantile(w, 0.93)) & (y == "main")] = "z_rare"
    df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"]); df["y"] = y
    return df
jobs = []
for seed in range(12):
    jobs.append(("rare05", seed, lambda s=seed: rare_table(s, 0.05)))
for seed in range(8):
    jobs.append(("rare02", seed, lambda s=seed: rare_table(s, 0.02)))
    jobs.append(("rare10", seed, lambda s=seed: rare_table(s, 0.10)))
for seed in range(6):
    jobs.append(("three", seed, lambda s=seed: three(s)))
for name, seed, make in jobs:
    df = make()
    for m in (["linear"], ["network"]):
        r = run(df, models=m)
        r.pop("doc", None)
        r.update(table=name, dseed=seed, models_arg=m)
        out.write(json.dumps(r, default=str) + "\n"); out.flush()
