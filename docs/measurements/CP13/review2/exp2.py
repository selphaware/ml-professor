"""Reviewer's tables, by name. SIDE=app|ref python exp2.py NAME"""
from common import *
import sys
name = sys.argv[1]
out = open(f"exp2_{SIDE}.jsonl", "a")
def emit(tag, r, **extra):
    doc = r.pop("doc", None)
    r.update(exp=name, tag=tag, **extra)
    if doc is not None:
        r["val"] = {k: doc["validation"].get(k) for k in ("scheme", "n_holdout_copies", "holdout_copy_share")}
        r["baseline"] = (doc["headline"]["baseline"], doc["headline"]["baseline_score"])
        r["msgs"] = {w["code"]: w["message"][:260] for w in doc["warnings"] if w["code"] in ("extreme_value", "largest_row_dominates", "model_failed", "holdout_copies_kept", "small_holdout")}
        r["rows"] = doc["rows"]
        r["tasktype"] = doc["task"]["type"]
    out.write(json.dumps(r, default=str) + "\n"); out.flush()

if name == "veryrare":
    for k in (10, 12, 15):
        for seed in range(3):
            rng = np.random.default_rng(100 + seed)
            n = 2000
            x = rng.normal(size=(n, 4)); z = 1.5 * x[:, 0] - x[:, 1] + rng.logistic(size=n)
            y = np.full(n, "no", dtype=object); y[np.argsort(z)[-k:]] = "yes"
            df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"]); df["y"] = y
            for m in (["linear"], ["network"]):
                emit(f"k{k}", run(df, models=m), dseed=seed, models_arg=m)
elif name == "tails":
    for seed in range(4):
        rng = np.random.default_rng(200 + seed)
        n = 1500
        x = rng.normal(size=(n, 4)); sig = np.sin(2 * x[:, 0]) + x[:, 1] ** 2
        variants = {
            "t2": sig + rng.standard_t(2, size=n),
            "lognormal": np.exp(0.8 * x[:, 0] + 1.5 * rng.normal(size=n)),
            "one_extreme": np.where(np.arange(n) == 37, 1e6, sig + 0.3 * rng.normal(size=n)),
            "cauchy": sig + rng.standard_cauchy(size=n),
        }
        for v, y in variants.items():
            df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"]); df["y"] = y
            for m in (["linear"], ["network"]):
                emit(v, run(df, models=m), dseed=seed, models_arg=m)
elif name == "nonlinear":
    for seed in range(4):
        rng = np.random.default_rng(300 + seed)
        n = 1500
        x = rng.normal(size=(n, 4)); y = 100 + 20 * (np.sin(2 * x[:, 0]) + x[:, 1] ** 2 + 0.3 * rng.normal(size=n))
        df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"]); df["y"] = y
        for m in (["linear"], ["network"], ["linear", "network"]):
            emit("sin_sq", run(df, models=m), dseed=seed, models_arg=m)
elif name in ("noise_clf", "noise_reg"):
    for seed in range(int(sys.argv[2]), int(sys.argv[3])):
        rng = np.random.default_rng(400 + seed)
        n = 400
        x = rng.normal(size=(n, 6))
        df = pd.DataFrame(x, columns=[f"n{i}" for i in range(6)])
        df["y"] = np.where(rng.random(n) < 0.5, "a", "b") if name == "noise_clf" else 50 + 10 * rng.normal(size=n)
        emit(name, run(df, models=["network"]), dseed=seed, models_arg=["network"])
elif name == "noise_rare":
    for seed in range(int(sys.argv[2]), int(sys.argv[3])):
        rng = np.random.default_rng(450 + seed)
        n = 1000
        x = rng.normal(size=(n, 6))
        df = pd.DataFrame(x, columns=[f"n{i}" for i in range(6)])
        df["y"] = np.where(rng.random(n) < 0.08, "a", "b")
        emit(name, run(df, models=["network"]), dseed=seed, models_arg=["network"])
elif name == "time":
    for seed in range(3):
        rng = np.random.default_rng(500 + seed)
        n = 900
        dates = pd.date_range("2019-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
        lvl = np.zeros(n)
        for i in range(1, n): lvl[i] = 0.97 * lvl[i - 1] + rng.normal()
        df = pd.DataFrame({"date": dates, "prev": np.roll(lvl, 1), "n1": rng.normal(size=n), "n2": rng.normal(size=n), "y": 200 + 5 * lvl}).iloc[1:].reset_index(drop=True)
        df["prev"] = 200 + 5 * df["prev"]
        for m in (["linear"], ["network"]):
            emit("ar97", run(df, models=m, time_col="date", group_col=False), dseed=seed, models_arg=m)
        # no lag feature: only noise features; persistent target; honest skill vs previous value is negative
        df2 = df.drop(columns=["prev"])
        for m in (["linear"], ["network"]):
            emit("ar97_nolag", run(df2, models=m, time_col="date", group_col=False), dseed=seed, models_arg=m)
elif name == "panel":
    for seed in range(3):
        rng = np.random.default_rng(600 + seed)
        ne, per = 150, 8
        ent = np.repeat(np.arange(ne), per)
        e1, e2 = rng.normal(size=ne), rng.normal(size=ne)       # entity-level features
        eff = rng.normal(size=ne) * 2.0                          # entity effect, unrelated to features
        x3 = rng.normal(size=ne * per)
        y = eff[ent] + 0.5 * x3 + 0.5 * rng.normal(size=ne * per)
        df = pd.DataFrame({"customer": [f"c{e}" for e in ent], "e1": e1[ent], "e2": e2[ent], "x3": x3, "y": y})
        for m in (["linear"], ["network"]):
            emit("grouped", run(df, models=m, group_col="customer"), dseed=seed, models_arg=m)
            emit("ungrouped", run(df, models=m, group_col=False), dseed=seed, models_arg=m)
elif name == "dups":
    for seed in range(3):
        rng = np.random.default_rng(700 + seed)
        n = 500
        x = rng.normal(size=(n, 5))
        base = pd.DataFrame(x, columns=[f"n{i}" for i in range(5)])
        base["y"] = np.where(rng.random(n) < 0.5, "a", "b")
        df = pd.concat([base, base], ignore_index=True)
        for m in (["linear"], ["network"], ["forest"], None):
            emit("noise_twice_keep", run(df, models=m, duplicates="keep"), dseed=seed, models_arg=m)
        emit("noise_twice_group", run(df, models=["network"], duplicates="group"), dseed=seed, models_arg=["network"])
        emit("noise_twice_error", run(df, models=["network"]), dseed=seed, models_arg=["network"])
        base["y"] = 50 + 10 * rng.normal(size=n)
        df = pd.concat([base, base], ignore_index=True)
        for m in (["linear"], ["network"], ["forest"]):
            emit("noise_reg_twice_keep", run(df, models=m, duplicates="keep"), dseed=seed, models_arg=m)
