"""The package against the reference on random `params` and `folds`, valid and not. Under time
order both hand a fit the same rows in the same order, so every fold score must agree."""
import importlib, json, random, sys, warnings, math
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
def load(folder):
    for k in [k for k in sys.modules if k.split(".")[0] == "mlprofessor"]: del sys.modules[k]
    sys.path.insert(0, folder); m = importlib.import_module("mlprofessor"); core = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "mlprofessor"}; sys.path.pop(0); return m, core
app, app_mods = load("/home/claude/ml-professor"); from mlprofessor import params as P
ref, ref_mods = load("/home/claude/ml-professor/verify/reference")
def call(m, mods, *a, **k):
    for key in [x for x in sys.modules if x.split(".")[0] == "mlprofessor"]: del sys.modules[key]
    sys.modules.update(mods)
    try: return m.profile(*a, **k).to_dict()
    except Exception as e: return f"{type(e).__name__}", str(e)
def value(rng, p):
    kinds = []
    if p.none: kinds.append("none")
    if p.sequence: kinds.append("seq")
    if p.whole and not p.sequence: kinds.append("whole")
    if p.number and not p.sequence: kinds.append("number")
    if p.yes_no: kinds.append("yes")
    if p.words: kinds += ["word"] * 2
    k = rng.choice(kinds)
    if k == "none": return None
    if k == "seq": return rng.choice(["8", "8x4", (6,), (5, 3), 7, 6.0])
    if k == "whole": return min(rng.choice([p.whole[0], p.whole[0] + 1, p.whole[0] * 3 + 2, 100 if p.name == "max_rows" else 9]), p.whole[1] or 10**9)
    if k == "yes": return rng.choice([True, False])
    if k == "word": return rng.choice(p.words)
    lo, hi = p.number; lo = -2 if lo is None else lo; hi = 5 if hi is None else hi
    return rng.choice([lo, hi, (lo + hi) / 2, lo + (hi - lo) * .1, lo + (hi - lo) * .01, round(rng.uniform(lo, hi), 3), 1e-3, float(hi)])
BADS = ["x", -1, 0, 1.5, True, None, float("nan"), float("inf"), "", [], {}, {"min": 1, "max": 3}, {"min": 1, "max": 3, "step": 1}, {"min": .1, "max": .5, "step": .1}, {"min": 3, "max": 1, "step": 1}, {"min": 1, "max": 8, "times": 2}, {"min": 0, "max": 1, "times": 2}, {"min": 1, "max": 2, "step": 0}, (1, 2), "8xz", "balanced", 1e9]
def main(start, count):
    bad = finished = stopped = 0
    for i in range(start, start + count):
        rng = random.Random(i); g = np.random.default_rng(i); n = rng.choice([150, 260])
        X = g.normal(size=(n, 4)); z = X[:, 0] * X[:, 1] + X[:, 2] + g.normal(size=n) * .5
        t = pd.DataFrame(X, columns=list("abcd")); t["c"] = g.choice(["u", "v", "w"], n); t["when"] = np.arange(n) * 7
        kind = rng.choice(["number", "two", "three"]); t["y"] = z * 40 + 300 if kind == "number" else np.where(z > 0, "yes", "no") if kind == "two" else np.digitize(z, [-.7, .7]); 
        if kind == "three": t["y"] = t["y"].map({0: "lo", 1: "mid", 2: "hi"})
        task = "regression" if kind == "number" else "classification"
        families = rng.sample(P.FAMILIES, rng.choice([1, 1, 2])); params = {}
        for f in families:
            specs = P.PROFILE[f][task if rng.random() < .95 else rng.choice(["classification", "regression"])]
            chosen = rng.sample(specs, rng.choice([0, 1, 1, 2, 3])); one = {}
            for p in chosen:
                v = [value(rng, p) for _ in range(rng.choice([1, 1, 2]))]
                one[p.name] = v if rng.random() < .8 else v[0]
                if rng.random() < .12: one[p.name] = rng.choice(BADS)
            if rng.random() < .03: one["nothing"] = 1
            if one or rng.random() < .5: params[f] = one
        if rng.random() < .04: params[rng.choice(["svm", "trees", "network"])] = {}
        kw = dict(models=families, params=params or None, folds=rng.choice([5, 2, 3, 7, 10]) if rng.random() < .95 else rng.choice([1, 21, True, 2.5]), max_iter=rng.choice([1000, 60]), task=rng.choice(["auto", task]), time_col="when", group_col=False, n_jobs=1, seed=i)
        a, r = call(app, app_mods, t, "y", **kw), call(ref, ref_mods, t, "y", **kw)
        said = None
        if isinstance(a, tuple) or isinstance(r, tuple):
            stopped += 1
            if isinstance(a, tuple) != isinstance(r, tuple) or a[0] != r[0]: said = ("stop", a if isinstance(a, tuple) else "finished", r if isinstance(r, tuple) else "finished")
        else:
            finished += 1
            for key in ("params", "folds", "models"):
                if a["input"][key] != r["input"][key]: said = (key, a["input"][key], r["input"][key])
            am, rm = a["models"], r["models"]
            if [(m["config"], m["params"], m["status"]) for m in am] != [(m["config"], m["params"], m["status"]) for m in rm]: said = ("table", [(m["config"], m["params"], m["status"], m["error"]) for m in am], [(m["config"], m["params"], m["status"], m["error"]) for m in rm])
            else:
                for x, y in zip(am, rm):
                    for u, v in zip(x["fold_scores"], y["fold_scores"]):
                        if (u is None) != (v is None) or (u is not None and not math.isclose(u, v, rel_tol=1e-7, abs_tol=1e-9)): said = ("fold score", x["config"], x["params"], x["fold_scores"], y["fold_scores"])
            ca, cr = ({w["code"] for w in d["warnings"]} for d in (a, r))
            if said is None and ca != cr: said = ("warnings", ca ^ cr)
            if said is None and a["headline"]["model"] != r["headline"]["model"]: said = ("chosen", a["headline"]["model"], r["headline"]["model"])
            if said is None and not math.isclose(a["headline"]["score"], r["headline"]["score"], rel_tol=1e-7): said = ("score", a["headline"]["score"], r["headline"]["score"])
        if said: bad += 1; print(i, kind, kw["task"], families, params, kw["folds"], "->", str(said)[:700], flush=True)
    print(f"{finished} finished, {stopped} stopped alike or not, {bad} disagree")
main(int(sys.argv[1]), int(sys.argv[2]))
