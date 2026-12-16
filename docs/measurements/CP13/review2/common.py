"""Reviewer's helpers. SIDE=app|ref picks the build (separate processes)."""
import os, sys, json, time, warnings
SIDE = os.environ.get("SIDE", "app")
ROOT = "/home/claude/ml-professor"
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT + "/verify/reference" if SIDE == "ref" else ROOT)
import numpy as np
import pandas as pd
import mlprofessor


def rare_table(seed, share=0.05, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    z = 1.5 * x[:, 0] - x[:, 1] + rng.logistic(size=n)
    cut = np.quantile(z, 1 - share)
    df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"])
    df["y"] = np.where(z > cut, "yes", "no")
    return df


def run(df, target="y", **kw):
    kw.setdefault("time_col", False)
    kw.setdefault("group_col", False)
    kw.setdefault("profile", "full")
    kw.setdefault("seed", 0)
    kw.setdefault("n_jobs", 1)
    t = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = mlprofessor.profile(df, target, **kw)
        except Exception as exc:
            return {"error": type(exc).__name__, "code": getattr(exc, "code", None),
                    "message": str(exc)[:300], "secs": round(time.time() - t, 1),
                    "pywarnings": [(w.category.__name__, str(w.message)[:120]) for w in caught]}
    d = res.to_dict()
    h = d["headline"]
    return {"skill": h["skill"], "score": h["score"], "model": h["model"],
            "p": h.get("p_value"), "ci": (h.get("skill_low"), h.get("skill_high")),
            "warn": sorted({w["code"] for w in d["warnings"]}),
            "nc": [w["message"] for w in d["warnings"] if w["code"] == "not_converged"],
            "models": [(m["config"], m["status"], m["cv_mean"], m["fold_scores"]) for m in d["models"]],
            "secs": round(time.time() - t, 1), "doc": d,
            "pywarnings": [(w.category.__name__, str(w.message)[:120]) for w in caught]}
