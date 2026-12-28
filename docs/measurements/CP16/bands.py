"""Measure the how-far numbers of the judge's made series over 30 seeds, good package and broken copies."""
import sys, json, tempfile, shutil, importlib, time
from pathlib import Path
import pandas as pd, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verify"))
import forecast_check as fc

def table(name, base):
    header, rows = fc.DATASETS[name](__import__("random").Random(f"{base}-{name}"))
    return pd.DataFrame(rows, columns=header)

def measure(package_parent, names, seeds, steps=1):
    for m in [k for k in sys.modules if k.startswith("mlprofessor")]:
        del sys.modules[m]
    sys.path.insert(0, str(package_parent))
    import mlprofessor
    out = {}
    for name in names:
        target = {"storms": "price", "steady": "price", "spread": "gap"}[name]
        rows = []
        for seed in seeds:
            r = mlprofessor.forecast(table(name, seed), target, "day", steps=steps, models=["predalpha"], n_jobs=1)
            far = r.to_dict()["series"][0]["how_far"]
            if far is None:
                rows.append(None); continue
            over_all = 1 - far["rmse"] ** 2 / far["simple_rmses"]["all_before"] ** 2
            ratio = far["groups"][4]["actual"] / far["groups"][0]["actual"]
            rows.append((far["skill"], far["skill_low"], far["beats_simple_guess"], over_all, ratio, far["inside"], far["simple_guess"]))
        out[name] = rows
    sys.path.remove(str(package_parent))
    return out

if __name__ == "__main__":
    which = sys.argv[1]
    seeds = range(1, int(sys.argv[2]) + 1)
    names = sys.argv[3].split(",")
    if which == "good":
        parent = Path(__file__).resolve().parents[3]
    else:
        tmp = tempfile.mkdtemp()
        fc.copy_package(tmp, which)
        parent = Path(tmp)
    res = measure(parent, names, seeds)
    for name, rows in res.items():
        ok = [r for r in rows if r is not None]
        print(which, name, "runs", len(rows), "with how_far", len(ok))
        if not ok: continue
        a = np.array([[r[0], r[1] if r[1] is not None else np.nan, r[3], r[4], r[5]] for r in ok], float)
        for k, label in enumerate(["skill", "skill_low", "over_all_before", "ratio_5_to_1", "inside"]):
            print(f"   {label:16s} min {np.nanmin(a[:,k]):+.3f} max {np.nanmax(a[:,k]):+.3f} mean {np.nanmean(a[:,k]):+.3f}")
        v = [r[2] for r in ok]; print("   verdicts", {x: v.count(x) for x in set(v)}, "guesses", {x: [r[6] for r in ok].count(x) for x in set(r[6] for r in ok)})
