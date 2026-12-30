"""CP17: the bands of the gate's new runs, over 30 data seeds (1115 + 100k), tool seed 0, one
thread: the application, the reference, and the broken copies a check is meant to catch."""
import importlib.util, json, subprocess, sys, shutil, os, statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path("/home/claude/ml-professor"); OUT = Path("/home/claude/work/cp17/bands"); OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "verify"))
spec = importlib.util.spec_from_file_location("smoke_test", ROOT / "verify" / "smoke_test.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
RUNS = {"svm_curve_alone": ["app", "good", "F65"], "params_many": ["app", "good", "F63"], "svm_drawn": ["app", "good"], "lasso_signal": ["app", "good", "F64"]}
def package(which):
    if which == "app": return ROOT / "mlprofessor"
    where = OUT / "fixtures" / which
    if not where.exists():
        where.mkdir(parents=True); G._fixture(str(where), None if which == "good" else which)
    return where / "mlprofessor"
def one(job):
    run, which, k = job
    dataset, extra, profile, n_jobs = G.RUNS[run]
    data = OUT / "data" / f"{dataset}_{k}.csv"
    out = OUT / "out" / run / which / str(k); out.mkdir(parents=True, exist_ok=True)
    if not (out / "profile.json").exists():
        cmd = [sys.executable, "-m", "mlprofessor", "profile", "--data", str(data), "--target", G.DATASETS[dataset][1], "--out", str(out), "--profile", profile, "--seed", "0", "--n-jobs", "1"] + list(extra)
        r = subprocess.run(cmd, cwd=str(package(which).parent), env=G._tool_env(1), capture_output=True, text=True)
        if r.returncode: return run, which, k, r.stderr[-300:]
    d = json.load(open(out / "profile.json"))
    rows = [l.split(",") for l in (out / "predictions.csv").read_text().split()[1:]]
    m = sorted((x["cv_mean"], i) for i, x in enumerate(d["models"]))
    sign = -1 if d["cv"]["greater_is_better"] else 1
    best = min((sign * x["cv_mean"], i) for i, x in enumerate(d["models"]))[1]
    falls = {c["name"]: c["skill_fall"] for c in d["columns"]}
    return run, which, k, dict(skill=d["headline"]["skill"], mean=st.mean(float(r[-1]) for r in rows), model=d["headline"]["model"], best=d["models"][best]["config"] == d["headline"]["model"], falls=falls)
seeds = range(int(sys.argv[1]), int(sys.argv[2]))
(OUT / "data").mkdir(exist_ok=True)
for run in RUNS:
    for k in seeds:
        p = OUT / "data" / f"{G.RUNS[run][0]}_{k}.csv"
        if not p.exists(): p.write_text(G.dataset_text(G.RUNS[run][0], 1115 + 100 * k))
for run, whiches in RUNS.items():
    for which in whiches:
        package(which)
with ThreadPoolExecutor(2) as pool: found = list(pool.map(one, [(r, w, k) for r in RUNS for w in RUNS[r] for k in seeds]))
bad = [f for f in found if isinstance(f[3], str)]
for f in bad[:5]: print(f)
for run in RUNS:
    for which in RUNS[run]:
        got = [f[3] for f in found if f[0] == run and f[1] == which and isinstance(f[3], dict)]
        s = [g["skill"] for g in got]; mean = [g["mean"] for g in got]
        print(f"{run:16} {which:5} n={len(got)} skill {min(s):.4f}..{max(s):.4f} mean {st.mean(s):.4f} sd {st.stdev(s):.4f} | mean pred {min(mean):.2f}..{max(mean):.2f} mean {st.mean(mean):.2f} sd {st.stdev(mean):.3f} | best cv {sum(g['best'] for g in got)}/{len(got)} | models {sorted(set(g['model'] for g in got))[:8]}")
        if run == "lasso_signal": print("   noise falls max", max(abs(g["falls"][n]) for g in got for n in ("n1", "n2", "n3")), "min", min(abs(g["falls"][n]) for g in got for n in ("n1", "n2", "n3")), "real min", min(g["falls"][n] for g in got for n in ("f1", "f2")))
json.dump(found, open(OUT / "found.json", "w"))
