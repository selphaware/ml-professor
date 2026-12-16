"""30 seeds of a candidate `network_rare`, in the tool, good against F57.
rare_measure.py N SCALE K R0 LABEL [--jobs 2]"""
import json, subprocess, sys, csv, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
J = Path("/home/claude/scratch/cp13_judge"); D = J / "d93"; PY = "/home/claude/mlprof_venv/bin/python"
n, scale, slope, r0, label = sys.argv[1:6]
sys.path.insert(0, "/home/claude/ml-professor/verify"); import smoke_test as gate
def one(job):
    fix, k = job
    data = D / "cand" / label / f"{k}.csv"; data.parent.mkdir(parents=True, exist_ok=True)
    if not data.exists():
        subprocess.run([PY, str(D / "rare.py"), n, scale, slope, r0, str(1115 + 100 * k), str(data)], check=True)
    out = D / "cand_out" / label / fix / str(k)
    t = time.perf_counter()
    p = subprocess.run([PY, "-m", "mlprofessor", "profile", "--data", str(data), "--target", "rare", "--out", str(out),
                        "--profile", "full", "--models", "network", "--no-time-order", "--no-entities", "--n-jobs", "1", "--seed", "0"],
                       cwd=str(J / "fixtures" / fix), capture_output=True, text=True, env=gate._tool_env(1))
    rec = {"fix": fix, "k": k, "rc": p.returncode, "seconds": round(time.perf_counter() - t, 1)}
    if p.returncode == 0:
        d = json.load(open(out / "profile.json"))
        rec.update(skill=d["headline"]["skill"], model=d["headline"]["model"],
                   share=sum(1 for r in csv.DictReader(open(data)) if r["rare"] == "yes") / int(n))
    else:
        rec["err"] = p.stderr[-300:]
    return rec
res = D / f"rare_{label}.jsonl"
jobs = [(f, k) for k in range(30) for f in ("good", "F57")]
with ThreadPoolExecutor(int(sys.argv[7]) if len(sys.argv) > 7 else 2) as pool, open(res, "a") as fh:
    for r in pool.map(one, jobs):
        fh.write(json.dumps(r) + "\n"); fh.flush()
