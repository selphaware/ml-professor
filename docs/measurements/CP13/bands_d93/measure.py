"""CP13 band measurement: the three network runs over 30 data seeds (1115 + 100k).

python measure.py PACKAGE_PARENT LABEL RUN[,RUN...] [--seeds 0-29] [--jobs 2]

Writes one JSON line per (run, seed) to results/LABEL.jsonl (appends; a pair already
there is skipped). PACKAGE_PARENT is the folder that holds `mlprofessor/`.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/home/claude/ml-professor")
sys.path.insert(0, str(REPO / "verify"))
import smoke_test as gate  # noqa: E402

PY = "/home/claude/mlprof_venv/bin/python"
NEITHER = ["--no-time-order", "--no-entities"]
RUNS = {
    "network_rings_linear": ("network_rings", ["--profile", "full", "--models", "linear"]),
    "network_rings_both": ("network_rings", ["--profile", "full", "--models", "linear,network"]),
    "network_noise_alone": ("network_noise", ["--profile", "full", "--models", "network"]),
    "network_rare_alone": ("network_rare", ["--profile", "full", "--models", "network"]),
    "models_only_linear": ("models_signal", ["--profile", "fast", "--models", "linear"]),
    "models_cap_one": ("models_signal", ["--profile", "fast", "--max-iter", "1"]),
}


def one(parent, label, run, k):
    dataset, extra = RUNS[run]
    base = gate.SEED + 100 * k
    data = HERE / "data" / str(k) / f"{dataset}.csv"
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        tmp = data.with_suffix(f".{run}.tmp")
        tmp.write_text(gate.dataset_text(dataset, base), encoding="utf-8")
        tmp.replace(data)
    out = HERE / "out" / label / run / str(k)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "mlprofessor", "profile", "--data", str(data), "--target",
           gate.DATASETS[dataset][1], "--out", str(out), "--seed", "0", "--n-jobs", "1"] \
        + extra + NEITHER
    env = dict(gate._tool_env(1))
    t = time.perf_counter()
    proc = subprocess.run(cmd, cwd=parent, env=env, capture_output=True, text=True)
    seconds = round(time.perf_counter() - t, 2)
    rec = {"label": label, "run": run, "k": k, "rc": proc.returncode, "seconds": seconds}
    if proc.returncode != 0:
        rec["stderr"] = proc.stderr[-600:]
        return rec
    doc = json.loads((out / "profile.json").read_text())
    with open(out / "predictions.csv", newline="") as fh:
        table = list(csv.reader(fh))
    preds = [float(r[2]) for r in table[1:]]
    folds = {m["config"]: m["fold_scores"] for m in doc["models"]}
    chosen = doc["headline"]["model"]
    rec.update(skill=doc["headline"]["skill"], score=doc["headline"]["score"], chosen=chosen,
               chosen_family=chosen.rsplit("-", 1)[0],
               mean_pred=sum(preds) / len(preds),
               mean_true=sum(float(r[1]) for r in table[1:]) / len(preds)
               if doc["task"]["type"] == "regression" else None,
               warnings=[w["code"] for w in doc["warnings"]],
               configs=[m["config"] for m in doc["models"]],
               failed=[m["config"] for m in doc["models"] if m["status"] != "fitted"],
               input_models=doc["input"].get("models"), folds=folds)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parent")
    ap.add_argument("label")
    ap.add_argument("runs")
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    res = HERE / "results" / f"{a.label}.jsonl"
    res.parent.mkdir(exist_ok=True)
    done = set()
    if res.exists():
        for line in res.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run"], r["k"]))
    todo = [(run, k) for k in range(lo, hi + 1) for run in a.runs.split(",")
            if (run, k) not in done]
    with ThreadPoolExecutor(a.jobs) as pool, open(res, "a") as fh:
        for rec in pool.map(lambda rk: one(a.parent, a.label, *rk), todo):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("run", "k", "rc", "seconds", "skill",
                                                     "chosen", "mean_pred")}), flush=True)


if __name__ == "__main__":
    main()
