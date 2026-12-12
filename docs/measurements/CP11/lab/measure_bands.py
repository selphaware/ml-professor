"""Bands `signal_multi` and `noise_multi` by the method of spec 10.1 (D35, 10.12).

Data seed k of a gate table is the gate's base seed 1115 + 100 k, k = 0..29, made by the
gate's own builders (`dataset_text(name, base)`, so the dataset's position in DATASETS is
added as for every gate table); the tool's seed is 0, fast profile, one thread, the gate's
own flags (`--no-time-order --no-entities`). Implementations: the application (repo
mlprofessor/), the good reference fixture, and the broken copy each band must catch (F37 on
signal_multi, F1 on noise_multi). At most two runs at a time.

Writes one TSV per (dataset, implementation) under <work>/band_tsv/, and prints the summary.
Resumable: a run whose out folder already holds profile.json (or rc file) is not run again.

Copied into docs/measurements/CP11/lab/ from the gate author's scratch folder and made
portable: the repo root is found from this file's location, the interpreter is the one
running the script, and everything it writes goes to the work folder (`--work`, else
`MLPROF_LAB_WORK`, else `mlprof-lab-cp11` in the system's temporary folder). The broken
copies (`<work>/fx/<name>/mlprofessor`) are made from `verify/reference/mlprofessor` with
`_variant.BROKEN` set (None for `good`). Each run is a command-line run of the copy
(`python -m mlprofessor profile ...`) started in the copy's folder.

Run: python -B measure_bands.py [--work DIR] [--seeds 30]
"""
import csv
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PY = sys.executable


def _option(name, default):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


HERE = Path(_option("--work", os.environ.get("MLPROF_LAB_WORK")
                    or Path(tempfile.gettempdir()) / "mlprof-lab-cp11")) / "bands"
SEED_COUNT = int(_option("--seeds", "30"))
sys.argv = ["measure"]
spec = importlib.util.spec_from_file_location("gate", REPO / "verify" / "smoke_test.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

IMPLS = {"app": REPO, "good": HERE / "fx" / "good", "F37": HERE / "fx" / "F37",
         "F1": HERE / "fx" / "F1"}


def place_fixture(name):
    """A copy of the reference with `_variant.BROKEN` set, made once."""
    target = HERE / "fx" / name / "mlprofessor"
    if target.is_dir():
        return
    shutil.copytree(REPO / "verify" / "reference" / "mlprofessor", target,
                    ignore=shutil.ignore_patterns("__pycache__"))
    variant = target / "_variant.py"
    broken = None if name == "good" else name
    text, n = re.subn(r"^BROKEN = None$", f"BROKEN = {broken!r}", variant.read_text(),
                      flags=re.M)
    if n != 1:
        raise SystemExit("could not set BROKEN in the copy")
    variant.write_text(text)
PLAN = {"signal_multi": ["good", "app", "F37"], "noise_multi": ["good", "app", "F1"]}
SEEDS = range(SEED_COUNT)


def data_path(name, k):
    path = HERE / "band_data" / f"{name}_k{k:02d}.csv"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(gate.dataset_text(name, gate.SEED + 100 * k), encoding="utf-8")
    return path


def one(job):
    name, impl, k = job
    out = HERE / "band_runs" / impl / name / f"k{k:02d}"
    rc_file = out / "rc.txt"
    if not rc_file.is_file():
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        for v in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME"):
            env.pop(v, None)
        env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        cmd = [PY, "-m", "mlprofessor", "profile", "--data", str(data_path(name, k)),
               "--target", gate.DATASETS[name][1], "--out", str(out), "--profile", "fast",
               "--seed", "0", "--n-jobs", "1"] + gate.RUNS[name][1]
        proc = subprocess.run(cmd, cwd=str(IMPLS[impl]), env=env, capture_output=True,
                              text=True, timeout=600)
        (out / "stderr.txt").write_text(proc.stderr)
        rc_file.write_text(str(proc.returncode))
    rc = int(rc_file.read_text())
    row = {"k": k, "data_seed": gate.SEED + 100 * k, "rc": rc}
    if rc == 0:
        doc = json.loads((out / "profile.json").read_text())
        h = doc["headline"]
        cs = h.get("class_scores") or []
        rows = {r["item"]: r["count"] for r in doc["rows"]}
        row.update(skill=h["skill"], score=h["score"], model=h["model"], p_value=h["p_value"],
                   top_class=max(cs, key=lambda c: c["score"])["class"] if cs else "",
                   class_scores=";".join(f"{c['class']}={c['score']:.4f}/{c['n_holdout']}"
                                         for c in cs),
                   task=f"{doc['task']['type']}/{doc['task']['decided_by']}/"
                        f"{doc['task']['n_distinct']}/{','.join(map(str, doc['task']['classes']))}",
                   training=rows.get("training"), holdout=rows.get("holdout"),
                   roles=";".join(f"{c['name']}:{c['role']}" for c in doc["columns"]),
                   warnings=";".join(sorted(f"{w['code']}:{w['column']}" for w in doc["warnings"])))
    return name, impl, row


def main():
    for name in ("good", "F37", "F1"):
        place_fixture(name)
    jobs = [(name, impl, k) for name, impls in PLAN.items() for k in SEEDS for impl in impls]
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for done, (name, impl, row) in enumerate(pool.map(one, jobs), 1):
            results.setdefault((name, impl), []).append(row)
            print(f"[{done}/{len(jobs)}] {name} {impl} k={row['k']} rc={row['rc']} "
                  f"skill={row.get('skill')} top={row.get('top_class')}", flush=True)
    tsv = HERE / "band_tsv"
    tsv.mkdir(exist_ok=True)
    fields = ["k", "data_seed", "rc", "skill", "score", "model", "p_value", "top_class",
              "class_scores", "task", "training", "holdout", "roles", "warnings"]
    for (name, impl), rows in sorted(results.items()):
        with open(tsv / f"{name}__{impl}.tsv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fields, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["k"]))
    print(f"\nSUMMARY (headline.skill over {SEED_COUNT} data seeds)")
    for (name, impl), rows in sorted(results.items()):
        skills = [r["skill"] for r in rows if r["rc"] == 0]
        m, sd = statistics.mean(skills), statistics.stdev(skills)
        tops = sum(r.get("top_class") == "west" for r in rows)
        models = {}
        for r in rows:
            models[r.get("model")] = models.get(r.get("model"), 0) + 1
        print(f"{name:13s} {impl:5s} n={len(skills)} {min(skills):+.3f} to {max(skills):+.3f} "
              f"(mean {m:+.3f}, sd {sd:.3f}); mean +- 4.5 sd {m - 4.5 * sd:+.3f} to "
              f"{m + 4.5 * sd:+.3f}; west top on {tops}; models {models}")


if __name__ == "__main__":
    main()
