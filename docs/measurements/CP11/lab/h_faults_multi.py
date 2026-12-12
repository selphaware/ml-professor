"""H. F36 and F42 on the gate's `signal_multi` over 30 data seeds (the reference's broken
copies), beside the good reference.

Run (from anywhere): python -B h_faults_multi.py [--work DIR] [--seeds 30]

Copies `verify/reference/mlprofessor` to `<work>/variants/<name>/mlprofessor` with
`_variant.BROKEN` set (None for `good`, "F36", "F42"), and runs each copy in a process
of its own, in-process `profile()` on the gate's own `signal_multi` table at data seed
k (written by the gate's builder `dataset_text`, read-only import of
`verify/smoke_test.py`), with the gate's flags (no time order, no entities), fast
profile, tool seed 0, one thread. Prints, for each copy: the header of the predictions,
and where the `p_i` columns are there, the largest and smallest difference between
`headline.score` and the plain mean of the class values recomputed from them with the
copy's own `stages.class_roc_auc` (multi.headline_recomputed asks for equality). F37 and
F1 were measured by the gate author (`measure_bands.py`).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import lab11

VARIANTS = (None, "F36", "F42")


def place(work, broken):
    name = broken or "good"
    target = Path(work) / "variants" / name / "mlprofessor"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(lab11.REPO / "verify" / "reference" / "mlprofessor", target,
                    ignore=shutil.ignore_patterns("__pycache__"))
    variant = target / "_variant.py"
    text = variant.read_text()
    new, n = re.subn(r"^BROKEN = None$", f"BROKEN = {broken!r}", text, flags=re.M)
    if n != 1:
        raise SystemExit("could not set BROKEN in the copy")
    variant.write_text(new)
    return target.parent


def worker(root, out, seeds, work):
    sys.path.insert(0, str(root))
    import importlib.util
    import mlprofessor
    import numpy as np
    stages = importlib.import_module("mlprofessor.stages")
    sys.argv = ["gate"]
    spec = importlib.util.spec_from_file_location(
        "gate", lab11.REPO / "verify" / "smoke_test.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    data = Path(work) / "variants" / "data"
    data.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for k in range(seeds):
            path = data / f"signal_multi_k{k:02d}.csv"
            if not path.is_file():
                path.write_text(gate.dataset_text("signal_multi", gate.SEED + 100 * k),
                                encoding="utf-8")
            result = mlprofessor.profile(str(path), "region", time_col=False, group_col=False,
                                         profile="fast", seed=0, n_jobs=1)
            doc = result.to_dict()
            pred = result.predictions
            rec = {"k": k, "header": list(pred.columns), "score": doc["headline"]["score"],
                   "skill": doc["headline"]["skill"]}
            classes = [str(c) for c in doc["task"]["classes"]]
            cols = [f"p_{i}" for i in range(len(classes))]
            if all(c in pred.columns for c in cols):
                code = {c: i for i, c in enumerate(classes)}
                y = np.array([code[str(v)] for v in pred["y_true"]])
                values = stages.class_roc_auc(y, pred[cols].to_numpy(dtype=float))
                rec["plain_mean"] = float(np.mean(values))
                rec["class_scores_match"] = all(
                    abs(cs["score"] - v) <= 1e-12
                    for cs, v in zip(doc["headline"]["class_scores"], values))
            fh.write(json.dumps(rec) + "\n")


def main(argv):
    if argv and argv[0] == "worker":
        worker(Path(argv[1]), argv[2], int(argv[3]), argv[4])
        return
    args = lab11.parse_args(argv, __doc__)
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    outs = {}
    pending = list(VARIANTS)
    while pending:                       # at most two processes at a time
        batch, pending = pending[:2], pending[2:]
        procs = []
        for broken in batch:
            root = place(args.work, broken)
            out = Path(args.work) / f"h_{broken or 'good'}.jsonl"
            outs[broken or "good"] = out
            procs.append(subprocess.Popen(
                [lab11.PY, "-B", __file__, "worker", str(root), str(out), str(args.seeds),
                 str(args.work)], env=env, cwd=str(args.work)))
        for p in procs:
            if p.wait() != 0:
                raise SystemExit("a worker failed")
    say = lab11.Tee()
    say("H. F36 and F42 on signal_multi, 30 data seeds (gate's table and flags, fast "
        "profile, tool seed 0)")
    for name, path in outs.items():
        recs = lab11.load(path)
        headers = sorted({",".join(r["header"]) for r in recs})
        say(f"-- {name}: {len(recs)} runs; predictions header(s): {headers}")
        with_p = [r for r in recs if "plain_mean" in r]
        if with_p:
            gaps = [r["score"] - r["plain_mean"] for r in with_p]
            say(f"   headline.score minus the plain mean recomputed from p_i: "
                f"{min(gaps):+.6f} to {max(gaps):+.6f}; zero on "
                f"{sum(abs(g) <= 1e-12 for g in gaps)} of {len(gaps)}; class scores equal "
                f"to the recomputed values on {sum(r['class_scores_match'] for r in with_p)}")
        else:
            say("   no p_i columns: the headline cannot be recomputed on any seed")
        say(f"   headline skill {lab11.span([r['skill'] for r in recs])}")


if __name__ == "__main__":
    main(sys.argv[1:])
