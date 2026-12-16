"""Compare gate run folders with the baseline copies."""
import json, os, sys, filecmp
NEW = "/home/claude/ml-professor/verify/artifacts/runs"
OLD = "/home/claude/scratch/baseline_runs"
diffs, n = [], 0
for run in sorted(os.listdir(NEW)):
    new, old = os.path.join(NEW, run), os.path.join(OLD, run)
    if not os.path.isdir(old):
        diffs.append(f"{run}: no baseline folder"); continue
    n += 1
    nf, of = set(os.listdir(new)), set(os.listdir(old))
    if nf != of:
        diffs.append(f"{run}: files differ {sorted(nf ^ of)}")
    for name in sorted(nf & of):
        a, b = os.path.join(new, name), os.path.join(old, name)
        if name.endswith(".json"):
            da, db = json.load(open(a)), json.load(open(b))
            da["meta"].pop("timing", None); db["meta"].pop("timing", None)
            r = da["input"].pop("roles", "MISSING")
            if r != {}:
                diffs.append(f"{run}: input.roles = {r!r}")
            if da != db:
                diffs.append(f"{run}: profile.json differs")
        elif not filecmp.cmp(a, b, shallow=False):
            diffs.append(f"{run}: {name} differs")
for run in sorted(set(os.listdir(OLD)) - set(os.listdir(NEW))):
    diffs.append(f"{run}: baseline only")
print("compared", n)
print("\n".join(diffs) or "no differences")
