"""Compare gate run folders of the build with the baseline copy."""
import json, os, sys
NEW = "/home/claude/ml-professor/verify/artifacts/runs"
OLD = "/home/claude/scratch/baseline12_runs"
DEFAULTS = {"full": ["linear", "forest", "boosting"], "fast": ["linear", "tree"]}
compared, diffs, skipped = 0, [], []
for run in sorted(os.listdir(OLD)):
    old, new = os.path.join(OLD, run), os.path.join(NEW, run)
    if not os.path.isdir(new):
        skipped.append(run); continue
    compared += 1
    for name in ("predictions.csv",):
        a, b = os.path.join(old, name), os.path.join(new, name)
        if os.path.exists(a) != os.path.exists(b):
            diffs.append((run, name, "presence")); continue
        if os.path.exists(a) and open(a, "rb").read() != open(b, "rb").read():
            diffs.append((run, name, "bytes"))
    a, b = os.path.join(old, "profile.json"), os.path.join(new, "profile.json")
    if os.path.exists(a) != os.path.exists(b):
        diffs.append((run, "profile.json", "presence")); continue
    if not os.path.exists(a):
        continue
    da, db = json.load(open(a)), json.load(open(b))
    da["meta"].pop("timing"); db["meta"].pop("timing")
    m, it = db["input"].pop("models", "MISSING"), db["input"].pop("max_iter", "MISSING")
    if m != DEFAULTS[db["meta"]["profile"]] or it != 1000:
        diffs.append((run, "input.models/max_iter", (m, it)))
    if da != db:
        diffs.append((run, "profile.json", "content"))
extra = sorted(set(os.listdir(NEW)) - set(os.listdir(OLD)))
print("compared", compared, "differences", len(diffs))
for d in diffs: print(" ", d)
print("missing in build:", skipped)
print("new run folders not in baseline:", extra)
