"""Compare every older run's predictions.csv byte for byte and profile.json without
meta.timing and input.roles, baseline (before CP12) against now."""
import json, sys
from pathlib import Path
before, after = Path(sys.argv[1]), Path(sys.argv[2])
same = differ = 0
for run in sorted(p.name for p in before.iterdir() if p.is_dir()):
    a, b = before / run, after / run
    for name in ("predictions.csv", "profile.json"):
        fa, fb = a / name, b / name
        if not fa.exists() and not fb.exists():
            continue
        if fa.exists() != fb.exists():
            print("PRESENCE DIFFERS", run, name); differ += 1; continue
        if name == "predictions.csv":
            ok = fa.read_bytes() == fb.read_bytes()
        else:
            da, db = json.loads(fa.read_text()), json.loads(fb.read_text())
            for d in (da, db):
                d["meta"].pop("timing", None)
            roles_b = db["input"].pop("roles", "MISSING")
            if roles_b != {}:
                print("input.roles not {}", run, roles_b); differ += 1
            ok = da == db
        if ok:
            same += 1
        else:
            print("DIFFERS", run, name); differ += 1
print(f"{same} files identical, {differ} differences")
