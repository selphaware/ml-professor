"""Every run folder of the gate, before and after: the same predictions to the byte, and the
same profile.json but for meta.timing and the two new keys of `input`."""
import json, sys
from pathlib import Path
old, new = Path(sys.argv[1]), Path(sys.argv[2]); bad = same = stops = 0
for a in sorted(old.iterdir()):
    b = new / a.name
    if not a.is_dir(): continue
    if not b.exists(): print("missing", a.name); bad += 1; continue
    pa, pb = a / "profile.json", b / "profile.json"
    if pa.exists() != pb.exists(): print("one stopped", a.name); bad += 1; continue
    if not pa.exists():
        stops += 1
        for f in ("stderr.txt", "output.txt", "log.txt"):
            if (a / f).exists() and (a / f).read_text() != (b / f).read_text(): print("stop differs", a.name); bad += 1
        continue
    x, y = json.loads(pa.read_text()), json.loads(pb.read_text())
    for d in (x, y): d["meta"].pop("timing", None)
    for d in (x, y): d["input"]["source"] = Path(str(d["input"]["source"])).name
    extra = {k: y["input"].pop(k) for k in ("folds", "params") if k in y["input"] and k not in x["input"]}
    if extra != {"folds": 5, "params": {}}: print("new keys", a.name, extra); bad += 1
    if x != y or (a / "predictions.csv").read_bytes() != (b / "predictions.csv").read_bytes():
        print("differs", a.name, [k for k in x if x[k] != y.get(k)]); bad += 1
    else: same += 1
print(f"{same} finished runs the same, {stops} stops, {bad} differences")
