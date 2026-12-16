import json, statistics as st, sys
from pathlib import Path
R = Path(__file__).resolve().parent
for f in sorted(R.glob("*.jsonl")):
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    for run in sorted({r["run"] for r in recs}):
        rs = [r for r in recs if r["run"] == run]
        ok = [r for r in rs if r["rc"] == 0]
        line = f"{f.stem:6s} {run:22s} n={len(ok)}/{len(rs)}"
        if ok:
            sk = [r["skill"] for r in ok]
            line += (f" skill {min(sk):+.3f}..{max(sk):+.3f} mean {st.mean(sk):+.3f} "
                     f"sd {st.stdev(sk) if len(sk) > 1 else 0:.3f}")
            fams = [r["chosen_family"] for r in ok]
            line += " chosen " + ", ".join(f"{c} {fams.count(c)}" for c in sorted(set(fams)))
            if ok[0].get("mean_true") is not None:
                mp = [r["mean_pred"] for r in ok]
                line += (f" | mean y_pred {min(mp):.1f}..{max(mp):.1f} mean {st.mean(mp):.1f} "
                         f"sd {st.stdev(mp) if len(mp) > 1 else 0:.2f}")
            secs = [r["seconds"] for r in ok]
            line += f" | {min(secs):.1f}..{max(secs):.1f}s"
            conv = sum("not_converged" in r["warnings"] for r in ok)
            line += f" | not_converged {conv}"
        print(line)
        bad = [r for r in rs if r["rc"] != 0]
        for r in bad[:3]:
            print("   rc", r["rc"], r["k"], r.get("stderr", "")[-200:])
