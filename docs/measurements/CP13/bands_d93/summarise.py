"""Every range of the D93 measurement: skill (and mean y_pred on the noise run), the
chosen family, run time; mean +- 4.5 sd for the bands."""
import glob, json, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
for f in sorted(R.glob("*.jsonl")):
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    for run in sorted({r["run"] for r in recs}):
        ok = [r for r in recs if r["run"] == run and r["rc"] == 0]
        bad = [r for r in recs if r["run"] == run and r["rc"] != 0]
        if not ok:
            print(f.stem, run, "no finished run", len(bad)); continue
        sk = [r["skill"] for r in ok]; m, s = st.mean(sk), st.stdev(sk) if len(sk) > 1 else 0
        fam = [r["chosen_family"] for r in ok]
        line = (f"{f.stem:5s} {run:21s} n={len(ok)}/{len(ok)+len(bad)} skill {min(sk):+.3f}..{max(sk):+.3f} "
                f"mean {m:+.3f} sd {s:.3f} [band {m-4.5*s:+.3f}..{m+4.5*s:+.3f}] chosen "
                + ", ".join(f"{c} {fam.count(c)}" for c in sorted(set(fam))))
        if ok[0].get("mean_true") is not None:
            mp = [r["mean_pred"] for r in ok]; mm, ms = st.mean(mp), st.stdev(mp)
            line += f" | y_pred mean {min(mp):.1f}..{max(mp):.1f} ({mm:.1f}, sd {ms:.2f}) [band {mm-4.5*ms:.1f}..{mm+4.5*ms:.1f}]"
        secs = sorted(r["seconds"] for r in ok)
        line += f" | {secs[0]:.1f}..{secs[-1]:.1f}s median {st.median(secs):.1f}"
        nc = sum("not_converged" in r["warnings"] for r in ok)
        print(line + (f" | not_converged {nc}" if nc else ""))
