"""Per-fit diagnosis of a rare-class run: passes, kept pass, inner rows of the rare class."""
import sys
sys.argv = ["mech.py"] + sys.argv[1:]
import mech
from common import *
share, seed = float(sys.argv[1]), int(sys.argv[2])
df = rare_table(seed, share)
r = run(df, models=["network"])
print("skill", r["skill"], r["model"], r["warn"])
for m in r["models"]: print("  ", m[0], round(m[2], 4), [round(s, 3) for s in m[3]])
import collections
for f in mech.FITS:
    print("cfg", f["cfg"], "n", f["n"], "inner", f["n_inner"], f["inner_counts"], "passes", f["passes"], "kept pass", f["best_pass"], "best loss %.5f last %.5f" % (f["best"], f["last"]), "same", f["same"])
