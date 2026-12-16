import sys
which = sys.argv[1]
sys.argv = ["mech.py"]
import mech
from common import *
rng = np.random.default_rng(200)
n = 1500
x = rng.normal(size=(n, 4)); sig = np.sin(2 * x[:, 0]) + x[:, 1] ** 2
t2 = rng.standard_t(2, size=n)
y = {"one_extreme": np.where(np.arange(n) == 37, 1e6, sig + 0.3 * rng.normal(size=n)),
     "clean": sig + 0.3 * rng.normal(size=n)}[which]
df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"]); df["y"] = y
r = run(df, models=["network"])
print(which, "skill", r["skill"], r["model"], r["warn"])
for m in r["models"]: print("  ", m[0], m[1], "%.4g" % m[2], ["%.3g" % s for s in m[3]])
for f in mech.FITS:
    has = 37 in f["idx"]
    print("cfg", f["cfg"], "n", f["n"], "row37 in fit", has, "sd %.4g" % f["sd"], "passes", f["passes"], "kept", f["best_pass"], "best loss %.3g last %.3g" % (f["best"], f["last"]), "same", f["same"])
