from common import *
import hashlib, shutil, pathlib
def files(df, tag, **kw):
    d = pathlib.Path(f"/home/claude/scratch/review12b/det_{SIDE}_{tag}")
    shutil.rmtree(d, ignore_errors=True)
    r = run(df, out_dir=str(d), **kw)
    doc = json.loads((d / "profile.json").read_text())
    doc["meta"].pop("timing", None); nj = doc["meta"].pop("n_jobs", None)
    return hashlib.sha256((d / "predictions.csv").read_bytes()).hexdigest()[:16], hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16], r.get("skill"), r["pywarnings"]
rng = np.random.default_rng(11)
n = 600
x = rng.normal(size=(n, 3))
clf = rare_table(5, 0.2, n=600)
reg = pd.DataFrame(x, columns=["a", "b", "c"]); reg["y"] = 1000 + 100 * (np.sin(2 * x[:, 0]) + 0.5 * rng.normal(size=n))
three = pd.DataFrame(x, columns=["a", "b", "c"]); z = x[:, 0] + 0.5 * rng.normal(size=n); three["y"] = np.where(z > 0.8, "hi", np.where(z < -0.2, "lo", "mid"))
for name, df in (("clf", clf), ("reg", reg), ("three", three)):
    a = files(df, name + "_a", models=["linear", "network"], n_jobs=1)
    b = files(df, name + "_b", models=["linear", "network"], n_jobs=1)
    c = files(df, name + "_c", models=["linear", "network"], n_jobs=2)
    print(SIDE, name, "twice same:", a[:2] == b[:2], "n_jobs 1 vs 2 same:", a[:2] == c[:2], "skill", a[2], "pywarnings", a[3], c[3])
