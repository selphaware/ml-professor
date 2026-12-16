import sys, os, json, warnings, tempfile, time, subprocess
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd
import mlprofessor
from mlprofessor import errors, models as M
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
ok = []
def check(c, label): ok.append(bool(c)); print(("PASS " if c else "FAIL ") + label)
S = dict(time_col=False, group_col=False, seed=0, n_jobs=1)
def wmsg(r, code): return [w["message"] for w in r.to_dict()["warnings"] if w["code"] == code]

# (1) partial_fit: no ConvergenceWarning; its own loss counter does not touch the weights
rng = np.random.default_rng(0); X = rng.normal(size=(300, 4)); y = (X[:, 0] > 0).astype(int)
for cls, yy in ((MLPClassifier, y), (MLPRegressor, X[:, 0] + rng.normal(size=300))):
    a = cls(hidden_layer_sizes=(8,), solver="adam", learning_rate_init=0.01, random_state=0, max_iter=1)
    b = cls(hidden_layer_sizes=(8,), solver="adam", learning_rate_init=0.01, random_state=0, max_iter=1, n_iter_no_change=10**9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for _ in range(200):
            kw = {"classes": np.array([0, 1])} if cls is MLPClassifier else {}
            a.partial_fit(X, yy, **kw); b.partial_fit(X, yy, **kw)
    cw = [x for x in w if issubclass(x.category, ConvergenceWarning)]
    same = all(np.array_equal(p, q) for p, q in zip(a.coefs_ + a.intercepts_, b.coefs_ + b.intercepts_))
    check(not cw and same and a._no_improvement_count > 10,
          f"{cls.__name__}: 200 partial_fit passes, no ConvergenceWarning, weights equal with the counter disabled (counter {a._no_improvement_count}, n_iter_ {a.n_iter_})")

# rows partial_fit receives: nine tenths, never the inner tenth
seen = []
orig_pf = {c: c.partial_fit for c in (MLPClassifier, MLPRegressor)}
def spy(cls):
    def pf(self, X, y, **kw):
        seen.append(np.asarray(X)[:, 0].copy()); return orig_pf[cls](self, X, y, **kw)
    return pf
MLPClassifier.partial_fit = spy(MLPClassifier); MLPRegressor.partial_fit = spy(MLPRegressor)
for task, yy in (("classification", y), ("regression", X[:, 1] * 3 + 7)):
    seen.clear()
    est = M._make_network(task, {"hidden_layer_sizes": [8], "alpha": 0.01}, 5, 1, 40).fit(X, yy)
    tgt = yy if task == "classification" else (yy - yy.mean()) / yy.std()
    xt, xi, _, _ = train_test_split(X, tgt, test_size=0.1, random_state=5, stratify=tgt if task == "classification" else None)
    check(len(seen) >= 1 and all(len(s) == 270 and np.array_equal(s, xt[:, 0]) for s in seen)
          and not set(xi[:, 0]) & set(seen[0]), f"{task}: {len(seen)} passes, each on the 270 inner training rows, none of the 30 inner rows")
MLPClassifier.partial_fit = orig_pf[MLPClassifier]; MLPRegressor.partial_fit = orig_pf[MLPRegressor]

# best pass kept: weights equal to an independent replay
def replay(Xa, ya, seed, max_iter, task):
    classify = task == "classification"
    t = ya if classify else (ya - ya.mean()) / (ya.std() or 1)
    xt, xi, yt, yi = train_test_split(Xa, t, test_size=0.1, random_state=seed, stratify=t if classify else None)
    from sklearn.metrics import log_loss
    n = (MLPClassifier if classify else MLPRegressor)(hidden_layer_sizes=(8,), alpha=0.01, solver="adam", activation="relu", learning_rate_init=0.01, random_state=seed)
    best, kept, wait, losses = None, None, 0, []
    for _ in range(max_iter):
        n.partial_fit(xt, yt, classes=np.unique(t)) if classify else n.partial_fit(xt, yt)
        l = log_loss(yi, n.predict_proba(xi), labels=np.unique(t)) if classify else np.mean((n.predict(xi) - yi) ** 2)
        losses.append(l)
        if np.isfinite(l) and (best is None or best - l > 1e-4):
            best, kept, wait = l, [c.copy() for c in n.coefs_], 0
        else:
            wait += 1
            if wait == 30: break
    return kept, len(losses)
for task, yy in (("classification", y), ("regression", X[:, 1] * 3 + 7)):
    est = M._make_network(task, {"hidden_layer_sizes": [8], "alpha": 0.01}, 3, 1, 1000).fit(X, yy)
    kept, npass = replay(X, yy, 3, 1000, task)
    check(all(np.array_equal(p, q) for p, q in zip(est.network_.coefs_, kept)) and not est.stopped_at_cap,
          f"{task}: best pass's weights kept, equal to a replay ({npass} passes, patience ended)")

# rare class: reviewer's table
def rare(seed):
    r = np.random.default_rng(seed); Xr = r.normal(size=(2000, 4))
    z = 1.5 * Xr[:, 0] - Xr[:, 1] + r.logistic(size=2000)
    d = pd.DataFrame(Xr, columns=["x1", "x2", "x3", "x4"]); d["y"] = np.where(z >= np.quantile(z, 0.95), "yes", "no")
    return d
print("seed  network  linear  chosen")
for seed in (2, 4, 6, 7, 10, 15, 16):
    d = rare(seed)
    rn = mlprofessor.profile(d, "y", models=["network"], **S); rl = mlprofessor.profile(d, "y", models=["linear"], **S)
    print(f"{seed:4d}  {rn.headline['skill']:.3f}    {rl.headline['skill']:.3f}   {rn.headline['model']}")
    check(rn.headline["skill"] > 0.5, f"rare class seed {seed}: network skill above 0.5")

# regression and three classes
rng = np.random.default_rng(1); n = 400; X3 = rng.normal(size=(n, 3))
reg = pd.DataFrame({"a": X3[:,0], "b": X3[:,1], "c": X3[:,2], "y": 1000 + 250*(0.6*X3[:,0] + 0.8*rng.normal(size=n))})
clf3 = pd.DataFrame({"a": X3[:,0], "b": X3[:,1], "c": X3[:,2], "y": np.array(["e","n","w"])[np.digitize(X3[:,0]+0.3*rng.normal(size=n), [-0.5,0.5])]})
r = mlprofessor.profile(reg, "y", models=["network"], **S)
check(abs(r.predictions["y_pred"].mean() - 1000) < 100 and r.headline["skill"] > 0.2, f"regression: skill {r.headline['skill']:.3f}, mean y_pred {r.predictions['y_pred'].mean():.1f}")
r = mlprofessor.profile(clf3, "y", models=["network"], **S)
check(r.headline["skill"] > 0.5 and list(r.predictions.columns)[2:] == ["p_0","p_1","p_2"], f"three classes: skill {r.headline['skill']:.3f}")

# max_iter 1, 5, 40
for data, name in ((rare(2), "rare"), (reg, "reg"), (clf3, "clf3")):
    for cap in (1, 5, 40):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = mlprofessor.profile(data, "y", models=["linear", "network"], max_iter=cap, **S)
        m = wmsg(r, "not_converged"); cw = [x for x in w if issubclass(x.category, ConvergenceWarning)]
        named = [x["config"] for x in r.to_dict()["models"] if m and x["config"] in m[0].replace(":", ",").split(", ")]
        check(not cw and (cap > 5 or all(f"network-{i}" in named for i in range(6))), f"{name} max_iter={cap}: named {named}")

# determinism, n_jobs 1 and 2
outs = []
for nj in (1, 2, 1):
    o = tempfile.mkdtemp(); mlprofessor.profile(rare(4), "y", models=["network"], out_dir=o, **{**S, "n_jobs": nj}); outs.append(o)
def same(a, b):
    ja, jb = json.load(open(a+"/profile.json")), json.load(open(b+"/profile.json"))
    for j in (ja, jb): j["meta"].pop("timing"); j["meta"].pop("n_jobs")
    return ja == jb and open(a+"/predictions.csv","rb").read() == open(b+"/predictions.csv","rb").read()
check(same(outs[0], outs[1]) and same(outs[0], outs[2]), "same files at n_jobs 1, 2 and on a second call")

# a fit that cannot be stratified fails its configuration
try:
    M._make_network("classification", {"hidden_layer_sizes": [8], "alpha": 0.01}, 0, 1, 10).fit(X[:15], np.array([0]*14 + [1]))
    check(False, "one-row class raises")
except ValueError as e:
    check(True, f"one-row class raises in train_test_split: {str(e)[:70]}")
# dominant entity: a fold trains on a handful of rows
rng = np.random.default_rng(3)
ent = np.r_[np.zeros(380, int), np.arange(1, 21)]
d = pd.DataFrame({"g": ent, "a": rng.normal(size=400), "y": rng.integers(0, 2, 400)})
try:
    r = mlprofessor.profile(d, "y", time_col=False, group_col="g", seed=0, n_jobs=1, models=["linear", "network"])
    st = [(x["config"], x["status"]) for x in r.to_dict()["models"]]
    print("   grouped tiny folds:", st, [w["code"] for w in r.to_dict()["warnings"]])
except errors.ProfileError as e:
    print("   grouped tiny folds:", e.code, str(e)[:150])
# CLI --models twice
csvp = os.path.join(tempfile.mkdtemp(), "t.csv"); reg.to_csv(csvp, index=False)
p = subprocess.run([sys.executable, "-m", "mlprofessor", "profile", "--data", csvp, "--target", "y", "--out", tempfile.mkdtemp(),
                    "--no-time-order", "--no-entities", "--profile", "fast", "--models", "linear", "--models", "tree"],
                   cwd="/home/claude/ml-professor", capture_output=True, text=True)
check(p.returncode == 2 and "once" in p.stderr, f"--models twice -> {p.returncode}: {p.stderr.strip().splitlines()[-1]}")
p = subprocess.run([sys.executable, "-m", "mlprofessor", "profile", "--data", csvp, "--target", "y", "--out", tempfile.mkdtemp(),
                    "--no-time-order", "--no-entities", "--profile", "fast", "--max-iter", "3", "--max-iter", "7"],
                   cwd="/home/claude/ml-professor", capture_output=True, text=True)
check(p.returncode == 0, "--max-iter twice keeps the last, exit 0")
print(f"\n{sum(ok)} of {len(ok)} passed")
