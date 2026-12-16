import sys, os, json, warnings, tempfile, time, subprocess, filecmp
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd
import mlprofessor
from mlprofessor import errors, extensions, models as M
from sklearn.exceptions import ConvergenceWarning

rng = np.random.default_rng(1)
n = 400
X = rng.normal(size=(n, 3))
clf2 = pd.DataFrame({"a": X[:,0], "b": X[:,1], "c": X[:,2],
                     "y": (X[:,0] + rng.normal(size=n)*0.5 > 0).astype(int)})
clf3 = pd.DataFrame({"a": X[:,0], "b": X[:,1], "c": X[:,2],
                     "y": np.array(["e","n","w"])[np.digitize(X[:,0]+0.3*rng.normal(size=n), [-0.5,0.5])]})
reg = pd.DataFrame({"a": X[:,0], "b": X[:,1], "c": X[:,2],
                    "y": 1000 + 250*(0.6*X[:,0] + 0.8*rng.normal(size=n))})
S = dict(time_col=False, group_col=False, seed=0, n_jobs=1)
ok = []
def check(cond, label):
    ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + label)

def codes(r): return [w["code"] for w in r.to_dict()["warnings"]]
def wmsg(r, code): return [w["message"] for w in r.to_dict()["warnings"] if w["code"] == code]

# --- InputError cases
bad_models = ["linear", ["linear", 3], [], set(), ["Linear"], ["lin"], {"linear": 1}, 5, iter(["linear"])]
for bm in bad_models:
    try: mlprofessor.profile(clf2, "y", models=bm, **S); check(False, f"models={bm!r} refused")
    except errors.InputError as e: check(True, f"models={bm!r} InputError: {str(e)[:70]}")
for name in ("forest", "boosting", "network"):
    try: mlprofessor.profile(clf2, "y", profile="fast", models=["linear", name], **S); check(False, name)
    except errors.InputError as e: check(name in str(e) and "full" in str(e), f"fast refuses {name}")
for bi in [0, -1, True, False, 1.0, "5", None, np.float64(3)]:
    try: mlprofessor.profile(clf2, "y", max_iter=bi, **S); check(False, f"max_iter={bi!r}")
    except errors.InputError: check(True, f"max_iter={bi!r} InputError")
# before anything is loaded: a path that does not exist still gives InputError
try: mlprofessor.profile("/nonexistent.csv", "y", models="linear", **S); check(False, "before load")
except errors.InputError: check(True, "InputError before loading")
r = mlprofessor.profile(clf2, "y", profile="fast", max_iter=np.int64(5), **S)
check(r.to_dict()["input"]["max_iter"] == 5 and type(r.to_dict()["input"]["max_iter"]) is int, "numpy int max_iter accepted, held as int")

# --- order and repeats
for m in (["tree", "linear"], ("linear", "tree", "tree"), {"tree", "linear"}, frozenset(["linear","tree"])):
    r = mlprofessor.profile(clf2, "y", profile="fast", models=m, **S)
    d = r.to_dict()
    check([x["config"] for x in d["models"]] == ["linear-0", "tree-0"] and d["input"]["models"] == ["linear","tree"]
          and "default_family_left_out" not in codes(r), f"fast models={m!r} -> fixed order, no left-out")

# --- each family alone and all five, full
for name, data in (("clf2", clf2), ("clf3", clf3), ("reg", reg)):
    for fam in M.FAMILY_NAMES:
        t0 = time.time()
        r = mlprofessor.profile(data, "y", models=[fam], **S); d = r.to_dict()
        cfgs = [x["config"] for x in d["models"]]
        nexp = 1 if fam == "tree" else 6
        check(cfgs == [f"{fam}-{i}" for i in range(nexp)] and d["input"]["models"] == [fam]
              and all(x["status"] == "fitted" for x in d["models"]),
              f"{name} {fam} alone: {len(cfgs)} configs, skill {d['headline']['skill']:.3f}, {time.time()-t0:.1f}s")
        lo = wmsg(r, "default_family_left_out")
        defaults_missing = [f for f in ("linear","forest","boosting") if f != fam]
        check(len(lo) == 1 and all(f in lo[0] for f in defaults_missing) and "models" in lo[0], f"  left-out names {defaults_missing}")
    r = mlprofessor.profile(data, "y", models=list(reversed(M.FAMILY_NAMES)), **S); d = r.to_dict()
    check(d["cv"]["n_configurations"] == 25 and d["input"]["models"] == list(M.FAMILY_NAMES)
          and "default_family_left_out" not in codes(r)
          and list(dict.fromkeys(x["family"] for x in d["models"])) == list(M.FAMILY_NAMES),
          f"{name} all five: 25 configs, chosen {d['headline']['model']}")
    if name == "reg":
        net = [x for x in d["models"] if x["family"] == "network"]
        print("   network params:", [x["params"] for x in net])
        check([x["params"] for x in net] == [{"hidden_layer_sizes": [100], "alpha": 0.0001},
               {"hidden_layer_sizes": [100], "alpha": 0.01}, {"hidden_layer_sizes": [32], "alpha": 0.0001},
               {"hidden_layer_sizes": [32], "alpha": 0.01}, {"hidden_layer_sizes": [64, 32], "alpha": 0.0001},
               {"hidden_layer_sizes": [64, 32], "alpha": 0.01}], "network params")
        tr = [x for x in d["models"] if x["family"] == "tree"]
        check([x["config"] for x in tr] == ["tree-0"] and tr[0]["params"] == {}, "tree under full is tree-0")
    if name == "clf3":
        r = mlprofessor.profile(data, "y", models=["network"], **S)
        check(list(r.predictions.columns) == ["row","y_true","p_0","p_1","p_2"]
              and np.allclose(r.predictions[["p_0","p_1","p_2"]].sum(axis=1), 1), "network multiclass predictions")

# --- default_family_left_out present / absent
r = mlprofessor.profile(clf2, "y", profile="fast", models=["linear"], **S)
check(len(wmsg(r, "default_family_left_out")) == 1 and "tree" in wmsg(r,"default_family_left_out")[0], "fast linear alone: left out names tree")
print("   message:", wmsg(r, "default_family_left_out")[0])
r = mlprofessor.profile(clf2, "y", profile="fast", **S)
check("default_family_left_out" not in codes(r) and r.to_dict()["input"]["models"] == ["linear","tree"], "fast None: no warning")
r = mlprofessor.profile(clf2, "y", models=["linear","forest","boosting","network"], **S)
check("default_family_left_out" not in codes(r), "full defaults + network: no warning")
r = mlprofessor.profile(clf2, "y", models=["linear","forest","boosting"], **S)
check("default_family_left_out" not in codes(r), "full defaults named: no warning")

# --- the seam
seam_fams = [{"name": "mine", "grid": [{}], "make": lambda t, p, s, j: __import__("sklearn.linear_model").linear_model.LogisticRegression(max_iter=1)}]
with extensions.use(families=seam_fams):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = mlprofessor.profile(clf2, "y", models=["linear"], **S)
    d = r.to_dict()
    check([x["config"] for x in d["models"]] == ["mine-0"] and d["input"]["models"] == ["mine"]
          and "default_family_left_out" not in codes(r) and "not_converged" not in codes(r),
          "seam: its families run, no left-out, no not_converged")
    check(any(issubclass(x.category, ConvergenceWarning) for x in w), "seam fit's ConvergenceWarning not taken")
    try: mlprofessor.profile(clf2, "y", models=["bogus"], **S); check(False, "seam validates")
    except errors.InputError: check(True, "seam: models still validated")
    try: mlprofessor.profile(clf2, "y", profile="fast", models=["network"], **S); check(False, "seam fast")
    except errors.InputError: check(True, "seam: fast refusal still applies")

# --- not_converged
def run_w(data, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = mlprofessor.profile(data, "y", **{**S, **kw})
    cw = [x for x in w if issubclass(x.category, ConvergenceWarning)]
    return r, cw
r, cw = run_w(clf2, models=["linear"], max_iter=1)
m = wmsg(r, "not_converged")
check(len(m) == 1 and all(f"linear-{i}" in m[0] for i in range(6)) and "max_iter" in m[0] and "1" in m[0] and not cw,
      "max_iter=1 linear full: one warning naming linear configs; no ConvergenceWarning")
print("   message:", m)
r, cw = run_w(clf2, models=["network"], max_iter=1)
m = wmsg(r, "not_converged")
check(len(m) == 1 and "network-0" in m[0] and not cw, "max_iter=1 network: warning, no ConvergenceWarning")
r, cw = run_w(reg, models=["network"], max_iter=1)
check(len(wmsg(r, "not_converged")) == 1 and not cw, "max_iter=1 network regression")
r, cw = run_w(reg, models=["linear","tree","forest","boosting"], max_iter=1)
check("not_converged" not in codes(r) and not cw, "max_iter=1 ridge/tree/forest/boosting: none")
r, cw = run_w(clf2, models=["tree","forest","boosting"], max_iter=1)
check("not_converged" not in codes(r) and not cw, "max_iter=1 tree/forest/boosting clf: none")
r, cw = run_w(clf2, models=list(M.FAMILY_NAMES))
check("not_converged" not in codes(r) and not cw, "default cap on easy table: none")
r, cw = run_w(clf3, models=["linear","network"], max_iter=2)
check(len(wmsg(r, "not_converged")) == 1 and not cw, "multiclass max_iter=2")
print("   message:", wmsg(r, "not_converged"))
# final fit only: show that the final fit is counted. Patch fit_reaching_cap to report only the final fit.
import mlprofessor.pipeline as P
orig_select = P.select
def select_no_record(*a, **k):
    k["reached_cap"] = None
    return orig_select(*a, **k)
P.select = select_no_record
r, cw = run_w(clf2, profile="fast", models=["linear"], max_iter=1)
P.select = orig_select
check(wmsg(r, "not_converged") and "linear-0" in wmsg(r, "not_converged")[0], "final fit alone is named")
# caller filters: 'error' for ConvergenceWarning must not break; 'ignore' must not hide our warning
with warnings.catch_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    r = mlprofessor.profile(clf2, "y", profile="fast", max_iter=1, **S)
check(len(wmsg(r, "not_converged")) == 1, "caller's error filter: run finishes, warning present")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r = mlprofessor.profile(clf2, "y", profile="fast", max_iter=1, **S)
check(len(wmsg(r, "not_converged")) == 1, "caller's ignore filter: warning present")

# --- regression on scale; constant target in a fit
r = mlprofessor.profile(reg, "y", models=["network"], **S)
p = r.predictions
check(abs(p["y_pred"].mean() - 1000) < 100, f"network regression predictions on scale: mean {p['y_pred'].mean():.1f}, skill {r.headline['skill']:.3f}")
from mlprofessor.models import _make_network
est = _make_network("regression", {"hidden_layer_sizes": [32], "alpha": 0.01}, 0, 1)
est.fit(np.random.default_rng(0).normal(size=(100, 3)), np.full(100, 7.0))
pc = est.predict(np.zeros((5, 3)))
check(est.scale_ == 1.0 and np.allclose(pc, 7.0, atol=0.5), f"constant target: scale 1, predictions {pc.round(3)}")

# --- determinism and n_jobs
d1 = tempfile.mkdtemp(); d2 = tempfile.mkdtemp(); d3 = tempfile.mkdtemp()
mlprofessor.profile(reg, "y", models=["linear","network"], out_dir=d1, **{**S, "n_jobs": 1})
mlprofessor.profile(reg, "y", models=["linear","network"], out_dir=d2, **{**S, "n_jobs": 2})
mlprofessor.profile(reg, "y", models=["linear","network"], out_dir=d3, **{**S, "n_jobs": 1})
def same(a, b):
    ja, jb = json.load(open(a+"/profile.json")), json.load(open(b+"/profile.json"))
    for j in (ja, jb): j["meta"].pop("timing"); j["meta"].pop("n_jobs")
    return ja == jb and open(a+"/predictions.csv","rb").read() == open(b+"/predictions.csv","rb").read()
check(same(d1, d2), "n_jobs 1 vs 2 identical"); check(same(d1, d3), "second identical call")

# --- a network fit that raises fails its configuration
small = clf2.copy(); small.loc[:, "y"] = 0; small.loc[:11, "y"] = 1  # 12 rows of class 1
r = mlprofessor.profile(small, "y", models=["linear","network"], **S); d = r.to_dict()
nets = [x for x in d["models"] if x["family"] == "network"]
print("   network statuses:", [(x["status"], (x["error"] or "")[:60]) for x in nets])
check(d["headline"]["score"] is not None, "run goes on with failing network configs")
class Boom:
    def __init__(self, *a, **k): pass
orig = M._make_network
def boom(task, params, seed, n_jobs, max_iter=1000):
    e = orig(task, params, seed, n_jobs, max_iter)
    if params["alpha"] == 0.01:
        def fit(X, y): raise ValueError("boom")
        e.fit = fit
    return e
M._make_network = boom
r = mlprofessor.profile(clf2, "y", models=["linear","network"], **S); d = r.to_dict()
M._make_network = orig
st = {x["config"]: x["status"] for x in d["models"]}
check(st["network-1"] == "failed" and st["network-0"] == "fitted" and codes(r).count("model_failed") == 3, "raising network fits fail their configurations")

# --- command line
cli = [sys.executable, "-m", "mlprofessor", "profile"]
csvp = os.path.join(tempfile.mkdtemp(), "t.csv"); clf2.to_csv(csvp, index=False)
def runcli(*extra):
    out = tempfile.mkdtemp()
    p = subprocess.run(cli + ["--data", csvp, "--target", "y", "--out", out, "--no-time-order", "--no-entities", "--n-jobs", "1", *extra],
                       cwd="/home/claude/ml-professor", capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, out
for extra, code in ((["--models", ""], 2), (["--models", "linear,,tree"], 2), (["--models", "Linear"], 2),
                    (["--models", "linear, tree"], 2), (["--max-iter", "x"], 2), (["--max-iter", "1.5"], 2),
                    (["--max-iter", "0"], 3), (["--max-iter", "-3"], 3), (["--profile", "fast", "--models", "network"], 3),
                    (["--profile", "fast", "--models", "linear,boosting"], 3),
                    (["--profile", "fast", "--models", "tree,linear,tree"], 0), (["--profile", "fast", "--max-iter", "1"], 0),
                    (["--models", "network,linear", "--max-iter", "1"], 0)):
    rc, text, out = runcli(*extra)
    extra_info = ""
    if rc == 0:
        d = json.load(open(out + "/profile.json")); extra_info = f"{d['input']['models']} {d['input']['max_iter']} {[w['code'] for w in d['warnings']]}"
    check(rc == code, f"cli {extra} -> {rc} (want {code}) {extra_info} {text.strip().splitlines()[-1][:90] if rc else ''}")
rc, text, out = runcli("--profile", "fast", "--max-iter", "1")
check("not_converged" in text, "console summary shows not_converged")

# --- reconciliation
for data in (clf2, clf3, reg):
    for kw in ({}, {"models": ["network", "linear"], "max_iter": 3}, {"profile": "fast", "models": ["linear"], "max_iter": 1}):
        r = mlprofessor.profile(data, "y", **{**S, **kw}); d = r.to_dict()
        fams = list(dict.fromkeys(x["family"] for x in d["models"]))
        nc = wmsg(r, "not_converged")
        named = [x["config"] for x in d["models"] if nc and (x["config"] + ",") in nc[0] + "," or (nc and x["config"] + ":" in nc[0])]
        ok_named = all(x.startswith("network") or (x.startswith("linear") and d["task"]["type"] == "classification") for x in named)
        lo_expected = "models" in kw and any(f not in d["input"]["models"] for f in M.DEFAULT_FAMILIES[d["meta"]["profile"]])
        check(fams == d["input"]["models"] and ok_named and (("default_family_left_out" in codes(r)) == lo_expected),
              f"reconciliation {d['task']['type']} {kw}: not_converged names {named}")
print(f"\n{sum(ok)} of {len(ok)} passed")
