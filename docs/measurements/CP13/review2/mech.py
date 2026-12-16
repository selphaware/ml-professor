"""Mechanism check: every network fit of a run is redone by the reviewer's own loop,
written from CP13 section 4, on the very (X, y) the build handed its network; weights,
passes and the cap flag are compared. Usage: SIDE=app|ref python mech.py TABLE MAX_ITER [n_jobs]"""
from common import *
import sys, hashlib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import log_loss

GRID = [((100,), 0.0001), ((100,), 0.01), ((32,), 0.0001), ((32,), 0.01), ((64, 32), 0.0001), ((64, 32), 0.01)]
FITS = []

def my_fit(X, y, classify, hidden, alpha, seed, max_iter):
    y = np.asarray(y)
    mean, sd = 0.0, 1.0
    if not classify:
        v = np.asarray(y, dtype=float)
        mean, sd = float(np.mean(v)), float(np.std(v))
        if sd == 0: sd = 1.0
        y = (v - mean) / sd
    if classify:
        Xtr, Xin, ytr, yin = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=y)
    else:
        Xtr, Xin, ytr, yin = train_test_split(X, y, test_size=0.1, random_state=seed)
    cls = MLPClassifier if classify else MLPRegressor
    est = cls(hidden_layer_sizes=tuple(hidden), alpha=alpha, solver="adam", activation="relu",
              learning_rate_init=0.01, random_state=seed)
    classes = np.unique(y)
    best = None; kept = None; waited = 0; passes = 0; by_pat = False; best_pass = None; losses = []
    for i in range(max_iter):
        if classify:
            est.partial_fit(Xtr, ytr, classes=classes)
            loss = log_loss(yin, est.predict_proba(Xin), labels=classes)
        else:
            est.partial_fit(Xtr, ytr)
            loss = float(np.mean((est.predict(Xin) - yin) ** 2))
        passes += 1; losses.append(float(loss))
        if np.isfinite(loss) and (best is None or best - loss > 0.0001):
            best = loss; best_pass = passes; waited = 0
            kept = [c.copy() for c in est.coefs_] + [b.copy() for b in est.intercepts_]
        else:
            waited += 1
            if waited == 30:
                by_pat = True; break
    return dict(passes=passes, by_pat=by_pat, best_pass=best_pass, kept=kept, mean=mean, sd=sd,
                n=len(y), n_inner=len(yin), inner_counts=(np.unique(yin, return_counts=True)[1].tolist() if classify else None),
                best=best, last=losses[-1], cap=(passes == max_iter and not by_pat))

if SIDE == "app":
    from mlprofessor import models as M
    orig = M._Network.fit
    def wrapped(self, X, y):
        out = orig(self, X, y)
        classify = self.task == "classification"
        mine = my_fit(X, y, classify, self.params["hidden_layer_sizes"], self.params["alpha"], self.seed, self.max_iter)
        theirs = list(self.network_.coefs_) + list(self.network_.intercepts_)
        same = all(np.array_equal(a, b) for a, b in zip(mine["kept"], theirs))
        cfg = GRID.index((tuple(self.params["hidden_layer_sizes"]), self.params["alpha"]))
        idx = list(X.index) if hasattr(X, "index") else None
        scale_ok = classify or (self.mean_ == mine["mean"] and self.scale_ == mine["sd"])
        FITS.append(dict(cfg=cfg, same=same, flag=bool(self.stopped_at_cap), scale_ok=scale_ok, idx=idx, **{k: v for k, v in mine.items() if k != "kept"}))
        return out
    M._Network.fit = wrapped
else:
    from mlprofessor import core as M
    orig = M._Network.fit
    def wrapped(self, X, y):
        out = orig(self, X, y)
        mine = my_fit(X, y, self.classification, self.hidden_layer_sizes, self.alpha, self.seed, self.max_iter)
        theirs = list(self.model.coefs_) + list(self.model.intercepts_)
        same = all(np.array_equal(a, b) for a, b in zip(mine["kept"], theirs))
        cfg = GRID.index((tuple(self.hidden_layer_sizes), self.alpha))
        scale_ok = self.classification or (self.mean_ == mine["mean"] and self.scale_ == mine["sd"])
        FITS.append(dict(cfg=cfg, same=same, flag=bool(self.stopped_at_cap), scale_ok=scale_ok, idx=None, **{k: v for k, v in mine.items() if k != "kept"}))
        return out
    M._Network.fit = wrapped

def tables(name):
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    if name == "time_clf":
        lat = np.zeros(n)
        for i in range(1, n): lat[i] = 0.9 * lat[i-1] + rng.normal()
        x = np.column_stack([lat + rng.normal(size=n), rng.normal(size=n), np.roll(lat, 1)])
        y = np.where(lat + 0.5 * rng.normal(size=n) > 0.3, "up", "down")
        df = pd.DataFrame(x, columns=["a", "b", "c"]); df["date"] = dates; df["y"] = y
        return df, dict(time_col="date", group_col=False)
    if name == "time_reg":
        lvl = np.cumsum(rng.normal(size=n)) + 50
        df = pd.DataFrame({"date": dates, "prev": np.roll(lvl, 1), "n1": rng.normal(size=n), "y": lvl})
        df = df.iloc[1:].reset_index(drop=True)
        return df, dict(time_col="date", group_col=False)
    if name == "rand_clf":
        df = rare_table(3, 0.3, n=600)
        return df, dict()
    if name == "rand_reg":
        x = rng.normal(size=(n, 3)); y = np.sin(2 * x[:, 0]) + x[:, 1] ** 2 + 0.3 * rng.normal(size=n)
        df = pd.DataFrame(x, columns=["a", "b", "c"]); df["y"] = y
        return df, dict()
    if name == "three":
        x = rng.normal(size=(n, 3)); z = x[:, 0] + 0.5 * rng.normal(size=n)
        y = np.where(z > 0.8, "hi", np.where(z < -0.2, "lo", "mid"))
        df = pd.DataFrame(x, columns=["a", "b", "c"]); df["date"] = dates; df["y"] = y
        return df, dict(time_col="date", group_col=False)

if __name__ == "__main__":
    name, cap = sys.argv[1], int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    df, kw = tables(name)
    r = run(df, models=["network"], max_iter=cap, n_jobs=nj, **kw)
    if "error" in r:
        print(json.dumps(r)); sys.exit()
    at_cap = sorted({f"network-{f['cfg']}" for f in FITS if f["cap"]})
    flagged = sorted({f"network-{f['cfg']}" for f in FITS if f["flag"]})
    msg = r["nc"][0] if r["nc"] else ""
    named = [c for c in [f"network-{i}" for i in range(6)] if c in msg]
    hold = set(pd.DataFrame(r["doc"]["predictions"] if "predictions" in r["doc"] else []).get("row", []))
    summary = dict(side=SIDE, table=name, cap=cap, n_fits=len(FITS), all_same=all(f["same"] for f in FITS),
                   scale_ok=all(f["scale_ok"] for f in FITS),
                   flags_match=all(f["flag"] == f["cap"] for f in FITS), mine_at_cap=at_cap, flagged=flagged, named=named,
                   n_warn=len(r["nc"]), msg=msg[:200], passes=[f["passes"] for f in FITS], best_pass=[f["best_pass"] for f in FITS],
                   by_pat=sum(f["by_pat"] for f in FITS), skill=r["skill"], score=repr(r["score"]), model=r["model"],
                   folds={m[0]: [repr(s) for s in m[3]] for m in r["models"]}, warn=r["warn"], pyw=r["pywarnings"], secs=r["secs"],
                   n_rows=sorted({f["n"] for f in FITS}), inner=sorted({f["n_inner"] for f in FITS}))
    print(json.dumps(summary))
    json.dump(dict(fits=[{k: v for k, v in f.items()} for f in FITS]), open(f"mech_{SIDE}_{name}_{cap}_{nj}.json", "w"), default=str)
