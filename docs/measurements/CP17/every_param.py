"""Every parameter of the catalogue, alone, at several values it says it takes: does the model take it, and does it reach it?"""
import sys, warnings; sys.path.insert(0, "/home/claude/ml-professor"); warnings.simplefilter("ignore")
import numpy as np
from sklearn.utils._param_validation import InvalidParameterError
from mlprofessor import models, params as P
rng = np.random.default_rng(0); n = 240
X = rng.normal(size=(n, 4)); z = X[:, 0] * X[:, 1] + X[:, 2] + rng.normal(size=n) * .4
X2 = rng.normal(size=(300, 4)); Y = {"classification": (z > 0).astype(int), "regression": z}; POS = np.exp(z)
NEEDS = {"l1_ratio": {"solver": "saga"}, "intercept_scaling": {"solver": "liblinear"}, "dual": {"solver": "liblinear"}, "degree": {"kernel": "poly"}, "coef0": {"kernel": "poly"},
         "quantile": {"loss": "quantile"}, "validation_fraction": {"early_stopping": True}, "n_iter_no_change": {"early_stopping": True}, "tol": {}, "learning_rate": {"solver": "sgd"}, "power_t": {"solver": "sgd", "learning_rate": "invscaling"},
         "momentum": {"solver": "sgd"}, "nesterovs_momentum": {"solver": "sgd"}, "max_samples": {}}
def values(p):
    out = []
    if p.none: out.append(None)
    if p.sequence: return out + ([(16,), (8, 4)] if p.whole else [tuple([50.] * p.sequence[0])])
    if p.whole: out += [p.whole[0], p.whole[1] or max(p.whole[0] * 3, 7)]
    if p.number:
        lo, hi = p.number; out += [float(v) for v in ([-1.5, .5] if lo is None else [lo + (1e-3 if p.above else 0), .37 if hi in (None, 1) else hi / 2, (hi - (1e-3 if p.below else 0)) if hi is not None else 12.5]) if v is not None]
    if p.yes_no: out += [True, False]
    return [float(v) if isinstance(v, float) else v for v in out] + list(p.words)
moved = {}; bad = 0; count = 0
for family, tasks in P.PROFILE.items():
    for task, specs in tasks.items():
        maker = models.Maker(family, 60)
        def pred(given, y):
            e = maker(task, given, 3, 1); e.fit(X, y); return e, (e.predict_proba(X2) if task == "classification" else e.predict(X2))
        for p in specs:
            seen = set()
            for v in values(p):
                assert P.read_value(p, v) == v or isinstance(v, tuple), (family, p.name, v)
                need = {k: w for k, w in NEEDS.get(p.name, {}).items() if any(q.name == k for q in specs)} if family in ("linear", "lasso", "svm", "network", "boosting") else {}
                if family == "network" and p.name in ("validation_fraction", "n_iter_no_change"): need = {}
                if family == "lasso" and task == "classification" and p.name == "tol": need = {}
                y = POS if v in ("gamma", "poisson") and task == "regression" else Y[task]
                count += 1
                try: e, out = pred({**need, p.name: v}, y)
                except InvalidParameterError as exc: print("NOT TAKEN", family, task, p.name, repr(v), str(exc)[:150]); bad += 1; continue
                except Exception as exc: print("raised", family, task, p.name, repr(v), type(exc).__name__, str(exc)[:130]); continue
                seen.add(np.round(out, 9).tobytes())
                inner = getattr(e, "network_", e if family == "forest" else getattr(e, "estimator", e))
                if hasattr(inner, "get_params") and p.name in inner.get_params() and not (family == "network" and p.name in models.NETWORK_LOOP):
                    got = inner.get_params()[p.name]
                    if got != v and not isinstance(v, tuple): print("DOES NOT REACH", family, task, p.name, v, got); bad += 1
            if len(seen) < 2: print("moves nothing here:", family, task, p.name, [repr(v) for v in values(p)])
print(count, "fits,", bad, "wrong")
