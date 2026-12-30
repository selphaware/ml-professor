"""How many steps one fit of a support vector machine takes: KIND C GAMMA|linear ROWS CAP."""
import sys, time
import numpy as np
from sklearn.svm import SVC, SVR
from sklearn.exceptions import ConvergenceWarning
import warnings; warnings.simplefilter("ignore")
kind, C, gamma, n, cap = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(0)
X = rng.normal(size=(n, 20)); s = 0.6 * X[:, 0] - 0.4 * X[:, 1] ** 2 + rng.normal(size=n)
g = "scale" if gamma in ("scale", "linear") else float(gamma)

kernel = "linear" if gamma == "linear" else "rbf"
if kind == "class": y = (s > 0).astype(int); m = SVC(C=C, gamma=g, kernel=kernel, max_iter=cap)
else: y = (s - s.mean()) / s.std(); m = SVR(C=C, gamma=g, kernel=kernel, max_iter=cap)
at = time.time(); m.fit(X, y); took = time.time() - at
print(f"{kind} {kernel}{chr(32) + 'gamma ' + gamma if kernel == 'rbf' else ''} C {C:g} n {n}: {took:7.2f} s, {np.max(m.n_iter_):>10} steps, {1e6 * took / max(1, np.max(m.n_iter_)):.2f} us a step, ended {'at the cap' if m.fit_status_ else 'itself'}, {len(m.support_)} vectors", flush=True)
