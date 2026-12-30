"""How slow a caller's setting can be: a strong svm on noise, and a SARIMA with a long season."""
import sys, time, warnings; sys.path.insert(0, "/home/claude/ml-professor"); warnings.simplefilter("ignore")
import numpy as np
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
rng = np.random.default_rng(0)
with threadpool_limits(1):
    for n in (500, 1000, 2000):
        X = rng.normal(size=(n, 10)); y = (rng.random(n) < .5).astype(int); z = rng.normal(size=n)
        for C in (1, 100, 1e4, 1e6):
            for kernel in ("rbf", "linear"):
                t = time.perf_counter(); m = SVC(C=C, kernel=kernel, gamma="scale", max_iter=20_000_000).fit(X, y); a = time.perf_counter() - t
                print(f"SVC {kernel:6s} noise {n} rows C={C:g}: {a:.2f}s stopped {m.fit_status_} passes {int(np.max(m.n_iter_))}", flush=True)
                if a > 60: break
