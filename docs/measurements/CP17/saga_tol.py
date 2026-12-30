import warnings, time, numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from svm_grid import load, auc
warnings.simplefilter("ignore")
with threadpool_limits(1):
    for name in ("churn", "letter", "satimage", "segmentation", "spambase", "vehicle", "wine_quality_white", "mushroom", "vowel"):
        X, y, Xt, yt, _ = load(f"/home/claude/work/pmlb/{name}.tsv.gz"); cl = np.unique(y); row = []
        for C in (0.1, 1.0, 10.0):
            for tol in (1e-4, 1e-3):
                t = time.perf_counter(); m = LogisticRegression(l1_ratio=1.0, solver="saga", C=C, tol=tol, max_iter=1000, random_state=0).fit(X, y); t = time.perf_counter() - t
                p = m.predict_proba(Xt); row.append(f"C{C} tol{tol:g}: {auc(yt, p[:,1] if len(cl)==2 else p, cl):.4f} it {int(m.n_iter_.max())} {t:.1f}s")
        print(name, "|", " | ".join(row), flush=True)
