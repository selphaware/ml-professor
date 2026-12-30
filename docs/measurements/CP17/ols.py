"""Ridge with no penalty on a table with a category: is what it predicts determined?"""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
rng = np.random.default_rng(0)
for n in (100, 400, 2000):
    for levels in (3, 12):
        c = rng.integers(0, levels, n); x = rng.normal(size=(n, 3)); D = np.eye(levels)[c]
        y = x[:, 0] + c + rng.normal(size=n)
        X = np.column_stack([(x - x.mean(0)) / x.std(0), D]); P = np.column_stack([D, (x - x.mean(0)) / x.std(0)])
        new = rng.integers(0, levels, 500); xn = rng.normal(size=(500, 3)); Dn = np.eye(levels)[new]
        A, B = np.column_stack([xn, Dn]), np.column_stack([Dn, xn])
        unseen = A.copy(); unseen[:, 3:] = 0; unseenB = B.copy(); unseenB[:, :levels] = 0
        row = []
        for make in (lambda: Ridge(alpha=0), lambda: Ridge(alpha=0, solver="svd"), lambda: Ridge(alpha=0, solver="lsqr"), lambda: LinearRegression(), lambda: Ridge(alpha=1e-6)):
            a, b = make().fit(X, y), make().fit(P, y)
            row.append(f"{np.abs(a.predict(A) - b.predict(B)).max():.1e}/{np.abs(a.predict(unseen) - b.predict(unseenB)).max():.1e} w{np.abs(a.coef_).max():.1e}")
        print(n, levels, "ridge0 | svd | lsqr | ols | 1e-6 :", " | ".join(row))
