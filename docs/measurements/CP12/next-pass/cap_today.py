"""What does the tool do today when logistic regression stops at its cap of 1,000 iterations?"""
import sys, warnings, json
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import mlprofessor

rng = np.random.default_rng(1)
n = 600
# nearly separable classes on badly scaled, strongly correlated columns: lbfgs needs many iterations at C=100
z = rng.normal(size=n)
X = pd.DataFrame({f"f{i}": z * (10.0 ** (i % 4)) + rng.normal(scale=1e-3 * 10.0 ** (i % 4), size=n) for i in range(12)})
y = (z + rng.normal(scale=0.02, size=n) > 0).astype(int)
X["y"] = y

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    r = mlprofessor.profile(X, "y", time_col=False, group_col=False, profile="full", seed=0, n_jobs=1)
conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
print("python-level ConvergenceWarning seen by the caller:", len(conv))
print("warning codes in the output:", sorted(set(r.warnings["code"])) if len(r.warnings) else [])
print("statuses:", r.models.groupby("family")["status"].agg(list).to_dict())

# how many of the six linear configurations actually stop at the cap on the training rows?
import inspect
from sklearn.preprocessing import StandardScaler
Xs = StandardScaler().fit_transform(X.drop(columns="y"))
for C in (1.0, 0.001, 0.01, 0.1, 10.0, 100.0):
    with warnings.catch_warnings(record=True) as c2:
        warnings.simplefilter("always")
        m = LogisticRegression(max_iter=1000, C=C).fit(Xs, y)
    print(f"C={C}: n_iter={int(m.n_iter_[0])}, hit cap={any(issubclass(w.category, ConvergenceWarning) for w in c2)}")
