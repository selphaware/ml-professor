import numpy as np
from sklearn.metrics import roc_auc_score, mean_squared_error
def table(n, p, task, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    k = max(3, p // 5)
    lin = X[:, :k] @ rng.normal(size=k) / np.sqrt(k)
    non = np.sin(2 * X[:, 0]) * X[:, 1] + (X[:, 2] > 0.5) * X[:, 3]          # what a linear model cannot fit
    s = lin + non + rng.normal(size=n)
    y = (s > np.median(s)).astype(int) if task == "clf" else 1000.0 + 250.0 * s  # a raw, large-scale regression target
    return X, y

def score(task, est, X, y, scale=None):
    if task == "clf":
        return 2 * roc_auc_score(y, est.predict_proba(X)[:, 1]) - 1
    pred = est.predict(X)
    if scale is not None:
        pred = pred * scale[1] + scale[0]
    return 1 - mean_squared_error(y, pred) / np.var(y)

