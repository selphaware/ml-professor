"""Direct fits of the application's network class: does the absolute tolerance of 0.0001 on
the log loss end a fit early when the class is very rare (the loss itself is small)?"""
from common import *
from mlprofessor import models as M
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
import sys
def table(seed, n, share):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)); z = 1.5 * x[:, 0] - x[:, 1] + rng.logistic(size=n)
    return x, z
for n, share in ((20000, 0.003), (20000, 0.001), (5000, 0.01)):
    for seed in range(3):
        x, z = table(seed, n + 50000, share)
        cut = np.quantile(z[:n], 1 - share)
        y = (z > cut).astype(int)
        X, Y, Xt, Yt = x[:n], y[:n], x[n:], y[n:]
        lin = LogisticRegression(max_iter=1000).fit(X, Y)
        row = dict(n=n, share=share, seed=seed, rare=int(Y.sum()), linear=round(2 * roc_auc_score(Yt, lin.predict_proba(Xt)[:, 1]) - 1, 3))
        for cfg in (0, 2, 4):
            sizes, alpha = M._NETWORK_GRID[cfg]
            net = M._Network("classification", {"hidden_layer_sizes": sizes, "alpha": alpha}, 0, 1000)
            # count passes through partial_fit
            import sklearn.neural_network as nn
            calls = []
            orig = nn.MLPClassifier.partial_fit
            def counted(self, *a, **k):
                calls.append(1); return orig(self, *a, **k)
            nn.MLPClassifier.partial_fit = counted
            try:
                net.fit(X, Y)
            finally:
                nn.MLPClassifier.partial_fit = orig
            row[f"net{cfg}"] = round(2 * roc_auc_score(Yt, net.predict_proba(Xt)[:, 1]) - 1, 3)
            row[f"passes{cfg}"] = len(calls)
        print(json.dumps(row), flush=True)
