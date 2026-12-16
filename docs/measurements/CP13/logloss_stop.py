"""Early stopping on the inner tenth's log loss, by a loop of partial_fit (public API),
against scikit-learn's own early stopping (accuracy). Rare class (5%) and the ring."""
import copy, sys, time, warnings
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
warnings.simplefilter("ignore")
FIXED = dict(solver="adam", activation="relu", learning_rate_init=0.01, tol=1e-4)

def rare(seed, n=2000, share=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); z = 1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=n)
    return X, (z > np.quantile(z, 1 - share)).astype(int)

def ring(seed, n=1500):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); r = np.hypot(X[:, 0], X[:, 1])
    y = ((r > 0.8) & (r < 1.6)).astype(int); flip = rng.random(n) < 0.05
    return X, np.where(flip, 1 - y, y)

def own_loop(Xa, ya, hidden, alpha, seed, cap=1000, patience=30, tol=1e-4):
    Xi, Xv, yi, yv = train_test_split(Xa, ya, test_size=0.1, random_state=seed, stratify=ya)
    m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, random_state=seed, **FIXED)
    classes = np.unique(ya); best, best_w, since, passes = np.inf, None, 0, 0
    for passes in range(1, cap + 1):
        m.partial_fit(Xi, yi, classes=classes)
        loss = log_loss(yv, m.predict_proba(Xv), labels=classes)
        if loss < best - tol:
            best, since = loss, 0
            best_w = (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_), passes)
        else:
            since += 1
        if since >= patience:
            break
    m.coefs_, m.intercepts_ = best_w[0], best_w[1]
    return m, passes, best_w[2]

def run(name, make, seeds):
    for seed in seeds:
        X, y = make(seed); Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
        sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
        row = []
        for hidden in ((100,), (32,), (64, 32)):
            t = time.time(); a = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-4, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=0, max_iter=1000, **FIXED).fit(Xa, ya); ta = time.time() - t
            t = time.time(); b, passes, kept = own_loop(Xa, ya, hidden, 1e-4, 0); tb = time.time() - t
            sk = lambda m: 2 * roc_auc_score(yb, m.predict_proba(Xb)[:, 1]) - 1
            row.append("%s acc %+.3f (%dp %.1fs) | logloss %+.3f (%dp kept %d, %.1fs)" % (hidden, sk(a), a.n_iter_, ta, sk(b), passes, kept, tb))
        lr = LogisticRegression(max_iter=1000).fit(Xa, ya)
        print(name, "seed", seed, "| logistic %+.3f ||" % (2 * roc_auc_score(yb, lr.predict_proba(Xb)[:, 1]) - 1), " || ".join(row), flush=True)

run("rare", rare, (2, 4, 6, 7, 10, 15, 16, 0, 1, 3))
run("ring", ring, range(8))
