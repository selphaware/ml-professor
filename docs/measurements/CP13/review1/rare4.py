import warnings, time, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
warnings.simplefilter("ignore")
def lin(seed, n=2000, share=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); z = 1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=n)
    return X, (z > np.quantile(z, 1 - share)).astype(int)
fixed = dict(hidden_layer_sizes=(100,), alpha=0.0001, solver="adam", activation="relu", validation_fraction=0.1, n_iter_no_change=30, learning_rate_init=0.01, tol=1e-4, random_state=0, max_iter=1000)
for seed in (2, 4, 6, 7, 10, 15, 16, 0):
    X, y = lin(seed); Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    out = []
    for es in (True, False):
        t = time.time(); m = MLPClassifier(early_stopping=es, **fixed).fit(Xa, ya)
        out.append("early_stopping=%s: skill %+.3f, %d passes, %.1fs%s" % (es, 2 * roc_auc_score(yb, m.predict_proba(Xb)[:, 1]) - 1, m.n_iter_, time.time() - t, (", kept pass %d" % (int(np.argmax(m.validation_scores_)) + 1)) if es else ""))
    lr = LogisticRegression(max_iter=1000).fit(Xa, ya)
    print("seed", seed, "|", " | ".join(out), "| logistic %+.3f" % (2 * roc_auc_score(yb, lr.predict_proba(Xb)[:, 1]) - 1))
