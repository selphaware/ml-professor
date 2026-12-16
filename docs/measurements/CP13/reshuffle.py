"""Does it matter that partial_fit with an integer seed shuffles the same way every pass?
The loss rule with random_state=seed (as built) against random_state=RandomState(seed)."""
import copy, warnings, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
warnings.simplefilter("ignore")
from logloss_stop import rare, ring, FIXED

def loop(Xa, ya, hidden, seed, fresh):
    Xi, Xv, yi, yv = train_test_split(Xa, ya, test_size=0.1, random_state=seed, stratify=ya)
    rs = np.random.RandomState(seed) if fresh else seed
    m = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-4, random_state=rs, **{k: v for k, v in FIXED.items() if k != "tol"})
    classes = np.unique(ya); best, kept, since = np.inf, None, 0
    for p in range(1, 1001):
        m.partial_fit(Xi, yi, classes=classes)
        loss = log_loss(yv, m.predict_proba(Xv), labels=classes)
        if np.isfinite(loss) and best - loss > 1e-4:
            best, since, kept = loss, 0, (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_), p)
        else:
            since += 1
            if since == 30: break
    m.coefs_, m.intercepts_ = kept[0], kept[1]
    return m, p

for name, make, seeds in (("rare", rare, range(30)), ("ring", ring, range(12))):
    out = {False: [], True: []}; passes = {False: [], True: []}; lin = []
    for seed in seeds:
        X, y = make(seed); Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
        lin.append(2 * roc_auc_score(yb, LogisticRegression(max_iter=1000).fit(Xa, ya).predict_proba(Xb)[:, 1]) - 1)
        for fresh in (False, True):
            for hidden in ((100,), (32,), (64, 32)):
                m, p = loop(Xa, ya, hidden, 0, fresh)
                out[fresh].append(2 * roc_auc_score(yb, m.predict_proba(Xb)[:, 1]) - 1); passes[fresh].append(p)
    q = lambda a: "min %+.3f p10 %+.3f median %+.3f mean %+.3f" % (min(a), np.percentile(a, 10), np.median(a), np.mean(a))
    print(name, "logistic      ", q(lin))
    for fresh in (False, True):
        print(name, "same shuffle  " if not fresh else "fresh shuffle ", q(out[fresh]), "| passes median %d max %d" % (np.median(passes[fresh]), max(passes[fresh])), flush=True)
