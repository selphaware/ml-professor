"""The application with its stopping rule bent to read accuracy (in this process only),
on the gate's own network_rare tables. python f57_app.py K [K...]"""
from common import *
import sys
sys.path.insert(0, ROOT + "/verify")
import smoke_test as gate
from mlprofessor import models as M
from sklearn.model_selection import train_test_split

def fit_accuracy(self, X, y):
    target = np.asarray(y)
    x_train, x_inner, y_train, y_inner = train_test_split(X, target, test_size=0.1, random_state=self.seed, stratify=target)
    network = self._estimator(); classes = np.unique(target)
    best, kept, waited, ended = None, None, 0, False
    for _ in range(self.max_iter):
        network.partial_fit(x_train, y_train, classes=classes)
        score = float(np.mean(network.predict(x_inner) == y_inner))
        if best is None or score - best > 0.0001:
            best, waited = score, 0
            kept = ([c.copy() for c in network.coefs_], [b.copy() for b in network.intercepts_])
        else:
            waited += 1
            if waited == 30:
                ended = True; break
    network.coefs_, network.intercepts_ = kept
    self.network_ = network; self.stopped_at_cap = not ended
    return self

mode = sys.argv[1]
if mode == "acc":
    M._Network.fit = fit_accuracy
for k in sys.argv[2:]:
    k = int(k)
    path = f"/home/claude/scratch/review12b/rare_gate_{k}.csv"
    open(path, "w").write(gate.dataset_text("network_rare", gate.SEED + 100 * k))
    r = run(path, target="rare", models=["network"])
    r.pop("doc", None)
    print(json.dumps(dict(side=SIDE, mode=mode, k=k, skill=r.get("skill"), model=r.get("model"), warn=r.get("warn"), secs=r.get("secs"), err=r.get("error"))), flush=True)
