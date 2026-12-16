"""The reference's network class with each D93 fault switched on in this process only."""
import os; os.environ["SIDE"] = "ref"
from common import *
from mlprofessor import core
import sklearn.neural_network as nn
df = rare_table(4, 0.05, n=1500)
X = df[["x1", "x2", "x3", "x4"]].to_numpy(); y = (df["y"] == "yes").astype(int).to_numpy()
seen = []
orig = nn.MLPClassifier.partial_fit
def counted(self, X, y, classes=None):
    seen.append((len(X), int(np.sum(y))))
    return orig(self, X, y, classes=classes)
nn.MLPClassifier.partial_fit = counted
from sklearn.metrics import roc_auc_score
for v in (None, "F57", "M109", "M110", "M111"):
    core.BROKEN = v; seen.clear()
    net = core._Network(True, (100,), 0.0001, 0, 1000)
    net.fit(X, y)
    print(v, "passes", net.passes_, "rows handed per pass", seen[0], "inner rare rows", int(net.inner_y_.sum()), "of", len(net.inner_y_),
          "best", round(net.best_loss_, 5), "at cap", net.stopped_at_cap, "train AUC %.4f" % roc_auc_score(y, net.predict_proba(X)[:, 1]))
core.BROKEN = None
nn.MLPClassifier.partial_fit = orig
for v in (None, "M112"):
    core.BROKEN = v
    r = run(df.iloc[:600], models=["network"], max_iter=2)
    print(v, "max_iter=2 not_converged:", bool(r["nc"]), r["warn"])
core.BROKEN = "F57"
import sys
sys.path.insert(0, ROOT + "/verify")
import smoke_test as gate
path = "/home/claude/scratch/review12b/rare_gate_0.csv"
r = run(path, target="rare", models=["network"]); print("reference F57 on the gate's own network_rare:", r["skill"])
core.BROKEN = None
r = run(path, target="rare", models=["network"]); print("reference good on the gate's own network_rare:", r["skill"])
