import sys, json, warnings
sys.path.insert(0, "/home/claude/ml-professor")
import numpy as np, pandas as pd, mlprofessor
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron as B
exec(open("rare.py").read().split("out = open")[0].split("def disc")[1].join(["def disc", ""]) if False else "")
def lin(seed, n=2000, share=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); z = 1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=n)
    df = pd.DataFrame(X, columns=["x1", "x2", "n1", "n2"]); df["y"] = np.where(z > np.quantile(z, 1 - share), "yes", "no")
    return df
log = []
orig = B.fit
def fit(self, X, y):
    out = orig(self, X, y)
    log.append((self.hidden_layer_sizes, self.alpha, len(y), int(self.n_iter_), int(np.argmax(self.validation_scores_)) + 1, round(float(self.best_validation_score_), 4)))
    return out
B.fit = fit
for seed in (int(a) for a in sys.argv[1:]):
    log.clear()
    df = lin(seed)
    d = mlprofessor.profile(df, "y", time_col=False, group_col=False, n_jobs=1, models=["linear", "network"]).to_dict()
    print("seed", seed, "linear+network: chosen", d["headline"]["model"], "skill %.3f" % d["headline"]["skill"])
    for m in d["models"]:
        print("   ", m["config"], "cv_mean %.4f" % m["cv_mean"], "folds", [round(s, 3) for s in m["fold_scores"]])
    print("    network fits (shape, alpha, rows, passes, best pass, inner accuracy):")
    for i, e in enumerate(log): print("      ", e, "<- final" if e[2] == 1500 else "")
    best1 = sum(e[4] <= 2 for e in log); print("    fits whose kept weights are those of pass 1 or 2:", best1, "of", len(log))
