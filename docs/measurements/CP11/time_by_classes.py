"""Fit time of each built-in family against the number of classes (D85 point 4).

Run: python time_by_classes.py   (pinned libraries; one thread)
One fit of each family's default configuration on N rows by 20 numeric
features, the classes drawn from a noisy linear score cut into K bands.
"""
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def table(n, k, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 20))
    score = x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=n)
    cuts = np.quantile(score, np.linspace(0, 1, k + 1)[1:-1])
    return x, np.searchsorted(cuts, score)


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [2000, 5000]
    families = {
        "linear": lambda: LogisticRegression(max_iter=1000, C=1.0),
        "tree": lambda: DecisionTreeClassifier(random_state=0),
        "forest": lambda: RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1),
        "boosting": lambda: HistGradientBoostingClassifier(
            random_state=0, early_stopping=False, max_leaf_nodes=31, learning_rate=0.1,
            max_iter=100),
    }
    print("rows\tclasses\t" + "\t".join(families))
    for n in sizes:
        for k in (2, 3, 5, 10, 20, 50):
            x, y = table(n, k)
            row = []
            for make in families.values():
                model = make()
                start = time.perf_counter()
                model.fit(x, y)
                model.predict_proba(x)
                row.append(f"{time.perf_counter() - start:.2f}")
            print(f"{n}\t{k}\t" + "\t".join(row), flush=True)


if __name__ == "__main__":
    main()
