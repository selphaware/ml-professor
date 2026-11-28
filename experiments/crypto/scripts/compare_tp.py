"""Turning-point runs: E vs A and F vs B paired, block length fitted to the label horizon; what drives the strongest models."""
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = sys.argv[1]
R, P = f"{BASE}/runs", f"{BASE}/data/profiler"
rng = np.random.default_rng(0)


def load(run):
    return pd.read_csv(f"{R}/{run}/predictions.csv")


def paired(y, s1, s2, L, n_boot=2000):
    n = len(y)
    starts = np.arange(n - L + 1)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, math.ceil(n / L))])[:n]
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], s2[idx]) - roc_auc_score(y[idx], s1[idx]))
    d = np.array(d)
    return np.percentile(d, [2.5, 97.5]), (d <= 0).mean()


print(f"{'target':<12}{'pair':<8}{'base':>7}{'new':>7}{'diff':>8}   95% CI (block = horizon)   share<=0")
for tgt in ("top_7d", "bottom_7d", "top_30d", "bottom_30d"):
    h = 7 if tgt.endswith("_7d") else 30
    for new, base in (("e", "a"), ("f", "b")):
        a, b = load(f"{base}_{tgt}"), load(f"{new}_{tgt}")
        assert (a.row.values == b.row.values).all()
        y = a.y_true.values.astype(int)
        A, Bv = roc_auc_score(y, a.y_pred), roc_auc_score(y, b.y_pred)
        ci, sh = paired(y, a.y_pred.values, b.y_pred.values, L=max(h, 9))
        print(f"{tgt:<12}{new.upper()} v {base.upper():<4}{A:>7.3f}{Bv:>7.3f}{Bv-A:>+8.3f}   [{ci[0]:+.3f}, {ci[1]:+.3f}]            {sh:.2f}")

# single-run AUC with a horizon-length block bootstrap (wider than the tool's cube-root block)
print("\nAUC with a block bootstrap of horizon length (block 30 for 30-day targets):")
for run in ("a_top_30d", "e_top_30d", "f_top_7d", "f_bottom_7d", "b_top_7d", "f_top_30d"):
    h = 30 if run.endswith("30d") else 7
    p = load(run); y = p.y_true.values.astype(int); s = p.y_pred.values
    n = len(y); L = max(h, 9); starts = np.arange(n - L + 1); v = []
    for _ in range(2000):
        idx = np.concatenate([np.arange(st, st + L) for st in rng.choice(starts, math.ceil(n / L))])[:n]
        if y[idx].min() != y[idx].max():
            v.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"  {run:<12} AUC {roc_auc_score(y, s):.3f}   95% [{lo:.3f}, {hi:.3f}]   positives {y.sum()} of {n}")

# what the strongest models track
for run, src in (("a_top_30d", "a_top_30d"), ("f_top_7d", "f_bottom_30d"), ("f_bottom_7d", "f_bottom_30d")):
    p = load(run)
    f = pd.read_csv(f"{P}/{src}.csv")
    cols = f.columns[1:-1]
    x = f.iloc[p.row].reset_index(drop=True)
    cors = sorted(((c, spearmanr(x[c], p.y_pred).statistic) for c in cols if x[c].notna().all()), key=lambda kv: -abs(kv[1]))[:6]
    y = p.y_true.values.astype(int)
    print(f"\n{run}: prediction most correlated with (holdout), and that column's own AUC:")
    for c, v in cors:
        print(f"   {c:<24}{v:+.2f}   alone {roc_auc_score(y, x[c]):.3f}")

# direction check: top vs bottom predictions move against each other?
for t in ("a", "b", "e", "f"):
    for h in (7, 30):
        tp_, bt_ = load(f"{t}_top_{h}d"), load(f"{t}_bottom_{h}d")
        print(f"rank corr P(top) vs P(bottom) {t.upper()} {h}d: {spearmanr(tp_.y_pred, bt_.y_pred).statistic:+.2f}", end="   ")
    print()
