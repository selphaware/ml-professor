"""How an SVM's scores are put on a scale of 0 to 1: skill of each way, and its time."""
import time, warnings, numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from svm_grid import load, auc
warnings.simplefilter("ignore")
def soft(d): e = np.exp(d - d.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def sig(d): return 1 / (1 + np.exp(-d))
def norm(p): return p / p.sum(1, keepdims=True)
with threadpool_limits(1):
    for name in ("letter", "satimage", "segmentation", "vehicle", "vowel", "waveform_40", "wine_quality_white", "churn", "adult", "phoneme", "spambase"):
        X, y, Xt, yt, _ = load(f"/home/claude/work/pmlb/{name}.tsv.gz"); cl = np.unique(y); row = []
        t = time.perf_counter(); m = SVC(C=1).fit(X, y); d = m.decision_function(Xt); t1 = time.perf_counter() - t
        t = time.perf_counter()
        try:
            c = CalibratedClassifierCV(SVC(C=1), method="sigmoid", cv=5, ensemble=False).fit(X, y); p = c.predict_proba(Xt); a = auc(yt, p[:, 1] if len(cl) == 2 else p, cl)
        except Exception as e: print(f"{name:20s} k={len(cl)} calibrated: {type(e).__name__}: {e}", flush=True); continue
        t2 = time.perf_counter() - t
        if len(cl) == 2:
            print(f"{name:20s} k=2  own score {auc(yt, d, cl):.4f} ({t1:.1f}s)  calibrated {a:.4f} ({t2:.1f}s)  answers yes: own {np.mean(d>0):.3f} predict {np.mean(m.predict(Xt)==cl[1]):.3f} calibrated {np.mean(p[:,1]>.5):.3f} truth {np.mean(yt==cl[1]):.3f}", flush=True)
        else:
            t = time.perf_counter(); o = OneVsRestClassifier(SVC(C=1)).fit(X, y); od = np.column_stack([e.decision_function(Xt) for e in o.estimators_]); t3 = time.perf_counter() - t
            print(f"{name:20s} k={len(cl):<2d} ovr of pairs {auc(yt, d, cl):.4f}  its softmax {auc(yt, soft(d), cl):.4f} ({t1:.1f}s)  one against the rest {auc(yt, od, cl):.4f}, sigmoid shared out {auc(yt, norm(sig(od)), cl):.4f} softmax {auc(yt, soft(od), cl):.4f} ({t3:.1f}s)  calibrated {a:.4f} ({t2:.1f}s)  right: predict {np.mean(m.predict(Xt)==yt):.3f} argmax softmax {np.mean(cl[soft(d).argmax(1)]==yt):.3f} rest {np.mean(cl[od.argmax(1)]==yt):.3f} calibrated {np.mean(cl[p.argmax(1)]==yt):.3f}", flush=True)
