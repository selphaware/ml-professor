"""How often the value that came lay between `low` and `high` (D102), with the values after the
table's end kept back. Written by the reviewer of the thirteenth pass; four in five is meant.
    python docs/measurements/CP15/ranges.py SEEDS
"""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from mlprofessor import forecast  # noqa: E402

warnings.simplefilter("ignore")


def rw(r,n): return np.cumsum(r.normal(size=n))
def ar(r,n): return lfilter([1],[1,-.9],r.normal(size=n+200))[200:]
def wn(r,n): return r.normal(size=n)
def tr(r,n): return .1*np.arange(n)+ar(r,n)*.5
def seas(r,n): return 5*np.sin(2*np.pi*np.arange(n)/12)+lfilter([1],[1,-.6],r.normal(size=n+200))[200:]
def exp_(r,n): return 100*np.exp(.01*np.arange(n)+.05*r.normal(size=n)+.1*np.sin(2*np.pi*np.arange(n)/12))
seeds=int(sys.argv[1])
for k,f,s in [('rw',rw,None),('ar.9',ar,None),('wn',wn,None),('trend',tr,None),('seas',seas,12),('growing',exp_,12)]:
    for n,st in [(80,5),(160,12),(160,30),(400,60),(400,6)]:
        t0=time.time(); IN=[];out=0;c=0;excl=[]
        for sd in range(seeds):
            r=np.random.default_rng([sd,n,st,13]); y=f(r,n+st)
            R=forecast(pd.DataFrame({'t':np.arange(n),'y':y[:n]}),'y','t',steps=st,season=s,models=['linear'],n_jobs=1)
            F=R.forecast; a=y[n:]
            IN.append((a>=F.low.to_numpy())&(a<=F.high.to_numpy()))
            excl.append(np.mean((F.forecast<F.low)|(F.forecast>F.high)))
        IN=np.array(IN,float)
        print(f"{k:8s} n={n} steps={st:2d} held={IN.mean():.3f} first={IN[:,0].mean():.2f} last={IN[:,-1].mean():.2f} | forecast outside its own range: {np.mean(excl):.3f} of steps, runs with any {np.mean(np.array(excl)>0):.2f} {time.time()-t0:.0f}s",flush=True)
