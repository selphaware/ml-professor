"""The leak check of forecast() (D100): which columns that hold the future it names, and
whether it leaves honest columns alone. `x` is excluded, `w` warned about.
    python docs/measurements/CP15/leaks.py SEEDS STEPS ROWS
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


def rw(r,n): return 100+np.cumsum(r.normal(size=n))
def ar(r,n): return lfilter([1],[1,-.8],r.normal(size=n+200))[200:]
def wn(r,n): return r.normal(size=n)
def seas(r,n): return 50+.1*np.arange(n)+8*np.sin(2*np.pi*np.arange(n)/12)+lfilter([1],[1,-.6],r.normal(size=n+200))[200:]
def clean(r,n): return 50+.1*np.arange(n)+8*np.sin(2*np.pi*np.arange(n)/12)+.05*r.normal(size=n)
def cumul(r,n): return np.cumsum(np.abs(200+lfilter([1],[1,-.95],r.normal(size=n)*20)))
def smooth(r,n): return np.cumsum(lfilter([1],[1,-.97],r.normal(size=n)))
def alt(r,n): return lfilter([1],[1,.9],r.normal(size=n+200))[200:]
S={"walk":rw,"ar":ar,"noise":wn,"seasonal":seas,"clean season":clean,"cumulative":cumul,"smooth":smooth,"alternating":alt}
sh=lambda v,k: pd.Series(v).shift(-k)
LEAKS={"next change":lambda y,r:sh(y,1)-y,"next % change":lambda y,r:(sh(y,1)-y)/np.where(np.abs(y)>1e-3,y,1),"3-row change":lambda y,r:sh(y,3)-y,
 "change in 2 rows' time":lambda y,r:sh(y,2)-sh(y,1),"next change +20% noise":lambda y,r:(sh(y,1)-y)*1+.2*np.nanstd(sh(y,1)-y)*r.normal(size=len(y)),"next value":lambda y,r:sh(y,1),
 "sign of next change":lambda y,r:(sh(y,1)>y).astype(int),"centred 5 mean":lambda y,r:pd.Series(y).rolling(5,center=True).mean()}
HONEST={"today":lambda y,r:pd.Series(y)*2+1,"yesterday":lambda y,r:pd.Series(y).shift(1),"today's change":lambda y,r:pd.Series(y).diff(),"7-row mean":lambda y,r:pd.Series(y).rolling(7).mean(),
 "mean change 5":lambda y,r:pd.Series(y).diff().rolling(5).mean(),"month":lambda y,r:pd.Series(np.arange(len(y))%12+1),"month text":lambda y,r:pd.Series([f"m{i%12}" for i in range(len(y))]),
 "noise":lambda y,r:pd.Series(r.normal(size=len(y))),"row number":lambda y,r:pd.Series(np.arange(len(y))*1.5+r.normal(size=len(y))*1e-3),"same time last season":lambda y,r:pd.Series(y).shift(11),"z-score":lambda y,r:(pd.Series(y)-pd.Series(y).rolling(20).mean())/pd.Series(y).rolling(20).std()}
seeds=int(sys.argv[1]); steps=int(sys.argv[2]); n=int(sys.argv[3]); t0=time.time()
for kind,cols in (("LEAK",LEAKS),("HONEST",HONEST)):
    for sname,f in S.items():
        out={c:[0,0] for c in cols}
        for sd in range(seeds):
            r=np.random.default_rng([sd,steps,n]); y=f(r,n+20)
            t=pd.DataFrame({"t":pd.date_range("2000-01-01",periods=n+20,freq="MS"),"y":y}); 
            for c,g in cols.items(): t[c]=np.asarray(g(y,r))
            t=t.iloc[10:10+n].reset_index(drop=True)
            R=forecast(t,"y","t",steps=steps,models=["linear"],n_jobs=1).to_dict()
            for w in R["warnings"]:
                if w["column"] in out: out[w["column"]][0 if w["code"]=="suspected_leak" else 1]+= w["code"] in ("suspected_leak","strong_single_column")
        print(f"{kind:6s} {sname:13s}", {c:f"{a}x {b}w" for c,(a,b) in out.items() if (a+b<seeds if kind=='LEAK' else a+b>0)} or ("all found" if kind=="LEAK" else "none named"), flush=True)
print(seeds,"seeds, steps",steps,"rows",n,round(time.time()-t0),"s")
