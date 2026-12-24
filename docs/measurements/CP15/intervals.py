"""How often the 95% interval holds the skill the chosen fit has in the long run, measured on
12,000 further rows (D102). Written by the reviewer of the thirteenth pass; linear family.
    python docs/measurements/CP15/intervals.py SEEDS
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
from mlprofessor import series as E  # noqa: E402

def ar(r,n,phi=.9): return lfilter([1],[1,-phi],r.normal(size=n+200))[200:]
def seas(r,n): return 5*np.sin(2*np.pi*np.arange(n)/12)+lfilter([1],[1,-.6],r.normal(size=n+200))[200:]
LONG=12000
CASES=[('ar.9',ar,None,160,1),('ar.9',ar,None,300,6),('ar.9',ar,None,400,12),('ar.9',ar,None,1200,12),
       ('seas',seas,12,160,5),('seas',seas,12,300,12)]
seeds=int(sys.argv[1])
for k,f,s,n,st in CASES:
    t0=time.time(); lo=hi=tot=yes=0; yesfalse=0; gap=[]; pos=0
    for sd in range(seeds):
        r=np.random.default_rng([sd,n,st,11]); y=f(r,LONG)
        rec=forecast(pd.DataFrame({'t':np.arange(n),'y':y[:n]}),'y','t',steps=st,season=s,models=['linear'],n_jobs=1).to_dict()['series'][0]
        h=rec['headline']
        if h['skill_low'] is None or h['family']=='simple': continue
        plan=E.make_plan(n,st,rec['season']); cfg=[c for c in E.configurations(('linear',),plan.season,False,1000) if c['config']==h['model']][0]
        fc=E.Forecaster(y,plan,pd.DataFrame(index=range(LONG)),{},0,1,1000)
        o=np.arange(n+100,LONG-st-1); steps=plan.all_steps
        P=fc.predict(cfg,plan.cut,o,steps); A=E.truth(y,o,steps); G=E.simple_guesses(y,o,steps,plan.cut,plan.season)
        gm={g:E.mean_squares(v,A) for g,v in G.items()}
        true=np.mean(E.step_skills(E.mean_squares(P,A),gm)[0])
        tot+=1; lo+=h['skill_low']>true; hi+=h['skill_high']<true; yes+=h['beats_simple_guess']=='yes'; yesfalse+=(h['beats_simple_guess']=='yes' and true<=0); gap.append(h['skill']-true); pos+=true>0
    print(f"{k} n={n} steps={st} runs={tot} low>true {lo/tot:.3f} high<true {hi/tot:.3f} cover {1-(lo+hi)/tot:.3f} yes={yes/tot:.2f} yes&true<=0 {yesfalse/tot:.3f} (true>0 in {pos/tot:.2f}) mean(skill-true)={np.mean(gap):+.3f} {time.time()-t0:.0f}s",flush=True)
