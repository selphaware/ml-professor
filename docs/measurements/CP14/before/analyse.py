import json, numpy as np, pandas as pd
R = json.load(open("results.json"))
rows=[]
for r in R:
    base = np.min([v for k,v in r["mse"].items() if k.startswith("b:")], axis=0)
    for k,v in r["mse"].items():
        rel = np.array(v)/base; rows.append((r["name"], r["n"], k, rel.mean(), rel[0], rel[-1]))
D = pd.DataFrame(rows, columns="series n model rel h1 hH".split())
T = D.pivot(index="model", columns="series", values="rel")
g = lambda x: np.exp(np.log(x).mean())
out = pd.DataFrame({"gmean_rel": T.apply(g,axis=1), "median": T.median(axis=1), "beats_naive": (T<1).sum(axis=1), "worst": T.max(axis=1)})
for c in ("h1","hH"): out[c+"_gmean"] = D.pivot(index="model", columns="series", values=c).apply(g,axis=1)
out["secs_total"] = pd.DataFrame({r["name"]: r["secs"] for r in R}).sum(axis=1)
pd.set_option("display.width",200); print(len(R),"series"); print(out.sort_values("gmean_rel").round(3).to_string())
main = ["linear/direct/change","forest/direct/change","boosting/direct/change","network/recursive/change","sarima"]
print("\nbest single family, count of series:"); print(T.loc[main].idxmin().value_counts().to_string())
print("\nnone beats the naive baseline on:", list(T.columns[(T.loc[main].min()>=1)]))
print(T.loc[main+["pick:one of 4","avg:best2","avg:all4","b:last_value"]].T.round(2).to_string())
s=[r["name"] for r in R if r["m"]>1]; n=[r["name"] for r in R if r["m"]<=1]
k=main+["pick:one of 4","avg:best2","avg:all4"]
print(pd.DataFrame({f"seasonal({len(s)})":T.loc[k,s].apply(g,axis=1),f"not({len(n)})":T.loc[k,n].apply(g,axis=1)}).round(3))
print({r["name"]: r["sarima"] for r in R})
print("\nwithout the hourly temperature and PBS series:")
U=T.drop(columns=["vg_temp_hourly","sk_pbs"]); print(U.loc[k].apply(g,axis=1).round(3).to_string()); print((U.loc[k]<1).sum(axis=1).to_string())
W=T.loc[main]; print("sarima within 5% of best family on", int((W.loc["sarima"]<=1.05*W.min()).sum()), "linear", int((W.loc["linear/direct/change"]<=1.05*W.min()).sum()))
print("worst regret of always using one family (rel / best family):"); print((W/W.min()).max(axis=1).round(2).to_string())
