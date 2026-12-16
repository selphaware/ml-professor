import json, collections, numpy as np
rows = [json.loads(l) for l in open("fishing.jsonl")]
by = collections.defaultdict(dict)
for r in rows: by[r["k"]][json.dumps(r["models"])] = r
single = ['null', '["linear"]', '["tree"]', '["forest"]', '["boosting"]', '["network"]']
allfive = json.dumps(["linear", "tree", "forest", "boosting", "network"])
ks = [k for k in sorted(by) if len(by[k]) == 7]
best, dflt, five, minp, anysig, dsig, fsig, lowpos = [], [], [], [], 0, 0, 0, 0
for k in ks:
    s = [by[k][m]["skill"] for m in single]; p = [by[k][m]["p"] for m in single]
    best.append(max(s)); dflt.append(by[k]['null']["skill"]); five.append(by[k][allfive]["skill"]); minp.append(min(p))
    anysig += min(p) < 0.05; dsig += by[k]['null']["p"] < 0.05; fsig += by[k][allfive]["p"] < 0.05
    lowpos += any(by[k][m]["low"] is not None and by[k][m]["low"] > 0 for m in single)
print("datasets", len(ks))
print("default run:   mean skill %+.3f, p<0.05 on %d" % (np.mean(dflt), dsig))
print("all five in one run: mean skill %+.3f, p<0.05 on %d" % (np.mean(five), fsig))
print("best of six runs (default + each family alone): mean skill %+.3f, range %+.3f..%+.3f, some run p<0.05 on %d, some run's skill interval above 0 on %d" % (np.mean(best), min(best), max(best), anysig, lowpos))
for m in single + [allfive]:
    s = [by[k][m]["skill"] for k in ks]; print("  %-48s mean %+.3f sd %.3f  p<0.05: %d" % (m, np.mean(s), np.std(s, ddof=1), sum(by[k][m]["p"] < 0.05 for k in ks)))
