import sys, time, cProfile, pstats, io
side = sys.argv[1]
sys.path.insert(0, {"app": "/home/claude/ml-professor", "ref": "/home/claude/ml-professor/verify/reference"}[side])
import pandas as pd, mlprofessor
df = pd.read_csv("/home/claude/ml-professor/verify/artifacts/data/network_rings.csv")
t = time.time()
pr = cProfile.Profile(); pr.enable()
r = mlprofessor.profile(df, "inside", time_col=False, group_col=False, n_jobs=1, models=["network"], seed=0)
pr.disable()
print(side, "seconds", round(time.time() - t, 1), "skill", round(r.headline["skill"], 4))
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(28); 
print("\n".join(l[:150] for l in s.getvalue().splitlines()[4:42]))
