import sys, time, json, hashlib
mode = sys.argv[1]
sys.path.insert(0, "/home/claude/ml-professor")
import sklearn, pandas as pd, mlprofessor
if mode == "skip": sklearn.set_config(skip_parameter_validation=True)
if mode == "both": sklearn.set_config(skip_parameter_validation=True, assume_finite=True)
df = pd.read_csv("/home/claude/ml-professor/verify/artifacts/data/network_rings.csv")
t = time.time()
r = mlprofessor.profile(df, "inside", time_col=False, group_col=False, n_jobs=1, models=["network"], seed=0)
d = r.to_dict(); d["meta"].pop("timing", None)
print(mode, "seconds", round(time.time() - t, 1), "skill", r.headline["skill"], hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10], flush=True)
