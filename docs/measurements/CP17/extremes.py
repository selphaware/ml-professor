"""Every parameter at the ends of what the catalogue says it takes, through the whole of profile() or forecast(): a result or a
named error, never a crash of the process, an error without a name, or a run that does not end (60 s)."""
import sys, time, multiprocessing as mp, warnings, collections
sys.path.insert(0, "/home/claude/ml-professor")
LIMIT = 60
LONG = {("forest", "n_estimators"), ("boosting", "max_iter"), ("network", "hidden_layer_sizes"), ("svm", "max_iter")}   # asked for more, they do more
def cases():
    from mlprofessor import params
    for ahead, catalogue in ((False, params.PROFILE), (True, params.FORECAST)):
        for family, tasks in catalogue.items():
            for task, specs in tasks.items():
                if ahead and family not in ("sarima", "predalpha", "svm", "linear"): continue
                for spec in specs:
                    values = []
                    if spec.whole and not spec.sequence:
                        least, most = spec.whole
                        values += [least, least + 1] + ([most] if most is not None else [] if (family, spec.name) in LONG else [2**31 - 1, 2**31, 2**32, 2**62, 2**63 - 1, 2**63, 10**30])
                    if spec.number and not spec.sequence:
                        low, high = spec.number
                        if low is None: values += [-1.7e308, -1e10, -1.0]
                        elif not spec.above: values += [float(low)]
                        else: values += [low + 5e-324 if low == 0 else low]
                        base = low or 0
                        values += [base + x for x in (1e-300, 1e-12, 1e-6)]
                        if high is None: values += [1e6, 1e12, 1e100, 1.7e308]
                        else: values += [high - 1e-12, high - 1e-16] + ([] if spec.below else [float(high)])
                    if spec.sequence:
                        n = spec.sequence[0]
                        for x in ((1, 2) if spec.whole else (0.0, 5e-324, 1e-12, 1e-3, 1e6, 1e100, 1.7e308)):
                            values.append(tuple([x] * max(n, 1)))
                        values.append(tuple([1] * spec.sequence[1]))
                    for value in values:
                        if spec.sequence or spec.whole and isinstance(value, int) or not isinstance(value, int):
                            yield ahead, family, task, spec.name, value
def one(case):
    import numpy as np, pandas as pd, mlprofessor
    from mlprofessor import errors
    ahead, family, task, name, value = case
    rng = np.random.default_rng(0)
    x = rng.normal(size=(160, 3))
    s = x[:, 0] - x[:, 1] + 0.5 * rng.normal(size=160)
    more = {}
    if name == "degree": more = {"kernel": "poly"}
    if name == "coef0": more = {"kernel": "sigmoid"}
    if name in ("validation_fraction", "n_iter_no_change", "tol") and family == "boosting": more = {"early_stopping": True}
    if name == "quantile": more = {"loss": "quantile"}
    if name in ("momentum", "power_t") and family == "network": more = {"solver": "sgd", "learning_rate": "invscaling"}
    if name == "l1_ratio": more = {"solver": "saga"}
    try:
        if ahead:
            y = 100 * np.exp(np.cumsum(0.01 * rng.normal(size=340)))
            r = mlprofessor.forecast(pd.DataFrame({"t": pd.date_range("2020-01-01", periods=340), "y": y}), "y", "t", models=[family], params={family: {name: value, **more}}, max_iter=60, n_jobs=1, folds=2).to_dict()
            table = r["series"][0]["models"]
        else:
            f = pd.DataFrame(x, columns=["a", "b", "c"]).assign(k=np.where(x[:, 2] > 0, "u", "v"), y=np.where(s > 0, "p", "n") if task == "classification" else s)
            r = mlprofessor.profile(f, "y", time_col=False, group_col=False, models=[family], params={family: {name: value, **more}}, max_iter=60, n_jobs=1, folds=2).to_dict()
            table = r["models"]
        mine = [m for m in table if m["family"] == family]
        return "fitted" if any(m["status"] == "fitted" for m in mine) else "failed: " + str(mine[0]["error"])[:70]
    except errors.ProfileError as e:
        return f"named {e.code}: {str(e)[-70:]}"
    except BaseException as e:
        return f"RAW {type(e).__name__}: {str(e)[:100]}"
def work(inbox, outbox):
    warnings.simplefilter("ignore")
    import os
    os.dup2(os.open("/dev/null", os.O_WRONLY), 2)
    for at, case in iter(inbox.get, None):
        outbox.put((at, "started", time.time()))
        outbox.put((at, one(case), time.time()))
if __name__ == "__main__":
    todo = list(cases())
    part, of = int(sys.argv[1]), int(sys.argv[2])
    todo = todo[part::of]
    print(len(todo), "cases", flush=True)
    ctx = mp.get_context("spawn")
    seen = collections.Counter(); at = 0; slow = []
    worker = None
    while at < len(todo):
        if worker is None:
            inbox, outbox = ctx.Queue(), ctx.Queue(); worker = ctx.Process(target=work, args=(inbox, outbox)); worker.start()
        inbox.put((at, todo[at])); said = None; begun = time.time()
        while said is None:
            try:
                got = outbox.get(timeout=1)
                if got[1] == "started": begun = got[2]
                else: said = got[1]
            except Exception:
                if not worker.is_alive(): said = f"CRASHED the process, exit code {worker.exitcode}"
                elif time.time() - begun > LIMIT: said = f"NOT ENDED in {LIMIT} s"; worker.kill()
        took = time.time() - begun
        if said.startswith(("RAW", "CRASHED", "NOT ENDED")) or took > 15:
            print(f"{'forecast' if todo[at][0] else 'profile'} {' '.join(map(str, todo[at][1:4]))} = {todo[at][4]!r}: {said} ({took:.0f} s)", flush=True)
        if said.startswith(("CRASHED", "NOT ENDED")): worker.join(); worker = None
        seen[said.split(":")[0].split(",")[0] if not said.startswith("failed") else "failed"] += 1; at += 1
    if worker: inbox.put(None); worker.join()
    print(dict(seen), flush=True)
