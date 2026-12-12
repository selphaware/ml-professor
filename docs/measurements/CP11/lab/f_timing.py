"""F. Run time of the built application against the number of classes (section 9).

Run (from anywhere, on a quiet machine): python -B f_timing.py [--profiles fast,full]

One run each of the fast and the full profile on 2,000 rows by 10 numeric columns,
the classes cut from a noisy linear score into k bands of equal size (k = 2, 3, 5,
10; text labels c0..c{k-1}), random scheme, `n_jobs=1`, tool seed 0, OpenMP and BLAS
held to one thread. Prints the seconds of each run (wall clock, `profile()` called
in-process), the chosen model and skill, and the machine's one-minute load average
before the run. The application only (`mlprofessor` at the repo root).
"""
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import mlprofessor            # noqa: E402


def table(k, n=2000, columns=10, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, columns))
    score = x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=n)
    cuts = np.quantile(score, np.linspace(0, 1, k + 1)[1:-1])
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(columns)])
    frame["label"] = [f"c{c}" for c in np.searchsorted(cuts, score)]
    return frame


def main():
    profiles = ("fast", "full")
    if "--profiles" in sys.argv:
        profiles = tuple(sys.argv[sys.argv.index("--profiles") + 1].split(","))
    print(f"package: mlprofessor at the repo root; cores: {os.cpu_count()}")
    print("profile\tclasses\tseconds\tload_1min_before\tmetric\tmodel\tskill")
    for prof in profiles:
        for k in (2, 3, 5, 10):
            frame = table(k)
            load = os.getloadavg()[0]
            start = time.perf_counter()
            result = mlprofessor.profile(frame, "label", time_col=False, group_col=False,
                                         profile=prof, seed=0, n_jobs=1)
            seconds = time.perf_counter() - start
            h = result.to_dict()["headline"]
            print(f"{prof}\t{k}\t{seconds:.1f}\t{load:.2f}\t{h['metric']}\t{h['model']}"
                  f"\t{h['skill']:.3f}", flush=True)


if __name__ == "__main__":
    main()
