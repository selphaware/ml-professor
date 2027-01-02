"""The first `profile()` of a process is held to the threads of every later one (D17, D99).

A limit on threads reaches only the libraries that are loaded when it is set. `import
predictable_professor` loads NumPy's linear algebra and not SciPy's, which the linear models use, nor
OpenMP, which the trees use. So each case needs a new process, and one whose libraries would
take several threads. The threads themselves are read, as the run's limit ends: on most tables,
and on some processors, four threads give the numbers of one.
"""
import json
import os
import subprocess
import sys

import pytest

import mlp_helpers as h

SCRIPT = """
import json, sys
import predictable_professor, numpy as np, pandas as pd, threadpoolctl

seen, leave = [], threadpoolctl.threadpool_limits.__exit__

def look_and_leave(self, *error):
    seen.append([[i["user_api"], i["num_threads"]] for i in threadpoolctl.threadpool_info()])
    return leave(self, *error)

threadpoolctl.threadpool_limits.__exit__ = look_and_leave
rng = np.random.default_rng(3)
x = rng.normal(size=(120, 6))
y = x[:, 0] + rng.normal(size=120)
table = pd.DataFrame(x, columns=[f"x{i}" for i in range(6)])
table["y"] = y if sys.argv[1] == "regression" else np.where(y > 0, "a", "b")
threads, documents = [], []
for _ in range(2):
    before = len(seen)
    document = predictable_professor.profile(table, "y", time_col=False, group_col=False,
                                   profile="fast", n_jobs=1).to_dict()
    document["meta"].pop("timing")
    threads.append(seen[before])
    documents.append(document)
print(json.dumps({"threads": threads, "documents": documents,
                  "statsmodels": "statsmodels" in sys.modules}))
"""


def _new_process(task):
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    env.update(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(h.REPO_ROOT))
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT, task],
                          cwd=h.REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_the_first_call_of_a_process_is_held_like_the_next(task):
    got = _new_process(task)
    for call in got["threads"]:
        assert {api for api, _ in call} == {"blas", "openmp"}, call
        assert len([api for api, _ in call if api == "blas"]) >= 2, "NumPy's and SciPy's"
        assert {count for _, count in call} == {1}, call
    assert got["documents"][0] == got["documents"][1]
    assert not got["statsmodels"], "profile() never loads it (D97)"
