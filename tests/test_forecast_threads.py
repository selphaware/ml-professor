"""The first `forecast()` of a process computes as every later one does (spec 13.7; D97).

A limit on threads reaches only the libraries that are loaded when it is set. SciPy's linear
algebra, which SARIMA uses, is not loaded by `import predictable_professor`: loaded during the first call,
it ran on every core there and on one from the second call on, and a fit could end elsewhere.
Each case needs a new process, and one whose libraries would take several threads.
"""
import json
import os
import subprocess
import sys

import pytest

import mlp_helpers as h

SCRIPT = """
import json, sys
import cp14_helpers as c
from predictable_professor import ahead
from threadpoolctl import threadpool_info

real, seen = ahead._verdict, []

def spy(*args, **options):
    seen.append({i["filepath"]: i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"})
    return real(*args, **options)

ahead._verdict = spy
documents = []
for _ in range(2):
    document = c.forecast(c.seasonal(n=120), "month", steps=3, season=12,
                          models=sys.argv[1].split(",")).to_dict()
    document["meta"].pop("timing")
    documents.append(document)
print(json.dumps({"threads": seen, "documents": documents}))
"""


def _new_process(models):
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    env.update(OPENBLAS_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(h.REPO_ROOT), str(h.REPO_ROOT / "tests")]))
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT, models],
                          cwd=h.REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("models", ["sarima", "linear"])
def test_the_first_call_of_a_process_is_like_the_next(models):
    got = _new_process(models)
    first, second = got["threads"]
    assert len(first) >= 2, "NumPy's and SciPy's libraries are both loaded by then"
    assert set(first.values()) == {1}, first
    assert set(second.values()) == {1}, second
    assert got["documents"][0] == got["documents"][1]
