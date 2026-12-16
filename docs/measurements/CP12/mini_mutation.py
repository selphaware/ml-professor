"""The eleventh pass's variants against the pass's own test files only (the whole
mutation check runs the whole suite; this is the quick form for a two-core session)."""
import sys, os, subprocess, tempfile, json, shutil
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0, "/home/claude/ml-professor/verify")
import mutation_check as mc

FILES = ["tests/test_roles_argument.py", "tests/test_roles_cli.py", "tests/test_roles_step5.py",
         "tests/test_roles_screen.py", "tests/test_roles_copies.py", "tests/test_guard_roles.py"]
cases = ["good"] + [f"F{i}" for i in range(43, 50)] + [f"M{i}" for i in range(82, 99)]
root = Path(tempfile.mkdtemp(prefix="mini_mut_"))
results = {}
for case in cases:
    project = mc.build(root, case, set())
    report = root / f"{case}.xml"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTHONPATH")}
    env.update(PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-c", "tests/pytest.ini", "--rootdir", ".", "--confcutdir", "tests",
           "-p", "no:cacheprovider", "-q", "--junitxml", str(report), "tests/" + mc.PROBE] + FILES
    proc = subprocess.run(cmd, cwd=str(project), env=env, capture_output=True, text=True)
    failed, total, probe_ok = [], 0, False
    for item in ET.parse(report).iter("testcase"):
        name = f"{item.get('classname','').split('.')[-1]}.py::{item.get('name')}"
        bad = bool({c.tag for c in item} & {"failure", "error", "skipped"})
        if name.startswith(mc.PROBE):
            probe_ok = not bad; continue
        total += 1
        if bad: failed.append(name)
    results[case] = dict(total=total, failed=failed, probe_ok=probe_ok)
    own = [f for f in failed if f"test_{case.lower()}_" in f]
    print(f"{case:5s} probe={'ok' if probe_ok else 'BAD'} failed {len(failed):3d} of {total}; named for it: {len(own)}; e.g. {[f.split('::')[1][:60] for f in failed[:3]]}", flush=True)
    shutil.rmtree(project, ignore_errors=True)
json.dump(results, open("/home/claude/scratch/mut/mini_mutation.json", "w"), indent=1)
