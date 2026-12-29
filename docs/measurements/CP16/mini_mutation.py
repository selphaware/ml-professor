"""The tests of the fourteenth pass against each of its faults (P25 to P33, Q36 to Q50) and
against the package as it is: the package must fail none, every fault at least one. The whole
of `verify/forecast_mutations.py`, with every forecast test and every fault, is for GitHub's
runners (D89).

    python docs/measurements/CP16/mini_mutation.py [good,P25,Q36,...]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verify"))
import forecast_check  # noqa: E402
import forecast_mutations as runner  # noqa: E402

FILES = ["tests/test_forecast_moves.py"]
NEW = [f"P{i}" for i in range(25, 34)] + [f"Q{i}" for i in range(36, 51)]

if __name__ == "__main__":
    described = {**{k: v[0] for k, v in forecast_check.FAULTS.items()},
                 **{k: v[0] for k, v in runner.SMALL.items()}}
    wrong = 0
    with tempfile.TemporaryDirectory(prefix="mini-mutation-") as folder:
        for fault in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["good", *NEW]):
            root = runner.build(folder, fault)
            done = subprocess.run(
                [sys.executable, "-m", "pytest", "-c", "tests/pytest.ini", "--rootdir", ".",
                 "--confcutdir", "tests", "-p", "no:cacheprovider", "-q", *FILES],
                cwd=root, capture_output=True, text=True)
            failed = [line[7:].split(" - ")[0].split("::")[-1]
                      for line in done.stdout.splitlines() if line.startswith("FAILED ")]
            shutil.rmtree(root, ignore_errors=True)
            right = not failed if fault == "good" else bool(failed)
            wrong += not right
            print(f"{'ok   ' if right else 'WRONG'} {fault:5s} {described.get(fault, 'the package as it is')}")
            print(f"        {len(failed)} failed: {', '.join(failed)[:260] or done.stdout.strip().splitlines()[-1]}")
            sys.stdout.flush()
    print(f"{wrong} wrong")
    sys.exit(1 if wrong else 0)
