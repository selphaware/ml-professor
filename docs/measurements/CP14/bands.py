"""The ranges behind the bands of verify/forecast_check.py: 30 seeds, the build and the
broken copies each band is there to catch. Run from the repo root:
    python docs/measurements/CP14/bands.py > docs/measurements/CP14/bands.txt
"""
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "verify"))
import forecast_check as gate  # noqa: E402

SEEDS = range(30)
WANTED = sys.argv[1:]          # some bands alone, by name
CASES = {"seasonal": ("seasonal", [None, "P6"], lambda s: s["headline"]["skill"]),
         "walk": ("walk", [None, "P7"], lambda s: s["headline"]["skill"]),
         "same_day": ("same_day", [None, "P8"], lambda s: s["headline"]["skill"]),
         "driver_step_1": ("driver", [None, "P9", "P10"], lambda s: s["steps"][0]["skill"]),
         "driver_step_3": ("driver", [None], lambda s: s["steps"][2]["skill"])}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        packages = {f: gate.copy_package(Path(tmp) / str(f), f)
                    for f in {f for _, faults, _ in CASES.values() for f in faults}}

        def one(job):
            run, fault, seed = job
            work = Path(tmp) / f"{run}-{fault}-{seed}"
            work.mkdir()
            data = gate.write_dataset(gate.RUNS[run][0], work, base=5000 + seed)
            done = gate.launch(packages[fault], run, data, work / "out")
            if done.returncode:
                return job, None
            return job, json.loads((work / "out" / "forecast.json").read_text("utf-8"))["series"][0]

        cases = {n: c for n, c in CASES.items() if not WANTED or n in WANTED}
        jobs = sorted({(run, f, s) for run, faults, _ in cases.values() for f in faults
                       for s in SEEDS}, key=str)
        with ThreadPoolExecutor(2) as pool:
            found = dict(pool.map(one, jobs))
    print("band            copy   lowest   median  highest   runs  verdicts")
    for name, (run, faults, read) in cases.items():
        for fault in faults:
            series = [found[run, fault, s] for s in SEEDS if found[run, fault, s]]
            values = sorted(read(s) for s in series)
            said = [s["headline"]["beats_simple_guess"] for s in series]
            print(f"{name:15s} {str(fault or 'good'):5s} {values[0]:8.3f} "
                  f"{values[len(values) // 2]:8.3f} {values[-1]:8.3f} {len(values):6d}  "
                  + " ".join(f"{v}={said.count(v)}" for v in ("yes", "unclear", "no")))


if __name__ == "__main__":
    main()
