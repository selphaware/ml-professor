"""Do the tests of `forecast()` catch what they are there to catch? (D98)

For the package as it is and for each fault, a throwaway project is made outside the repo
(the tests, and a copy of the package with that one line changed) and the forecast tests are
run there until the first failure. The package as it is must fail nothing; every fault must
fail something. The faults are the judge's own (`forecast_check.FAULTS`) and the smaller
ones below, which no check of the judge is relied on to see.

    python verify/forecast_mutations.py [--jobs N] [--only good,P3,Q1]

Exit code 0 when all of that holds, 1 when it does not, 3 when a project cannot be built.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import forecast_check  # noqa: E402
from gatekit import HarnessError  # noqa: E402

SMALL = {
    "Q1": ("the forecast is of the fit on the training rows", "ahead.py",
           "        ahead = runner.predict(configs[chosen], plan.n_rows, last, steps)[0]\n",
           "        ahead = runner.predict(configs[chosen], plan.cut, last, steps)[0]\n"),
    "Q2": ("the levels and medians of the columns are learned from every row", "series.py",
           "ready = Preprocessor(self.kinds).fit(known.iloc[fit_rows])",
           "ready = Preprocessor(self.kinds).fit(known)"),
    "Q3": ("the past is standardised over the rows predicted", "series.py",
           "            mean, spread = fit_x.mean(axis=0), fit_x.std(axis=0)\n",
           "            mean, spread = new_x.mean(axis=0), new_x.std(axis=0)\n"),
    "Q4": ("a skill above 0 is called better whatever its interval", "ahead.py",
           'return "yes" if interval is not None and interval[0] > 0 else "unclear"',
           'return "yes"'),
    "Q5": ("a SARIMA that differences also gets a constant", "sarima.py",
           'self.trend = "n" if differenced else "c"', 'self.trend = "c"'),
    "Q6": ("statsmodels' warnings reach the caller", "sarima.py",
           '        warnings.simplefilter("ignore")\n', '        warnings.simplefilter("always")\n'),
    "Q7": ("a step of whole seasons looks back at the origin's own season wrongly", "series.py",
           "        back = season * -(-steps // season) - steps\n",
           "        back = season * (steps // season + 1) - steps\n"),
    "Q8": ("among equal configurations the later one is used", "series.py",
           '-(records[i]["cv_skill"] or 0.0), i))', '-(records[i]["cv_skill"] or 0.0), -i))'),
    "Q9": ("beyond twelve steps only the steps spread evenly are screened", "ahead.py",
           "    if plan.steps > MAX_SCREEN_STEPS:\n", "    if plan.steps > 1000:\n"),
    "Q10": ("a column the caller keeps is excluded all the same", "ahead.py",
            '            if caller_roles.get(name) == "feature":\n', "            if False:\n"),
    "Q11": ("a default family left out is not named", "ahead.py",
            "    if defaults and set(DEFAULT_FAMILIES)", "    if False and set(DEFAULT_FAMILIES)"),
    "Q12": ("a SARIMA fit that ends at its cap is not named", "series.py",
            "            if model.stopped_at_cap:\n", "            if False:\n"),
    "Q13": ("missing dates are not mentioned", "ahead.py",
            '        elif spacing["n_uneven"]:\n', "        elif False:\n"),
    "Q14": ("the season is decided on rows that do not hold it", "series.py",
            "    return 2 * season + 2 <= _latest_fold_end(cut, steps)\n", "    return True\n"),
    "Q15": ("the rows are read in file order", "ahead.py",
            '        ordered = positions[np.argsort(keys[positions], kind="stable")]\n',
            "        ordered = positions\n"),
    "Q16": ("the simple guess is never used, however the models did", "series.py",
            '    fitted = [i for i, r in enumerate(records) if r["status"] == "fitted"]\n',
            '    fitted = [i for i, r in enumerate(records) if r["status"] == "fitted"]\n'
            '    fitted = [i for i in fitted if records[i].get("family") != SIMPLE] or fitted\n'),
    "Q17": ("the slope of the straight line is of every row", "series.py",
            "    slope = (y[end - 1] - y[0]) / (end - 1)\n",
            "    slope = (y[-1] - y[0]) / (len(y) - 1)\n"),
    "Q18": ("the interval draws origins one by one", "series.py",
            "    length = max(uncertainty.block_length(n), steps)\n", "    length = 1\n"),
    "Q19": ("the SARIMA parameters are estimated on the holdout as well", "series.py",
            ".fit(self.y[:end])", ".fit(self.y[:max(end, self.plan.cut + 5)])"),
    "Q20": ("the errors' range is of the training rows' mean, not centred on the forecast",
            "ahead.py", '"low": float(ahead[k] + low[k])', '"low": float(ahead[k] - abs(high[k]))'),
}


def build(folder, fault):
    root = Path(folder) / fault
    root.mkdir()
    if fault in SMALL:
        package = forecast_check.copy_package(root)
        _, file, line, instead = SMALL[fault]
        text = (package / file).read_text(encoding="utf-8")
        if text.count(line) != 1:
            raise HarnessError(f"fault {fault}: its line is found {text.count(line)} times in {file}")
        (package / file).write_text(text.replace(line, instead), encoding="utf-8", newline="\n")
    else:
        forecast_check.copy_package(root, None if fault == "good" else fault)
    shutil.copytree(HERE.parent / "tests", root / "tests",
                    ignore=shutil.ignore_patterns("__pycache__", "fixtures"))
    return root


def judge(folder, fault, leave_out=()):
    """The tests that fail on one copy. `leave_out`: those that fail on the good one, which
    would seem to catch every fault and prove nothing."""
    root = build(folder, fault)
    files = sorted(str(p.relative_to(root)) for p in (root / "tests").glob("test_forecast_*.py"))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", "tests/pytest.ini", "--rootdir", ".", "--confcutdir",
         "tests", "-p", "no:cacheprovider", "-q", *([] if fault == "good" else ["-x"]),
         *(f"--deselect={name}" for name in leave_out), *files],
        cwd=root, capture_output=True, text=True)
    if done.returncode not in (0, 1):
        raise HarnessError(f"{fault}: the tests did not run:\n{done.stdout[-1500:]}{done.stderr[-500:]}")
    failed = [line[7:] for line in done.stdout.splitlines() if line.startswith("FAILED ")]
    shutil.rmtree(root, ignore_errors=True)
    return fault, failed, done.stdout.strip().splitlines()[-1]


def main():
    faults = {**{k: v[0] for k, v in forecast_check.FAULTS.items()},
              **{k: v[0] for k, v in SMALL.items()}}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    cases = args.only.split(",") if args.only else ["good", *faults]
    wrong = 0
    with tempfile.TemporaryDirectory(prefix="forecast-mutations-") as folder, \
            ThreadPoolExecutor(args.jobs) as pool:
        first = [judge(folder, "good")] if "good" in cases else []
        broken = [name.split(" - ")[0] for _, failed, _ in first for name in failed]
        rest = pool.map(lambda f: judge(folder, f, broken), [f for f in cases if f != "good"])
        for fault, failed, last in chain(first, rest):
            right = not failed if fault == "good" else bool(failed)
            wrong += not right
            print(f"{'ok    ' if right else 'WRONG '} {fault:5s} {faults.get(fault, 'the package')}"
                  f"\n         {failed[0][:143] if failed else last}", flush=True)
            for name in failed[1:] if fault == "good" else []:
                print(f"         {name[:143]}", flush=True)
    print(f"{len(cases)} cases, {wrong} wrong")
    return 1 if wrong else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HarnessError as exc:
        print(f"HARNESS ERROR: {exc}")
        sys.exit(3)
