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
           "    if plan.steps <= MAX_SCREEN_STEPS:\n", "    if plan.steps <= 1000:\n"),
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
    # What the independent review found (D100 to D102), each half put right.
    "Q21": ("the low of the range is one rank too far out", "series.py",
            "ordered[max((n + 1) // 10 - 1, 0)]", "ordered[max((n + 1) // 10 - 2, 0)]"),
    "Q22": ("the interval of a few blocks is not stretched", "series.py",
            "    blocks = n / length\n", "    blocks = 1e9\n"),
    "Q23": ("a step that is near perfect is named only where the mean of the steps is", "ahead.py",
            "    if known and max(known)[0] >= NEAR_PERFECT:\n",
            "    if skill is not None and skill >= NEAR_PERFECT:\n"),
    "Q24": ("a forecast that rests on the columns raises no question", "ahead.py",
            "    _columns_decide(name, configs, records, chosen, kinds, warnings)\n", ""),
    "Q25": ("rows on the 29th or 30th are followed by month ends", "spacing.py",
            "    if (dates.day == ends).all() and (usual == 31 or dates.day.nunique() > 1):\n",
            "    if (dates.day >= 25).all() and dates.day.nunique() > 1:\n"),
    "Q26": ("months written YYYYMM are counted on as numbers", "spacing.py",
            "    elif all(FIRST_MONTH_NUMBER <= key", "    elif False and all(FIRST_MONTH_NUMBER <= key"),
    "Q27": ("the last trading day of a month is followed by its last day", "spacing.py",
            "        return lambda k: months_on(k) + pd.offsets.BMonthEnd(0)\n",
            "        return lambda k: months_on(k) + pd.offsets.MonthEnd(0)\n"),
    "Q28": ("a column is screened against later changes beside no change, not the past's own word",
            "ahead.py", '            ("change", change, _own_past(y, plan, step, change, shares))\n',
            '            ("change", change, np.zeros(len(rows)))\n'),
    "Q29": ("later changes are not read as shares: tomorrow's return is kept", "ahead.py",
            "        if y[:cut].min() > 0:\n", "        if False:\n"),
    "Q30": ("whole-number times are written with a decimal point", "spacing.py",
            "        return keys, form, keys.astype(np.int64) if whole else keys, None, same\n",
            "        return keys, form, keys, None, same\n"),
    "Q31": ("the simple guess shown beside the forecast is always the last value", "ahead.py",
            "float(guesses_ahead[best[k]][0, k])", 'float(guesses_ahead["last_value"][0, k])'),
    "Q32": ("a column is screened no further than the forecast goes", "ahead.py",
            "    furthest = max(plan.steps, MIN_SCREEN_STEPS)\n", "    furthest = plan.steps\n"),
    "Q33": ("the range may leave out its own forecast", "series.py",
            "    return np.minimum(low, 0.0), np.maximum(high, 0.0)\n", "    return low, high\n"),
    "Q34": ("later times of a named zone keep the last row's offset", "spacing.py",
            '            moved = pd.DatetimeIndex(np.asarray(moments)).tz_localize("UTC").tz_convert(zone)\n',
            '            moved = pd.DatetimeIndex(np.asarray(moments)).tz_localize("UTC").tz_convert(\n'
            '                pd.Timestamp(written.iloc[-1]).utcoffset())\n'),
    "Q35": ("the past's own word is learned from rows that have no past yet as well", "ahead.py",
            "    whole = rows >= max(begins, n_lags)\n", "    whole = rows >= 0\n"),
    # The predalpha family and how far (D103 to D107).
    "Q36": ("values further ahead are the next row's: the expected change is not carried on",
            "moves.py", "            return latest * (1.0 + expected) ** steps[None, :]\n",
            "            return latest * (1.0 + expected) ** np.ones_like(steps)[None, :]\n"),
    "Q37": ("a series read by differences is moved on by a share of itself", "moves.py",
            "        return latest + expected * steps[None, :]\n",
            "        return latest * (1.0 + expected * steps[None, :])\n"),
    "Q38": ("a value of zero after the training rows is not named: percentages run on over it",
            "moves.py", "        if self.kind == PERCENT and float(np.min(self.y)) <= 0:\n",
            "        if False:\n"),
    "Q39": ("how_far.csv is written by a run that measured nothing", "forecast_result.py",
            "        if len(self._how_far):\n", "        if True:\n"),
    "Q40": ("the fifths are cut by the size that came, not by the size expected", "moves.py",
            '    order = np.argsort(np.argsort(said, kind="stable"), kind="stable")\n',
            '    order = np.argsort(np.argsort(actual, kind="stable"), kind="stable")\n'),
    "Q41": ("the evidence for a direction is the pot's last value, not the highest it reached",
            "moves.py", "min(model.pot.log_best, LARGEST_POT)", "min(model.pot.log_value, LARGEST_POT)"),
    "Q42": ("the evidence for a size is the pot's last value, not the highest it reached",
            "moves.py", "min(model.size_model.pot.log_best, LARGEST_POT)",
            "min(model.size_model.pot.log_value, LARGEST_POT)"),
    "Q43": ("predalpha is among the default families", "ahead.py",
            'DEFAULT_FAMILIES = ("linear", "forest", "boosting", "sarima")\n',
            'DEFAULT_FAMILIES = ("linear", "forest", "boosting", "sarima", "predalpha")\n'),
    "Q44": ("the rows of how_far.csv are numbered within their series, not in the table",
            "moves.py", '"origin_row": rows[origins],', '"origin_row": origins,'),
    "Q45": ("the simple guess written beside each row is always the long-run average",
            "moves.py", '        "simple_size": guesses[best], ', '        "simple_size": guesses["all_before"], '),
    "Q46": ("the mean of the latest 20 sizes is of 21 of them", "moves.py",
            '            guesses["last_20"][k] = (total[k] - total[k - SHORT]) / SHORT\n',
            '            guesses["last_20"][k] = (total[k] - total[max(k - SHORT - 1, 0)]) / SHORT\n'),
    "Q47": ("the fading average of sizes is not turned from a spread into a size", "moves.py",
            '            guesses["fading_average"][k] = spread * ratio_sum / ratios\n',
            '            guesses["fading_average"][k] = spread\n'),
    "Q48": ("the command does not say how far", "cli.py",
            '        lines += _how_far_lines(series.get("how_far"))\n', ""),
    "Q49": ("the interval of how far is taken as given however short the holdout: a skill above "
            "zero is called better", "moves.py",
            '"beats_simple_guess": verdict(None, skill, between),',
            '"beats_simple_guess": verdict(None, skill, (skill, skill) if skill else None),'),
    "Q50": ("how far is given where PredAlpha said nothing of a held-out row", "moves.py",
            "    if not moves.ready(np.arange(plan.cut - 1, plan.n_rows)):\n", "    if False:\n"),
    # The caller's parameters and folds (CP17; D108 to D112).
    "Q51": ("a series with no room for the folds asked for does not say so", "ahead.py",
            "        if folds != engine.N_FOLDS and len(plan.fold_ends) < folds:\n", "        if False:\n"),
    "Q52": ("a SARIMA order the caller leaves out is 0, not the usual one", "sarima.py",
            "        orders = {**usual, ", "        orders = {**dict.fromkeys(usual, 0), "),
    "Q53": ("the constant the caller asks for is not handed on", "sarima.py",
            '        self.trend = params.get("trend", "auto")\n', '        self.trend = "auto"\n'),
    "Q54": ("SARIMA is always kept stationary, whatever the caller says", "sarima.py",
            "        self.enforced = {name: bool(params.get(name, True))\n",
            "        self.enforced = {name: True\n"),
    "Q55": ("the settings asked for run on the past alone, and the usual ones with the columns",
            "series.py", '                         "params": dict(params), "inputs": inputs, "make": maker}\n'
            "                        for i, params in enumerate(grid)]\n",
            '                         "params": dict(params), "inputs": inputs, "make": maker}\n'
            "                        for i, params in enumerate(grid if inputs == PAST else "
            "_GRIDS[family])]\n"),
    "Q56": ("the summary does not say which setting was chosen", "cli.py",
            '            lines.append("  " + setting)\n', "            pass\n"),
    "Q57": ("input.params holds a range as it was written, not the values that ran", "ahead.py",
            '            "params": catalogue.plain_values(asked), "n_rows": len(frame),\n',
            '            "params": {f: {n: [v[0]] for n, v in p.items()} for f, p in asked.items()}, '
            '"n_rows": len(frame),\n'),
    "Q58": ("how far names the first setting of PredAlpha, whichever said it", "ahead.py",
            "            engine.skill_interval, _verdict, config=said_by)\n",
            "            engine.skill_interval, _verdict)\n"),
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
