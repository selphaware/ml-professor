"""`forecast()`: read a table as one to five series and predict each one ahead (spec 13)."""
import os
import time
from numbers import Integral

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from predictable_professor import errors, leakage, models, moves, pipeline, sarima
from predictable_professor import params as catalogue
from predictable_professor import series as engine
from predictable_professor.columns import assign_roles, check_roles, check_roles_found, refusal_error
from predictable_professor.columns import roles_in_column_order
from predictable_professor.forecast_result import (BACKTEST_KEYS, FORECAST_COLUMN_KEYS,
                                                   FORECAST_LIMITATIONS, ForecastResult)
from predictable_professor.load import load_table, read_number_columns, usable_rows
from predictable_professor.preprocess import check_feature_names
from predictable_professor.spacing import MAX_SEASON, OUT_OF_RANGE, read_clock, read_spacing, stamp
from predictable_professor.task import class_value, decide_task, read_target_values

MAX_STEPS = 60
MAX_SERIES = 5
MAX_SERIES_ROWS = 3000
MIN_SCREEN_STEPS = 5        # a column may hold a row further on than the forecast goes
MAX_SCREEN_STEPS = 12
NEAR_PERFECT = 0.98
COLUMNS_DECIDE = 0.25       # skill over the folds that the other columns add to the past
THREADS_FROM_ROWS = 2000    # below it, starting threads takes longer than they save
FAMILIES = (*models.FAMILY_NAMES, "sarima", "predalpha")
DEFAULT_FAMILIES = ("linear", "forest", "boosting", "sarima")
ROWS_ITEMS = ("loaded", "dropped_missing_target", "dropped_missing_time", "dropped_row_cap",
              "training", "holdout")


def _whole(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def check_models(names):
    """`models` as a tuple of family names in the fixed order, or the default set."""
    if names is None:
        return DEFAULT_FAMILIES
    if isinstance(names, str) or not isinstance(names, (list, tuple, set, frozenset)):
        raise errors.InputError(
            "models must be None or a list, tuple, set or frozenset of family names "
            f"({', '.join(FAMILIES)}); got {names!r}.")
    if len(names) == 0:
        raise errors.InputError("models is empty; name at least one family of "
                                f"{', '.join(FAMILIES)}, or pass None for the default set.")
    for name in names:
        if not isinstance(name, str) or name not in FAMILIES:
            raise errors.InputError(f"models names {name!r}, which is no model family; the "
                                    f"families are {', '.join(FAMILIES)} (the case counts).")
    return tuple(name for name in FAMILIES if name in names)


def check_arguments(data, target, time_col, steps, season, group_col, roles, models_arg,
                    max_iter, seed, out_dir, n_jobs, folds=engine.N_FOLDS):
    """`InputError` for any argument outside spec 13.1, before anything is loaded."""
    if not isinstance(time_col, str):
        raise errors.InputError(
            "time_col must name the column that orders the rows: a forecast needs time "
            f"order; got {time_col!r}.")
    if not _whole(steps) or not 1 <= steps <= MAX_STEPS:
        raise errors.InputError(
            f"steps must be a whole number from 1 to {MAX_STEPS}; got {steps!r}.")
    if season is not None and season is not False and (
            not _whole(season) or not 1 <= season <= MAX_SEASON):
        raise errors.InputError(
            "season must be None (worked out from the timestamps), False (none) or a whole "
            f"number of rows from 1 (none) to {MAX_SEASON}; got {season!r}.")
    # The arguments shared with profile() follow its own rules.
    pipeline.check_arguments(data, target, "regression", time_col, 0, "full", seed, out_dir,
                             n_jobs, "error", group_col, roles, None, max_iter, folds)
    check_models(models_arg)


def check_params(params, families):
    """`params` read, `{family: {parameter: values}}`; a forecast is always a regression."""
    return catalogue.check(params, families, (models.REGRESSION,),
                           catalogue.FORECAST)[models.REGRESSION]


def _warning(code, message, column=None, series=None):
    return {"series": series, "code": code, "column": column, "message": message}


def _of(name):
    """` of series 'x'`, or nothing for a table of one series."""
    return "" if name is None else f" of series {name!r}"


def _table_series(frame, loaded, usable, keys, group_col, time_col, no_zone):
    """`[(name, usable positions in time order)]`, in the order the series first appear.
    `no_zone`: the times hold hours and name no zone."""
    if group_col is None:
        parts = [(None, np.arange(len(usable)))]
    else:
        codes = pipeline._read_entity_column(loaded[group_col], group_col, usable)[usable]
        found, first = np.unique(codes, return_index=True)
        if len(found) > MAX_SERIES:
            raise errors.TooManySeriesError(
                f"{group_col!r} tells {len(found)} series apart; one run takes at most "
                f"{MAX_SERIES}. Keep the rows of up to {MAX_SERIES} of them and run again.")
        parts = [(str(class_value(loaded[group_col].iloc[usable[at]])).strip(),
                  np.flatnonzero(codes == code))
                 for code, at in sorted(zip(found, first), key=lambda pair: pair[1])]
    out = []
    for name, positions in parts:
        ordered = positions[np.argsort(keys[positions], kind="stable")]
        same = int(np.count_nonzero(keys[ordered][1:] == keys[ordered][:-1]))
        if same:
            advice = ("If the table holds several series (one for each share, shop or place), "
                      "name the column that tells them apart as group_col; a run takes up to "
                      f"{MAX_SERIES}." if group_col is None else
                      "Keep one row for each timestamp of a series, such as their mean or sum.")
            if no_zone:
                advice += (" If they are local times, the hour that comes twice when the clocks go "
                           "back repeats too: give the times in UTC or with their offset.")
            raise errors.RepeatedTimestampsError(
                f"{same} row(s){_of(name)} repeat a timestamp of {time_col!r}; a forecast "
                f"reads one row for each. {advice}")
        out.append((name, ordered))
    return out


def _season(season_arg, spacing, n_rows, steps, name):
    """The season used, how it was decided, and a warning when a season does not fit."""
    declared = season_arg is not None
    season = int(season_arg or 1) if declared else spacing["season"]
    if season > 1 and not engine.season_fits(n_rows, steps, season):
        note = _warning(
            "season_not_used",
            f"A season of {season} rows was {'asked for' if declared else 'expected'}{_of(name)}"
            f", but {n_rows} rows do not hold enough whole seasons to learn it and to test it "
            f"{steps} step(s) ahead; the run goes on without a season.", series=name)
        return 1, "not enough rows", note
    if declared:
        return season, "declared", None
    return season, "spacing" if spacing["regular"] else "none", None


def _screen_steps(features, kinds, y, plan):
    """`{step: columns to read}`: every step up to twelve, five at least; beyond that twelve spread evenly,
    and for each numeric column the steps it follows most closely, by its level against the
    target's and by itself against the target's change of one row."""
    cut = plan.cut
    furthest = max(plan.steps, MIN_SCREEN_STEPS)
    spread = np.linspace(1, furthest, min(furthest, MAX_SCREEN_STEPS)).round().astype(int)
    wanted = {int(step): list(kinds) for step in np.unique(spread)}
    if plan.steps <= MAX_SCREEN_STEPS:
        return wanted

    def follows(a, b):
        size = a.std() * b.std()
        return abs(np.mean((a - a.mean()) * (b - b.mean()))) / size if size > 0 else 0.0

    change = np.diff(y[:cut])           # change[t] is y[t + 1] - y[t]
    for name in (n for n, kind in kinds.items() if kind == "numeric"):
        values = features[name].to_numpy(dtype=float)[:cut]
        values = np.where(np.isfinite(values), values, np.nanmedian(values)
                          if np.isfinite(values).any() else 0.0)
        steps = range(1, plan.steps + 1)
        for score in ([follows(np.diff(values[:cut - h]), change[h:]) for h in steps],
                      [follows(values[:cut - h], change[h - 1:]) for h in steps]):
            closest = int(np.argmax(score)) + 1
            if name not in wanted.setdefault(closest, []):
                wanted[closest].append(name)
    return wanted


def _own_past(y, plan, step, wanted, shares=False):
    """What the target's own past says of `wanted`, its value or a change of it `step` rows
    ahead: a straight line on its level, its latest changes and last season's, fitted on the
    training rows that have them all; with `shares`, on changes as shares of the value they
    start from. The guess errs on the side of the past, so an honest column that only repeats
    it is not taken for a leak. The first rows, before every fold's validation, have no such
    past and are given no error."""
    rows = np.arange(plan.cut - step)

    def change(to, start):
        """From the value at `start` to that at `to`; of no meaning before the series begins."""
        a, b = y[np.maximum(start, 0)], y[np.maximum(to, 0)]
        return b / a - 1.0 if shares else b - a

    known, begins = [np.ones(len(rows)), y[rows] - y[:plan.cut].mean()], 1
    if plan.season > 1:
        same_time = rows + step - plan.season * -(-step // plan.season)
        known += [change(same_time, same_time - 1), change(same_time, same_time - step)]
        begins = int(np.argmax(same_time >= step))
    # Two rows for each number fitted, at least.
    n_lags = max(1, min(plan.n_lags, (len(rows) - max(begins, plan.n_lags)) // 2 - len(known)))
    known += [change(rows - k, rows - k - 1) for k in range(n_lags)]
    whole = rows >= max(begins, n_lags)
    table = np.column_stack(known)
    size = np.abs(table[whole]).max(axis=0)
    table = table / np.where(size > 0, size, 1.0)
    fitted = table @ np.linalg.lstsq(table[whole], wanted[whole], rcond=None)[0]
    return np.where(whole, fitted, wanted)


def _screen(features, kinds, missing, y, plan, seed):
    """`{column: (rule, step, skill, warn, of)}` for the columns that give away what comes later.

    Each column, as it stands on the origin's row, is read by the leak screen of `profile()`
    against the target of a later row, its change from the origin's row to that one, and its
    change of that one row; where the target is above zero throughout, against both changes as
    shares of the value they start from as well. Each stands beside what the target's own past
    says of it. The models are given the latest value, so a column of the next change is as
    good to them as one of the next value (D100).
    """
    found = {}
    if not kinds:
        return found
    cut = plan.cut
    for step, names in sorted(_screen_steps(features, kinds, y, plan).items()):
        rows = np.arange(cut - step)
        later, latest, before_it = y[step:cut], y[:cut - step], y[step - 1:cut - 1]
        guesses = [latest.copy(), _own_past(y, plan, step, later)]
        if plan.season > 1:
            back = plan.season * -(-step // plan.season) - step
            guesses.append(np.where(rows >= back, y[np.maximum(rows - back, 0)], latest))
        starts = [latest] if step == 1 else [latest, before_it]
        changes = [(later - start, False) for start in starts]
        if y[:cut].min() > 0:
            changes += [(later / start - 1.0, True) for start in starts]
        folds = [{"training": np.arange(end - step), "validation": np.arange(end - step, len(rows))}
                 for end in plan.screen_ends]
        judged = np.arange(plan.screen_ends[0] - step, len(rows))
        level = min(guesses, key=lambda guess: float(np.mean((guess - later)[judged] ** 2)))
        table = features[names].iloc[rows].reset_index(drop=True)
        readings = [("value", later, level)] + [
            ("change", change, _own_past(y, plan, step, change, shares))
            for change, shares in changes]
        for of, target, previous in readings:
            if not np.all(np.isfinite(target)) or np.ptp(target) == 0:
                continue
            records = leakage.screen(table, {n: kinds[n] for n in names},
                                     {n: missing[n][rows] for n in names}, target, rows, folds,
                                     [True] * len(folds), models.REGRESSION, seed, 2,
                                     previous=previous)
            for record in records:
                skill = record["skill"]
                hit = (record["leak_rule"], step, skill,
                       record["warn"] or record["order_share"] is not None, of)
                before = found.get(record["name"])
                if (hit[0] or hit[3]) and (before is None or (hit[0] is not None, skill or 0.0)
                                           > (before[0] is not None, before[2] or 0.0)):
                    found[record["name"]] = hit
    return found


def _apply_screen(roles, kinds, hits, caller_roles, warnings):
    """Exclude the columns that give the future away, unless the caller keeps them."""
    for name in list(kinds):
        found = [(series, hit) for series, hits_of in hits for col, hit in hits_of.items()
                 if col == name]
        if not found:
            continue
        leaks = [f for f in found if f[1][0] is not None]
        series, (rule, step, skill, _, of) = max(leaks or found, key=lambda f: f[1][2] or 0.0)
        at = roles.index[roles["name"] == name]
        said = f"skill {skill:.3f} {step} step(s) ahead{_of(series)}"
        what = "later values" if of == "value" else "later changes"
        if leaks:
            roles.loc[at, "leak_rule"] = rule
            if caller_roles.get(name) == "feature":
                warnings.append(_warning(
                    "leak_screen_overridden",
                    f"{name!r} on its own predicts {what} of the target ({said}) and "
                    "would be excluded as a suspected leak; it is kept because roles names it "
                    "a feature. Check that it was known on the date of its row.", column=name))
                continue
            roles.loc[at, "role"] = "excluded"
            roles.loc[at, "reason"] = "suspected_leak"
            del kinds[name]
            warnings.append(_warning(
                "suspected_leak",
                f"{name!r} is excluded as a suspected leak: on its own it predicts {what} "
                f"of the target ({said}) on the training rows. Check whether it was "
                "known on the date of its row.", column=name))
        else:
            warnings.append(_warning(
                "strong_single_column",
                f"{name!r} on its own follows {what} of the target closely ({said}) on "
                "the training rows. It is kept; check that it was known on the date of its "
                "row.", column=name))


def _verdict(family, skill, interval):
    if family == engine.SIMPLE or skill is None or skill <= 0:
        return "no"
    return "yes" if interval is not None and interval[0] > 0 else "unclear"


def _next_times(name, spacing, steps, form, time_col, warnings):
    """When the steps ahead fall, as the output writes it: None for each where it is not known."""
    if spacing["next"] is None:
        if spacing["regular"]:
            warnings.append(_warning(
                "no_dates_ahead", f"The rows{_of(name)} are {spacing['unit']} but follow no day "
                "of the month that can be carried on, so the forecast has no dates.",
                column=time_col, series=name))
        return [None] * steps
    try:
        return [stamp(moment, form) for moment in spacing["next"](steps)]
    except OUT_OF_RANGE:
        warnings.append(_warning(
            "no_dates_ahead", f"The next times{_of(name)} are past the last one a timestamp can "
            "hold, so the forecast has no dates.", column=time_col, series=name))
        return [None] * steps


def _columns_decide(name, configs, records, chosen, kinds, warnings):
    """A question where the choice rests on the other columns far more than on the past: a
    column that holds part of what comes later passes the leak screen (D100)."""
    if configs[chosen]["inputs"] != engine.PAST_AND_COLUMNS:
        return
    alone = [r["cv_skill"] for c, r in zip(configs, records)
             if c["inputs"] == engine.PAST and r["cv_skill"] is not None]
    reached = records[chosen]["cv_skill"]
    if reached is None or not alone or reached - max(alone) < COLUMNS_DECIDE:
        return
    names = [repr(column) for column in kinds]
    listed = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    warnings.append(_warning(
        "columns_decide", f"With the other columns the skill over the selection folds"
        f"{_of(name)} is {reached:.3f}; without them it is {max(alone):.3f} at best. The "
        f"forecast rests on {listed}: check that each was known on the date of its row. A "
        "centred average, or a sign of what comes next, looks like this.", series=name))


def _forecast_series(name, y, rows, local, form, spacing, plan, decided_by, columns, kinds,
                     families, asked, seed, n_jobs, max_iter, warnings):
    """Choose, judge once on the holdout, refit on every row and predict. Returns the
    record of `series`, the lines of the backtest and those of `how_far.csv` (or None)."""
    configs = engine.configurations(families, plan.season, bool(kinds), max_iter, asked)
    runner = engine.Forecaster(y, plan, columns, kinds, seed, n_jobs, max_iter)
    origins, steps = plan.holdout_origins, plan.all_steps
    actual = engine.truth(y, origins, steps)
    guesses = engine.simple_guesses(y, origins, steps, plan.cut, plan.season)
    guess_mse = {key: engine.mean_squares(guess, actual) for key, guess in guesses.items()}
    engine._finite_guesses(guess_mse, "holdout")

    records = engine.choose(runner, configs)
    chosen = predicted = None
    for index in engine.ranking(records):
        try:
            predicted = runner.predict(configs[index], plan.cut, origins, steps)
        except Exception as exc:
            records[index].update(status="failed", error=f"{type(exc).__name__}: {exc}")
            continue
        chosen = index
        break
    if chosen is None:
        raise errors.AllModelsFailedError(f"Every model failed{_of(name)}.")
    records[chosen]["chosen"] = True
    _columns_decide(name, configs, records, chosen, kinds, warnings)
    for record in records:
        if record["status"] == "failed":
            warnings.append(_warning("model_failed", f"Configuration {record['config']}"
                                     f"{_of(name)} failed: {record['error']}", series=name))

    model_mse = engine.mean_squares(predicted, actual)
    if not np.all(np.isfinite(model_mse)):
        raise errors.NonFiniteScoreError(
            f"The squared error of {configs[chosen]['config']} on the holdout{_of(name)} is not "
            "finite. Likely cause: target values too large for squared error.")
    exact = engine.exact_below(y, plan.cut)
    skills, best = engine.step_skills(model_mse, guess_mse, exact)
    skill = engine.mean_skill(skills)
    simple = np.stack([guesses[g][:, k] for k, g in enumerate(best)], axis=1)
    interval, reason = engine.skill_interval((predicted - actual) ** 2, (simple - actual) ** 2,
                                             plan.steps, seed, exact)
    if skill is None:
        interval, reason = None, "No interval: skill has no value."
        warnings.append(_warning(
            "skill_undefined", f"Skill{_of(name)} has no value: a simple guess is exact on the "
            "holdout at every step.", series=name))
    if interval is None:
        warnings.append(_warning("no_interval", reason, series=name))

    # The forecast itself: the chosen configuration fitted again on every row.
    last = np.array([plan.n_rows - 1])
    try:
        ahead = runner.predict(configs[chosen], plan.n_rows, last, steps)[0]
    except Exception as exc:
        ahead = runner.predict(configs[chosen], plan.cut, last, steps)[0]
        warnings.append(_warning(
            "refit_failed", f"{configs[chosen]['config']}{_of(name)} could not be fitted again "
            f"on every row ({type(exc).__name__}); the forecast uses the fit on the training "
            "rows.", series=name))
    low, high = engine.error_range(actual - predicted, steps)
    guesses_ahead = engine.simple_guesses(y, last, steps, plan.n_rows, plan.season)

    if configs[chosen]["family"] == engine.SIMPLE:
        warnings.append(_warning(
            "simple_guess_used", f"No model did better than a simple guess{_of(name)} in the "
            f"selection folds, so the forecast is the simple guess "
            f"{configs[chosen]['config']}.", series=name))
    if skill is not None and skill <= 0 and (skill < 0 or configs[chosen]["family"]
                                             != engine.SIMPLE):
        warnings.append(_warning(
            "no_better_than_simple", f"{configs[chosen]['config']}{_of(name)} did no better on "
            f"the holdout than the best simple guess ({', '.join(sorted(set(best)))}); do not "
            "rely on the forecast.", series=name))
    known = [(s, h) for s, h in zip(skills, steps) if s is not None]
    if known and max(known)[0] >= NEAR_PERFECT:
        top, where = max(known, key=lambda pair: (pair[0], -pair[1]))
        warnings.append(_warning(
            "near_perfect_headline", f"Skill{_of(name)} is {top:.3f} {where} step(s) ahead. Values ahead of time are "
            "rarely known this well: check that the target does not follow a fixed rule, and that "
            "every column was known on the date of its row.", series=name))
    capped = [r["config"] for r in records if r["config"] in runner.reached_cap]
    if capped:
        where = pipeline.cap_words([c for c in capped if not c.startswith("svm-")],
                                   any(c.startswith("svm-") for c in capped), max_iter)
        warnings.append(_warning(
            "not_converged", f"{', '.join(capped)}{_of(name)}: at least one fit stopped without "
            f"converging, {where}; its result is used as it is.", series=name))
    drawn = pipeline.rows_drawn_warning(runner.drew_rows)
    if drawn is not None:
        warnings.append(_warning(drawn["code"], drawn["message"], series=name))

    def at(position):
        return stamp(local[position], form)

    record = {
        "name": name, "n_rows": plan.n_rows, "training_rows": plan.cut,
        "holdout_rows": plan.n_rows - plan.cut, "n_origins": len(origins),
        "first_time": at(0), "train_end": at(plan.cut - 1),
        "holdout_start": at(plan.cut), "last_time": at(plan.n_rows - 1),
        "last_value": float(y[-1]), "spacing": spacing["unit"], "regular": spacing["regular"],
        "season": plan.season, "season_decided_by": decided_by, "n_past_values": plan.n_lags,
        "headline": {
            "skill": skill, "skill_low": interval[0] if interval else None,
            "skill_high": interval[1] if interval else None, "interval_level": 0.95,
            "interval_reason": reason, "model": configs[chosen]["config"],
            "family": configs[chosen]["family"], "inputs": configs[chosen]["inputs"],
            "beats_simple_guess": _verdict(configs[chosen]["family"], skill, interval),
        },
        "steps": [{
            "step": h, "skill": skills[k], "rmse": float(np.sqrt(model_mse[k])),
            "mae": float(np.mean(np.abs(predicted[:, k] - actual[:, k]))),
            "simple_guess": best[k], "simple_rmse": float(np.sqrt(guess_mse[best[k]][k])),
            "simple_rmses": {g: float(np.sqrt(v[k])) for g, v in guess_mse.items()},
        } for k, h in enumerate(steps)],
        "forecast": [{
            "step": h, "time": spacing["times"][k],
            "forecast": float(ahead[k]), "low": float(ahead[k] + low[k]),
            "high": float(ahead[k] + high[k]), "simple": float(guesses_ahead[best[k]][0, k]),
        } for k, h in enumerate(steps)],
        "range_level": engine.RANGE_LEVEL,
        "cv": {"fold_training_rows": list(plan.fold_ends), "steps_scored": list(plan.fold_steps)},
        "models": records,
    }
    n, count = len(origins), plan.steps
    targets = (origins[:, None] + np.arange(1, count + 1)[None, :]).reshape(-1)
    times = np.array([at(p) for p in range(plan.cut, plan.n_rows)], dtype=object)
    backtest = pd.DataFrame({
        "series": pd.Series([name] * (n * count), dtype=object),
        "origin_row": np.repeat(rows[origins], count), "step": np.tile(steps, n),
        "row": rows[targets], "time": times[targets - plan.cut],
        "y_true": actual.reshape(-1), "y_pred": predicted.reshape(-1),
        "y_simple": simple.reshape(-1)}, columns=BACKTEST_KEYS)
    record["how_far"], far = None, None
    walks = {c["config"]: runner.walk(c) for c, r in zip(configs, records)
             if r["family"] == "predalpha" and r["status"] == "fitted"}
    if walks:
        # With several settings, those whose sizes came closest before the holdout.
        said_by = moves.closest_in_size(walks, plan.fold_ends[0], plan.cut)
        record["how_far"], far = moves.how_far(
            walks[said_by], plan, rows, at, spacing["times"][0], name, seed,
            engine.skill_interval, _verdict, config=said_by)
        if far is None:
            warnings.append(_warning(
                "how_far_not_measured", f"PredAlpha said nothing of some held-out rows"
                f"{_of(name)}, so how far is not measured there.", series=name))
    return record, backtest, far


def _refuse_text(values, target):
    """Stop on a target of text, and say which value is no number."""
    if not (pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values)):
        return
    read = pd.to_numeric(values.astype(str).str.strip(), errors="coerce")
    wrong = values[read.isna()]
    if len(wrong):
        raise errors.TaskUnsupportedError(
            f"A forecast needs a column of numbers, and {target!r} holds text: {len(wrong)} of "
            f"{len(values)} values are not plain numbers, the first {str(wrong.iloc[0])[:40]!r}. "
            "Take out currency signs, thousands commas, units and words, or choose another "
            "column.")


def _run(data, target, time_col, steps, season, group_arg, caller_roles, families, defaults,
         max_iter, folds, asked, seed, n_jobs):
    loaded, info = load_table(data)
    dtypes = {name: str(loaded[name].dtype) for name in loaded.columns}
    frame = read_number_columns(loaded)
    warnings = [_warning(w["code"], w["message"], column=w["column"]) for w in info["warnings"]]
    group_col = group_arg if isinstance(group_arg, str) else None
    if isinstance(data, pd.DataFrame) and time_col not in frame.columns and (
            time_col in data.index.names or isinstance(data.index, pd.DatetimeIndex)):
        raise errors.ColumnNotFoundError(
            f"No column named {time_col!r}. The times seem to be the table's index: pass "
            "data.reset_index(), and the name its column then has.")
    counts = usable_rows(frame, target, time_col)
    usable = counts["usable"]
    if group_col is not None and group_col not in frame.columns:
        raise errors.ColumnNotFoundError(
            f"No column named {group_col!r}. The columns are: "
            f"{', '.join(repr(str(c)) for c in frame.columns)}.")
    check_roles_found(frame, caller_roles)
    if len(usable) < engine.MIN_ROWS:
        raise errors.TooFewRowsError(
            f"{len(usable)} usable rows (with a target and a time value); a series needs at "
            f"least {engine.MIN_ROWS}.")
    keys, form, local, zone, to_local = read_clock(frame[time_col], usable)
    if keys.dtype == np.uint64 and len(keys) and keys.max() > np.iinfo(np.int64).max:
        raise errors.TimeColumnError(
            f"time column: {time_col!r} holds whole numbers above 2**63, which are not read as "
            "a time.")
    unread = np.isnat(keys) if np.issubdtype(keys.dtype, np.datetime64) else np.isnan(keys)
    if unread.any():
        raise errors.TimeColumnError(
            f"time column: {int(unread.sum())} value(s) of {time_col!r} could not be read as "
            "a time.")
    _refuse_text(frame[target].iloc[usable], target)
    task = decide_task(frame[target], "regression", rows=usable)
    target_values = read_target_values(frame[target]).reset_index(drop=True)
    y_usable = pipeline.encode_target(target_values.iloc[usable].to_numpy(), task)

    roles, overridden, refused = assign_roles(frame, target, time_col, dtypes, group_col,
                                              caller_roles)
    if refused:
        raise refusal_error(refused)
    warnings += [_warning(w["code"], w["message"], column=w["column"])
                 for w in pipeline._column_warnings(roles, time_col, overridden)]
    features, kinds, missing = pipeline.build_features(frame, roles)
    if counts["dropped_missing_target"]:
        warnings.append(_warning(
            "rows_without_target", f"{counts['dropped_missing_target']} row(s) have no value of "
            f"{target!r} and were left out; the rows on either side count as neighbours.",
            column=target))

    no_zone = (form != "numeric" and zone is None
               and bool((local != local.astype("datetime64[D]")).any()))
    parts, dropped_cap = [], 0
    for name, positions in _table_series(frame, loaded, usable, keys, group_col, time_col,
                                         no_zone):
        if len(positions) > MAX_SERIES_ROWS:
            left_out = len(positions) - MAX_SERIES_ROWS
            dropped_cap += left_out
            positions = positions[left_out:]
            warnings.append(_warning(
                "older_rows_left_out", f"The latest {MAX_SERIES_ROWS} rows{_of(name)} were "
                f"used; {left_out} older row(s) were left out.", series=name))
        n = len(positions)
        if n < engine.MIN_ROWS:
            raise errors.TooFewRowsError(
                f"{n} usable rows{_of(name)}; a series needs at least {engine.MIN_ROWS}.")
        if steps > engine.most_steps(n):
            raise errors.StepsTooLargeError(
                f"{n} rows{_of(name)} are too few to judge a forecast {steps} steps ahead; the "
                f"most for this series is {engine.most_steps(n)}.")
        y = y_usable[positions]
        if np.all(y == y[0]):
            raise errors.TargetConstantError(
                f"The target{_of(name)} has one value throughout; there is nothing to predict.")
        spacing = read_spacing(keys[positions], form, local[positions], to_local)
        used, decided_by, note = _season(season, spacing, n, steps, name)
        if note is not None:
            warnings.append(note)
        if not spacing["regular"]:
            warnings.append(_warning(
                "uneven_spacing", f"The rows{_of(name)} are not evenly spaced in time, so a "
                "step is the next row, whenever that is, and the forecast has no dates.",
                column=time_col, series=name))
        elif spacing["n_uneven"]:
            warnings.append(_warning(
                "uneven_spacing", f"The rows{_of(name)} are {spacing['unit']}, but for "
                f"{spacing['n_uneven']} gap(s) in the dates; the rows on either side of a gap "
                "count as neighbours.", column=time_col, series=name))
        spacing["times"] = _next_times(name, spacing, steps, form, time_col, warnings)
        rows = usable[positions]
        plan = engine.make_plan(n, steps, used, folds)
        if folds != engine.N_FOLDS and len(plan.fold_ends) < folds:
            warnings.append(_warning(
                "fewer_folds", f"{n} rows{_of(name)} have room for {len(plan.fold_ends)} "
                f"selection fold(s), not the {folds} asked for.", series=name))
        parts.append({"name": name, "y": y, "rows": rows, "local": local[positions],
                      "spacing": spacing, "plan": plan,
                      "decided_by": decided_by,
                      "features": features.iloc[rows].reset_index(drop=True)})

    hits = [(p["name"], _screen(p["features"], kinds, {c: missing[c][p["rows"]] for c in kinds},
                                p["y"], p["plan"], seed)) for p in parts]
    _apply_screen(roles, kinds, hits, caller_roles, warnings)
    check_feature_names(kinds, {
        name: sorted(set(features[name].iloc[usable]))
        for name, kind in kinds.items() if kind == "categorical"})
    if defaults and set(DEFAULT_FAMILIES) - set(families):
        left = [f for f in DEFAULT_FAMILIES if f not in families]
        warnings.append(_warning(
            "default_family_left_out", f"models leaves out {', '.join(left)}, of the default "
            f"families ({', '.join(DEFAULT_FAMILIES)}). A low skill says less when fewer kinds "
            "of model were tried."))

    records, backtests, fars = [], [], []
    for part in parts:
        threads = n_jobs if len(part["y"]) >= THREADS_FROM_ROWS else 1
        with threadpool_limits(limits={"openmp": threads}):
            record, backtest, far = _forecast_series(
                part["name"], part["y"], part["rows"], part["local"], form, part["spacing"],
                part["plan"], part["decided_by"], part["features"][list(kinds)], kinds,
                families, asked, seed, threads, max_iter, warnings)
        records.append(record)
        backtests.append(backtest)
        fars.append(far)

    known = [r["headline"]["skill"] for r in records if r["headline"]["skill"] is not None]
    rows = dict(zip(ROWS_ITEMS, (
        len(frame), counts["dropped_missing_target"], counts["dropped_missing_time"],
        dropped_cap, sum(r["training_rows"] for r in records),
        sum(r["holdout_rows"] for r in records))))
    if sum(rows.values()) != 2 * rows["loaded"]:
        raise RuntimeError(f"row accounting does not add up: {rows}")
    document = {
        "meta": {**pipeline._meta("full", seed), "kind": "forecast"},
        "input": {
            "source": info["source"], "kind": info["kind"], "target": target,
            "time_col": time_col, "time_zone": zone, "steps": int(steps),
            "season": season if season is None or season is False else int(season),
            "group_col": group_arg, "roles": roles_in_column_order(frame, caller_roles),
            "models": list(families), "max_iter": int(max_iter), "folds": folds,
            "params": catalogue.plain_values(asked), "n_rows": len(frame),
            "n_columns": int(frame.shape[1]),
        },
        "rows": [{"item": item, "count": rows[item]} for item in ROWS_ITEMS],
        "columns": [{key: record[key] for key in FORECAST_COLUMN_KEYS}
                    for record in pipeline._column_records(roles)],
        "headline": {
            "metric": "skill_over_simple_guess",
            "skill": float(np.mean(known)) if known else None,
            "n_series": len(records),
            "n_beats_simple_guess": sum(r["headline"]["beats_simple_guess"] == "yes"
                                        for r in records),
        },
        "series": records,
        "warnings": warnings,
        "limitations": list(FORECAST_LIMITATIONS),
    }
    del document["meta"]["profile"]
    if "sarima" in families:
        import statsmodels

        document["meta"]["versions"]["statsmodels"] = statsmodels.__version__
    if "predalpha" in families:
        import predalpha

        document["meta"]["versions"]["predalpha"] = predalpha.__version__
    fars = [far for far in fars if far is not None]
    return (document, pd.concat(backtests, ignore_index=True),
            pd.concat(fars, ignore_index=True) if fars else None)


def _load_libraries(families):
    """Load what the run computes with, before its threads are limited (D97)."""
    pipeline.load_libraries()
    if "sarima" in families:
        sarima.load()
    if "predalpha" in families:
        moves.load()


def run(data, target, time_col, steps=1, season=None, group_col=None, roles=None,
        models_arg=None, max_iter=models.DEFAULT_MAX_ITER, seed=0, out_dir=None, n_jobs=-1,
        folds=engine.N_FOLDS, params=None):
    """`forecast()` itself: see spec 13."""
    check_arguments(data, target, time_col, steps, season, group_col, roles, models_arg,
                    max_iter, seed, out_dir, n_jobs, folds)
    caller_roles = check_roles(roles, target, time_col, group_col)
    families = check_models(models_arg)
    asked = check_params(params, families)
    jobs = pipeline.resolve_n_jobs(n_jobs)
    started = time.perf_counter()
    _load_libraries(families)
    with threadpool_limits(limits={"blas": 1, "openmp": jobs}), \
            np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        document, backtest, far = _run(data, target, time_col, int(steps), season, group_col,
                                  caller_roles, families,
                                  models_arg is not None, int(max_iter), int(folds), asked,
                                  int(seed), jobs)
    document["meta"]["n_jobs"] = jobs
    document["meta"]["timing"] = {"seconds": round(time.perf_counter() - started, 3)}
    result = ForecastResult(document, backtest, far)
    if out_dir is not None:
        result.write(os.fspath(out_dir))
    return result


__all__ = ["run", "check_arguments", "check_models", "FAMILIES", "DEFAULT_FAMILIES",
           "MAX_STEPS", "MAX_SERIES"]
