"""The run of `profile()` (spec 3): load, count, decide, split, select, score once.

Every fitted step sees training rows only. Selection uses cross-validation
scores; the headline uses the one holdout score of the chosen configuration,
refitted on the training rows alone.
"""
import hashlib
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from predictable_professor import errors, extensions, leakage, metrics, models, uncertainty
from predictable_professor import params as catalogue
from predictable_professor.columns import (assign_roles, check_roles, check_roles_found,
                                           feature_numbers, numeric_values, parse_numbers,
                                           read_entities, refusal_error, roles_in_column_order,
                                           stripped_text, type_family)
from predictable_professor.load import load_table, read_number_columns, usable_rows
from predictable_professor.preprocess import MISSING_LEVEL, Preprocessor, check_feature_names
from predictable_professor.result import (GROUPED_CAVEAT, LIMITATIONS, RANDOM_CAVEAT, ROWS_ITEMS,
                                          ProfileResult)
from predictable_professor.split import (MAX_SEED, N_FOLDS, far_above_quarter, large_units, read_time,
                                         split_random, split_time, units_of)
from predictable_professor.task import TASKS, class_codes, class_value, decide_task, read_target_values

PROFILES = ("full", "fast")
DUPLICATES = ("error", "keep", "group")
COPIES_MIN_ROWS = 10
COPIES_MAX_SHARE = 0.01
MIN_USABLE_ROWS = 100
MIN_CLASS_ROWS = 10
ROW_CAP = 2000
SMALL_HOLDOUT = 50
FOLDS = (2, 20)              # the fewest and the most selection folds a caller may ask for
SELECTION_FLOOR = 50
PANEL_AUTOCORRELATION = 0.5

# Independent generator streams drawn from the one seed. The split itself is
# `split_random(n, classes, seed)`, so that `stages` and `profile()` agree.
_ROW_CAP_STREAM = 1


def _stream(seed, purpose):
    return np.random.default_rng(np.random.SeedSequence([int(seed), purpose]))


# ------------------------------------------------------------ arguments

def _is_whole(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def check_arguments(data, target, task, time_col, gap, profile, seed, out_dir, n_jobs,
                    duplicates="error", group_col=None, roles=None, models_arg=None,
                    max_iter=models.DEFAULT_MAX_ITER, folds=N_FOLDS):
    """Raise `InputError` for any argument value outside spec 2.1, before loading.
    `params` is read by `check_params`, once the families are known."""
    if not isinstance(data, (pd.DataFrame, str, os.PathLike)):
        raise errors.InputError(
            f"data must be a pandas DataFrame or the path of a CSV file; "
            f"got {type(data).__name__}.")
    if not isinstance(target, str):
        raise errors.InputError(f"target must be a column name (text); got {target!r}.")
    if task not in TASKS:
        raise errors.InputError(f"task must be one of {', '.join(TASKS)}; got {task!r}.")
    if time_col is not None and time_col is not False and not isinstance(time_col, str):
        raise errors.InputError(
            f"time_col must be a column name, None or False; got {time_col!r}.")
    if not _is_whole(gap) or gap < 0:
        raise errors.InputError(f"gap must be a whole number, at least 0; got {gap!r}.")
    if gap > 0 and not isinstance(time_col, str):
        raise errors.InputError(
            f"gap={gap} needs a time column; pass time_col, or leave gap at 0.")
    if isinstance(time_col, str) and time_col == target:
        raise errors.InputError("time_col and target name the same column; name two columns.")
    if profile not in PROFILES:
        raise errors.InputError(f"profile must be 'full' or 'fast'; got {profile!r}.")
    if not _is_whole(seed) or not 0 <= seed <= MAX_SEED:
        raise errors.InputError(
            f"seed must be a whole number from 0 to {MAX_SEED}; got {seed!r}.")
    if out_dir is not None and not isinstance(out_dir, (str, os.PathLike)):
        raise errors.InputError(f"out_dir must be a folder path or None; got {out_dir!r}.")
    if not _is_whole(n_jobs) or not (n_jobs == -1 or n_jobs >= 1):
        raise errors.InputError(
            f"n_jobs must be -1 (every core) or a positive whole number; got {n_jobs!r}.")
    if not isinstance(duplicates, str) or duplicates not in DUPLICATES:
        raise errors.InputError(
            f"duplicates must be 'error', 'keep' or 'group'; got {duplicates!r}.")
    if group_col is not None and group_col is not False and not isinstance(group_col, str):
        raise errors.InputError(
            f"group_col must be a column name, None or False; got {group_col!r}.")
    if isinstance(group_col, str) and group_col == target:
        raise errors.InputError("group_col and target name the same column; name two columns.")
    if isinstance(group_col, str) and isinstance(time_col, str) and group_col == time_col:
        raise errors.InputError(
            "group_col and time_col name the same column; name two columns.")
    check_roles(roles, target, time_col, group_col)
    models.check_models(models_arg, profile)
    models.check_max_iter(max_iter)
    check_folds(folds)
    if out_dir is not None:
        _check_out_dir(os.fspath(out_dir))


def check_folds(folds):
    """`folds` as an int, or `InputError`: a whole number from 2 to 20, not a bool."""
    if not _is_whole(folds) or not FOLDS[0] <= folds <= FOLDS[1]:
        raise errors.InputError(
            f"folds must be a whole number from {FOLDS[0]} to {FOLDS[1]}; got "
            f"{catalogue.quoted(folds)}.")
    return int(folds)


def check_params(params, names, profile, task):
    """`params` read for each task the run may have (`params.check`)."""
    tasks = ((task,) if task != "auto" else (models.CLASSIFICATION, models.REGRESSION))
    return catalogue.check(params, names or models.DEFAULT_FAMILIES[profile], tasks)


def _check_out_dir(path):
    """The path, or the nearest folder above it that exists, must be a folder."""
    probe = os.path.abspath(path)
    while not os.path.lexists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            return
        probe = parent
    if not os.path.isdir(probe):
        raise errors.InputError(
            f"out_dir {path!r} cannot be used: {probe!r} exists and is not a folder.")


def _date_columns(roles):
    """The columns excluded as dates, in file order."""
    return [r["name"] for r in roles.to_dict(orient="records") if r["reason"] == "datetime"]


ENTITIES_WAYS_ON = (
    "Pass the column that names the entity each row belongs to (a customer, a patient, "
    "a device, one series of a panel) as group_col (--group-col COLUMN), so that the "
    "rows of one entity are kept together; or pass group_col=False (--no-entities) to "
    "state that no rows belong together.")


def _time_order_message(dates, entities_unsaid, kept_dates=()):
    """Step 5: what the caller must still say, when time order was not said.
    `kept_dates` are the date columns among `dates` that roles makes features."""
    message = (
        "Nothing was said about time order. Pass the time column as time_col "
        "(--time-col COLUMN) for a time-ordered split, or pass time_col=False "
        "(--no-time-order) to state that the order of the rows in time does not matter.")
    if dates:
        others = [name for name in dates if name not in kept_dates]
        if kept_dates and not others:
            fate = " (roles names them as features)"
        elif kept_dates:
            fate = ("; " + ", ".join(repr(name) for name in others) + " would be excluded, "
                    "and " + ", ".join(repr(name) for name in kept_dates)
                    + " are features because roles names them")
        else:
            fate = " and would be excluded"
        message += (
            " The column(s) " + ", ".join(repr(name) for name in dates) + " hold dates"
            + fate + "; a table that holds dates is often ordered in time, "
            "and a random split of it can report as predictable what is not.")
    if entities_unsaid:
        message += " Nothing was said about entities either. " + ENTITIES_WAYS_ON
    return message


def _entities_message(time_col, usable_keys):
    """Step 5: the message of `entities_undeclared`, with time order stated."""
    message = "Nothing was said about entities. " + ENTITIES_WAYS_ON
    if usable_keys is not None:
        n_stamps = len(np.unique(usable_keys))
        if n_stamps < len(usable_keys):
            message += (
                f" The timestamps of {time_col!r} repeat: the {len(usable_keys)} usable "
                f"rows hold {n_stamps} distinct timestamps, as several series in one "
                "table do.")
    return message


def _excluded_text(roles):
    """Each excluded column with its reason, as `columns[].reason` spells it."""
    return "; ".join(f"{r['name']} ({r['reason']})"
                     for r in roles.to_dict(orient="records") if r["role"] == "excluded")


def resolve_n_jobs(n_jobs):
    return int(os.cpu_count() or 1) if n_jobs == -1 else int(n_jobs)


# ------------------------------------------------------------ helpers

def _warning(code, column, message):
    return {"code": code, "column": column, "message": message}


def _large_unit_warnings(units, n_rows, classes, holdout):
    """Step 7 (D66): one warning for each unit of a quarter or more of the rows it is
    drawn among, saying whether it is kept in training or is the holdout."""
    found = []
    for record in large_units(units, n_rows, classes, holdout):
        share = 100.0 * record["rows"] / record["among"]
        stated = (f"One unit holds {record['rows']} of the {record['among']} rows it is drawn "
                  f"among ({share:.1f}%), a quarter or more of them.")
        if record["held"]:
            found.append(_warning(
                "large_group_is_holdout", None,
                stated + " The units smaller than a quarter do not together hold a quarter, "
                "so this one unit is the holdout: the headline rests on it alone."))
        else:
            found.append(_warning(
                "large_group_kept_in_training", None,
                stated + " It is kept among the training rows and the holdout is made of "
                "smaller units: the headline does not test it."))
    return found


def _large_time_holdout_warnings(keys, split):
    """Step 7 (D77): the statement that whole timestamps made the holdout half or more."""
    found = far_above_quarter(keys, split)
    if found is None:
        return []
    n_holdout, n_split, n_earliest = found
    return [_warning(
        "holdout_far_above_quarter", None,
        f"The holdout holds {n_holdout} of the {n_split} rows split "
        f"({n_holdout / n_split:.1%}): it is made of whole timestamps, and the earliest "
        f"of them holds {n_earliest} rows. The models were fitted on the rows before it "
        "and the headline is measured on it: fewer rows were learned from than the "
        "split usually leaves.")]


def _column_warnings(roles, time_col, overridden=None):
    """The warnings of step 5, one per column, in column order. `overridden` maps each
    column whose role the caller's override changed to the reason the rules gave."""
    overridden = overridden or {}
    found = []
    for record in roles.to_dict(orient="records"):
        name = record["name"]
        if name in overridden:
            found.append(_warning(
                "role_overridden", name,
                f"{name!r} would be excluded with the reason {overridden[name]}; it is a "
                "feature because roles names it one."))
            if overridden[name] == "datetime" and time_col is None:
                # The tool's doubt about the statement follows its own reading (CP12 11.2).
                found.append(_warning(
                    "date_column_undeclared", name, _kept_date_message(name, None)))
        if record["n_coerced"] > 0:
            found.append(_warning(
                "values_coerced", name,
                f"{record['n_coerced']} text cell(s) of {name!r} did not parse as numbers "
                "and were read as missing."))
        if record["reason"] == "numeric_with_separators":
            found.append(_warning(
                "numeric_with_separators", name,
                f"{name!r} holds numbers written with thousands separators, which are "
                "never parsed; the column is excluded. Parse it and pass a DataFrame "
                "to use it."))
        if record["reason"] == "datetime" and time_col is None:
            found.append(_warning(
                "date_column_undeclared", name,
                f"{name!r} looks like a date and is excluded; the split is random. "
                "Pass it as time_col for a time-ordered split."))
        if record["reason"] == "unsupported_type":
            found.append(_warning(
                "unsupported_type", name,
                f"{name!r} is of a type the tool does not read as numbers or categories "
                f"(dtype {record['dtype']}); the column is excluded."))
        as_feature = record["role"] == "feature" or record["reason"] == "excluded_by_caller"
        if as_feature and record["kind"] == "numeric" and record["n_infinite"] > 0:
            found.append(_warning(
                "infinite_values", name,
                f"{record['n_infinite']} value(s) of {name!r} are infinite or too large for the "
                "tree models (magnitude above 3.4028234663852886e+38) and were read as "
                "missing."))
    return found


def _kept_date_message(name, caveat):
    """`date_column_undeclared` for a date column that roles makes a feature."""
    message = (f"{name!r} looks like a date and is a feature because roles names it one "
               "(time_col=False); the split does not follow it. Pass it as time_col for a "
               "time-ordered split.")
    return message if caveat is None else f"{message} {caveat}"


def _meets_copies_rule(n_copies, n_holdout):
    """Step 8a's rule: more than 1% of the holdout rows, and at least 10 of them."""
    return n_copies >= COPIES_MIN_ROWS and n_copies / n_holdout > COPIES_MAX_SHARE


def bypassed_copies_warning(features, overruled, y_all, training_rows, holdout_rows,
                            n_copies):
    """`copies_rule_bypassed` (CP12 11.1), or None: the holdout rows that have a copy
    once the columns roles forced in against rules 2a, 6a or 8b are left out, when they
    meet the rule of step 8a and the count over every feature does not."""
    forced = [name for name in features.columns if name in overruled]
    others = [name for name in features.columns if name not in overruled]
    n_holdout = len(holdout_rows)
    if not forced or not others or _meets_copies_rule(n_copies, n_holdout):
        return None
    n_hidden = count_holdout_copies(features[others], y_all, training_rows, holdout_rows)
    if not _meets_copies_rule(n_hidden, n_holdout):
        return None
    names = ", ".join(repr(name) for name in forced)
    return _warning(
        "copies_rule_bypassed", None,
        f"{n_hidden} of the {n_holdout} holdout rows ({100.0 * n_hidden / n_holdout:.1f}%) "
        "have a copy among the training rows once the column(s) " + names + ", made "
        "features by roles, are left out: the same value in every other feature and the "
        "same target. Those columns differ from row to row, so the rule for copies of "
        "holdout rows (duplicates) did not see these rows as copies, and the run went "
        "ahead. The headline may in part be the model's recall of rows it has seen. If the "
        "repeated rows are one case written more than once, do not name "
        + names + " as feature(s) in roles, or remove the repeats.")


def _extreme_value_warnings(features, kinds, y_all, target, task_type, split_rows):
    """Step 11: one `extreme_value` for each value far outside all the others of a
    numeric feature that reaches the models, or of a regression target, over the rows
    that are split. No number changes for it."""
    columns = [(name, feature_numbers(features[name].to_numpy())[split_rows])
               for name, kind in kinds.items() if kind == "numeric"]
    if task_type == "regression":
        columns.append((target, np.asarray(y_all, dtype=float)[split_rows]))
    found = []
    for name, values in columns:
        for value, n_rows, nearest in metrics.far_outside(values):
            found.append(_warning(
                "extreme_value", name,
                f"{name!r} holds the value {value!r} in {n_rows} row(s), far outside all its "
                f"other values (the nearest is {nearest!r}). It is used as it is in every fit "
                "and every score; if it stands for a missing value, replace it with an empty "
                "cell and run again."))
    return found


def _count_duplicate_rows(frame):
    try:
        return int(frame.duplicated().sum())
    except TypeError:
        as_text = frame.apply(lambda col: col.map(repr))
        return int(as_text.duplicated().sum())


def _feature_values(series, kind):
    """A feature as loaded and typed: floats with NaN, or text with `(missing)`."""
    if kind == "numeric":
        if type_family(series) == "numeric":
            values = numeric_values(series)
        else:
            values = parse_numbers(stripped_text(series))
        return pd.Series(feature_numbers(values), index=series.index, dtype=float)
    text = stripped_text(series)
    return text.where(text.notna(), MISSING_LEVEL).astype(object)


def _comparable_codes(values):
    """Integer codes of one column such that equal codes mean equal values (step 8a).

    Numbers are compared as floats with `-0.0` read as `0.0` and every missing
    cell equal to every other; levels are compared as text.
    """
    values = np.asarray(values)
    if values.dtype.kind == "f":
        values = values + 0.0
    codes, _ = pd.factorize(values, use_na_sentinel=False)
    return np.asarray(codes, dtype=np.int64)


def count_holdout_copies(features, y, training_rows, holdout_rows):
    """Step 8a: the holdout rows with a training row equal in every feature and, unless
    `y` is None, the target."""
    rows = np.concatenate([training_rows, holdout_rows])
    columns = [features[name].to_numpy()[rows] for name in features.columns]
    if y is not None:
        columns.append(np.asarray(y)[rows])
    codes = np.column_stack([_comparable_codes(values) for values in columns])
    _, row_key = np.unique(codes, axis=0, return_inverse=True)
    row_key = row_key.reshape(-1)
    training_keys = row_key[:len(training_rows)]
    holdout_keys = row_key[len(training_rows):]
    return int(np.isin(holdout_keys, training_keys).sum())


def same_feature_sets(features, rows):
    """Step 7 under `duplicates="group"`: `rows` numbered 0.. by the set of rows that
    agree with them in every feature column (step 8a's comparison; the target plays no
    part); and the number of those rows that agree with another of them."""
    columns = [features[name].to_numpy()[rows] for name in features.columns]
    codes = np.column_stack([_comparable_codes(values) for values in columns])
    _, key = np.unique(codes, axis=0, return_inverse=True)
    key = key.reshape(-1)
    sizes = np.bincount(key)
    return key, int((sizes[key] > 1).sum())


def joined_units(first, second):
    """Two rows in one unit when they share a label of `first` or of `second`, directly
    or through other rows; units numbered 0.. by their first row."""
    parent = list(range(len(first)))

    def root(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    for labels in (first, second):
        leader = {}
        for r, label in enumerate(np.asarray(labels).tolist()):
            if label in leader:
                a, b = root(leader[label]), root(r)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                leader[label] = r
    roots = np.array([root(r) for r in range(len(first))], dtype=np.int64)
    _, units = np.unique(roots, return_inverse=True)
    return units.reshape(-1).astype(np.int64)


COPIES_ADVICE = (
    "Pass duplicates='keep' (--duplicates keep) if the repeated rows are different cases "
    "that look alike, as in a table of few-valued columns. Pass duplicates='group' "
    "(--duplicates group) if they are one case recorded more than once: no combination of "
    "feature values is then on both sides of the split. Or remove the repeated rows.")


def _dates_text(roles):
    dates = _date_columns(roles)
    if not dates:
        return ""
    return (
        " The column(s) " + ", ".join(repr(name) for name in dates) + " were excluded "
        "as dates because time_col=False was passed, so rows that differ only in "
        "their date count as copies; if the rows are ordered in time, pass the column "
        "as time_col for a time-ordered split, under which this rule does not apply.")


def _copies_message(n_copies, n_holdout, roles):
    share = 100.0 * n_copies / n_holdout
    message = (
        f"{n_copies} of the {n_holdout} holdout rows ({share:.1f}%) have a copy among the "
        "training rows: the same value in every feature column and the same target. A model "
        "that recalls a row scores on them, so the headline would be inflated.")
    return message + " " + COPIES_ADVICE + _dates_text(roles)


def _alike_after_leak_message(n_alike, n_holdout, roles):
    """Step 8a under `duplicates="group"` once the leak screen has excluded a column."""
    share = 100.0 * n_alike / n_holdout
    leaks = roles.loc[roles["reason"] == "suspected_leak", "name"].tolist()
    names = ", ".join(repr(str(name)) for name in leaks)
    message = (
        f"{n_alike} of the {n_holdout} holdout rows ({share:.1f}%) agree with a training row "
        "in every feature column that is left, whatever their targets. duplicates='group' "
        "kept together the rows that agree in every feature column, but the leak screen "
        f"then excluded the column(s) {names} as suspected leaks, and rows that differed "
        "only in them are now on both sides of the split, so the headline would not "
        "measure what duplicates='group' promises. Remove the column(s) " + names
        + " from the table and run again.")
    return message + " " + COPIES_ADVICE + _dates_text(roles)


def build_features(frame, roles):
    """The feature columns, in file order, typed for preprocessing; and their kinds."""
    feature_records = roles[roles["role"] == "feature"]
    kinds = dict(zip(feature_records["name"], feature_records["kind"]))
    columns = {name: _feature_values(frame[name], kind) for name, kind in kinds.items()}
    features = pd.DataFrame(columns, index=frame.index, columns=list(kinds))
    missing = {name: (features[name].isna() if kinds[name] == "numeric"
                      else frame[name].isna()).to_numpy(dtype=bool)
               for name in kinds}
    return features, kinds, missing


def _class_text(value):
    """A class as a message names it: its value as `task.classes` writes it, quoted."""
    return repr(class_value(value))


def class_floor_message(y_codes, task_info):
    """Step 6's class floor on the encoded target of the rows kept: the message of
    `too_few_rows` when a class has fewer than 10 rows, else None."""
    y_codes = np.asarray(y_codes, dtype=np.int64)
    n_classes = int(task_info["n_distinct"])
    if n_classes == 2:
        n_positive = int(y_codes.sum())
        rarer = min(n_positive, len(y_codes) - n_positive)
        if rarer < MIN_CLASS_ROWS:
            return (f"The rarer class has {rarer} rows; at least {MIN_CLASS_ROWS} of each "
                    "class are needed.")
        return None
    counts = np.bincount(y_codes, minlength=n_classes)
    under = np.flatnonzero(counts < MIN_CLASS_ROWS)
    if not len(under):
        return None
    # The first in class order among the smallest.
    smallest = int(under[np.argmin(counts[under])])
    name = _class_text(task_info["classes"][smallest])
    if len(under) == 1:
        head = f"1 of the {n_classes} classes has"
        those = "that class"
    else:
        head = f"{len(under)} of the {n_classes} classes have"
        those = "those classes"
    return (f"{head} fewer than {MIN_CLASS_ROWS} rows (the smallest, {name}, has "
            f"{int(counts[smallest])}); at least {MIN_CLASS_ROWS} of each class are needed. "
            f"What would run: the table without the rows of {those}, or with them merged "
            "into another class.")


def class_missing_message(y_codes, task_info, side):
    """With three or more classes: the message of `class_missing` when `side` (the
    holdout or the training rows, as `y_codes`) lacks a class, else None."""
    n_classes = int(task_info["n_distinct"])
    counts = np.bincount(np.asarray(y_codes, dtype=np.int64), minlength=n_classes)
    absent = np.flatnonzero(counts == 0)
    if not len(absent):
        return None
    name = _class_text(task_info["classes"][int(absent[0])])
    many = ("1 of the {k} classes is missing there" if len(absent) == 1
            else "{n} of the {k} classes are missing there").format(n=len(absent), k=n_classes)
    holds = "The holdout holds" if side == "holdout" else f"The {side} hold"
    return (f"{holds} no row of the class {name} ({many}); every class must be "
            "on both sides of the split. What would run: the table without the rows of "
            "that class, or with them merged into another class.")


def encode_target(values, task_info):
    """Classification: 0/1 with 1 the positive class (two classes), or codes 0..k-1 in
    the order of the sorted classes (three or more). Regression: floats."""
    if task_info["type"] == "classification":
        if task_info["n_distinct"] > 2:
            return class_codes(values, task_info["classes"])
        positive = task_info["positive_class"]
        return np.array([value == positive for value in values], dtype=np.int64)
    # Step 4 has made sure the target is of integer or float type: nothing to coerce.
    return np.asarray(values, dtype=float)


def _entity_row_cap(usable, units, profile, seed):
    """Step 6 with an entity column: whole entities, file order kept.

    Every entity of a quarter or more of the usable rows is kept; the others are
    taken in an order drawn from the seed, each kept when all of its rows still
    fit under the cap. When an entity holds more than the cap, or the large ones
    do not fit under it together, `FastProfileGroupError` is raised before any
    row is left out (the caller first asks whether the full profile would stop).
    """
    if profile != "fast" or len(usable) <= ROW_CAP:
        return usable
    sizes = np.bincount(units)
    largest = int(sizes.max())
    large = 4 * sizes >= len(usable)
    held_by_large = int(sizes[large].sum())
    if largest > ROW_CAP:
        raise errors.FastProfileGroupError(
            f"One entity holds {largest} of the {len(usable)} usable rows, more than the "
            f"fast profile's cap of {ROW_CAP}; the cap keeps whole entities, so it cannot "
            "keep this one, and leaving it out would describe another table. "
            "Use profile='full'.")
    if held_by_large > ROW_CAP:
        raise errors.FastProfileGroupError(
            f"{int(large.sum())} entities each hold a quarter or more of the {len(usable)} "
            f"usable rows, {held_by_large} rows together, more than the fast profile's cap "
            f"of {ROW_CAP}; the cap never leaves out an entity of a quarter or more of the "
            "rows, so it cannot be applied. Use profile='full'.")
    keep_unit = large.copy()
    total = held_by_large
    for u in _stream(seed, _ROW_CAP_STREAM).permutation(len(sizes)):
        if not keep_unit[u] and total + sizes[u] <= ROW_CAP:
            keep_unit[u] = True
            total += int(sizes[u])
    return usable[keep_unit[units]]


def _read_entity_column(values, name, usable):
    """The entity codes of every loaded row (-1 where empty); an empty usable cell stops."""
    codes = read_entities(values, name=name)
    n_empty = int((codes[usable] < 0).sum())
    if n_empty:
        raise errors.GroupColumnError(
            f"The entity column {name!r} is empty in {n_empty} usable row(s) (missing, or "
            "text of only white space); every row with a target must name its entity. "
            "Fill the cells in or remove the rows.")
    return codes


def _row_cap(usable, profile, seed):
    """Step 6, random scheme: a simple random sample of 2,000 usable rows, file order kept."""
    if profile != "fast" or len(usable) <= ROW_CAP:
        return usable
    rng = _stream(seed, _ROW_CAP_STREAM)
    kept = rng.choice(len(usable), size=ROW_CAP, replace=False)
    return usable[np.sort(kept)]


def split_and_screen_folds(split_into, n_folds):
    """`(split, the leak screen's folds)`: `split_into(n)` is one draw dealt into n folds.

    The selection folds are the caller's; the leak screen reads its own five, so that no
    column's verdict, and no row of the holdout, depends on how many folds compare the
    models (CP17). With five folds the two are the same.
    """
    split = split_into(N_FOLDS)
    screen_folds = split["folds"]
    if n_folds != N_FOLDS:
        split = {**split, "folds": split_into(n_folds)["folds"]}
    return split, screen_folds


def _fast_error(all_keys, gap, message, n_folds=N_FOLDS):
    """The fast profile's error, but only if the full profile would form the split.

    The split is worked out on every usable row, as the full profile would; if
    that stops too, its own error is raised instead (`too_few_rows`, `gap_too_large`).
    """
    split_and_screen_folds(lambda n: split_time(all_keys, gap=gap, n_folds=n), n_folds)
    return errors.FastProfileError(message)


def _time_row_cap(keys, profile, gap=0, n_folds=N_FOLDS):
    """Step 6, time order: a mask of the most recent whole timestamps holding at most 2,000 rows."""
    keep = np.ones(len(keys), dtype=bool)
    if profile != "fast" or len(keys) <= ROW_CAP:
        return keep
    stamps, stamp_of_row, counts = np.unique(keys, return_inverse=True, return_counts=True)
    held_from_latest = np.cumsum(counts[::-1])
    n_kept_stamps = int(np.searchsorted(held_from_latest, ROW_CAP, side="right"))
    if n_kept_stamps == 0:
        raise _fast_error(
            keys, gap,
            f"The most recent timestamp alone holds {int(counts[-1])} rows, more than the fast "
            f"profile's cap of {ROW_CAP}; use profile='full'.", n_folds)
    return stamp_of_row.reshape(-1) >= len(stamps) - n_kept_stamps


def _stamp_value(key, form):
    """A timestamp as written in `validation`: ISO text, or a number for the numeric form.

    An exact integer key (D50) is written as the whole number it is.
    """
    if form == "numeric":
        return int(key) if isinstance(key, np.integer) else float(key)
    return pd.Timestamp(key).isoformat()


def _panel_autocorrelation(keys, y):
    """Lag-1 autocorrelation of the per-timestamp mean of `y`, timestamps in order.

    None when those means do not vary: it has no value. Raises
    `NonFiniteScoreError` when it cannot be computed because a number overflows.
    """
    stamps, stamp_of_row = np.unique(keys, return_inverse=True)
    stamp_of_row = stamp_of_row.reshape(-1)
    with np.errstate(over="ignore", invalid="ignore"):
        sums = np.bincount(stamp_of_row, weights=y, minlength=len(stamps))
        sizes = np.bincount(stamp_of_row, minlength=len(stamps))
        means = sums / sizes
    if np.all(np.isfinite(means)) and (len(means) < 2 or np.all(means == means[0])):
        return None
    r = metrics.lag1_autocorrelation(means)
    if not np.isfinite(r):
        raise errors.NonFiniteScoreError(
            "The lag-1 autocorrelation of the per-timestamp mean of the target over the "
            "training timestamps cannot be computed: a number on the way is not finite. "
            "Likely cause: target values too large for squared error.")
    return r


def _check_one_row_per_stamp(keys, codes, group_col):
    """Under time order in a regression, an entity has at most one row per timestamp."""
    n_repeated = int(metrics.repeated_in_groups(keys, codes).sum())
    if n_repeated:
        raise errors.GroupColumnError(
            f"{n_repeated} of the rows split share their entity of {group_col!r} and their "
            "timestamp with another row; under time order each entity must be one series, "
            "with one row per timestamp, to have one previous value. Remove or combine the "
            "repeated rows.")


LARGEST_ROW_KEYS = ("largest_row_share", "largest_row",
                    "baseline_largest_row_share", "baseline_largest_row")

TARGET_TOO_LARGE = ("a target value is likely too large for squared error (its square is "
                    "beyond the largest double, about 1.8e308).")


def holdout_baselines(task_type, y_all, training_rows, holdout_rows, previous_holdout=None):
    """Step 11's baselines scored on the holdout: `(baselines, predictions by name)`.

    They need no fit, so they are scored as soon as the split is made; one whose
    score is not finite stops the run (spec 3, "Numbers that are not finite", rule 1).
    """
    if task_type == "classification":
        return [{"name": "chance", "score": 0.5, "used": True}], {"chance": None}
    y_holdout = y_all[holdout_rows]
    training_mean = float(np.mean(y_all[training_rows]))
    preds = {"training_mean": np.full(len(holdout_rows), training_mean)}
    if previous_holdout is not None:
        if np.isnan(previous_holdout).any():
            raise RuntimeError(
                "the previous-value baseline has no value for a holdout row; the split or "
                "the baseline is wrong")
        preds["previous_value"] = previous_holdout
    baselines = [{"name": name, "score": metrics.mse(y_holdout, pred), "used": False}
                 for name, pred in preds.items()]
    bad = [b for b in baselines if not np.isfinite(b["score"])]
    if bad:
        raise errors.NonFiniteScoreError(
            "The " + " and ".join(f"{b['name']} baseline's ({b['score']!r})" for b in bad)
            + " squared error on the holdout is not finite: " + TARGET_TOO_LARGE)
    # The lower squared error is the headline baseline; a tie goes to training_mean.
    used = min(range(len(baselines)), key=lambda i: (baselines[i]["score"], i))
    baselines[used]["used"] = True
    return baselines, preds


# ------------------------------------------------------------ fitting

class FitData:
    """The preprocessed matrices of one fit: its training rows and the rows it predicts.

    Under time order (`fit_rank` given) the training rows are handed over in the order
    of the rows of a fit (step 9): by timestamp, the rows of one timestamp in file order.
    The rows it predicts keep the order they are given in.
    """

    def __init__(self, features, kinds, y, train_rows, predict_rows, fit_rank=None):
        if fit_rank is not None:
            train_rows = np.asarray(train_rows)
            train_rows = train_rows[fit_order(train_rows, fit_rank)]
        step_factories = extensions.current_overrides()["steps"] or []
        train_x = features.iloc[train_rows].copy()
        predict_x = features.iloc[predict_rows].copy()
        train_y = pd.Series(y[train_rows], index=train_x.index)
        for factory in step_factories:
            step = factory()
            step.fit(train_x, train_y)
            train_x = step.transform(train_x)
            predict_x = step.transform(predict_x)
        preprocessor = Preprocessor(kinds).fit(train_x)
        self.preprocessor = preprocessor
        self.train_x = preprocessor.transform(train_x)
        self.predict_x = preprocessor.transform(predict_x)
        self.train_y = train_y
        self.predict_y = y[predict_rows]


class FitNotes:
    """What the fits of a run said of themselves. `reached_cap`: the configurations a fit of
    which ended at its cap. `drew_rows`: those a fit of which used a draw of its rows, each
    with the most rows such a fit was handed and the most it used (CP17)."""

    def __init__(self):
        self.reached_cap = set()
        self.drew_rows = {}

    def read(self, config, estimator, reached, n_rows):
        if reached:
            self.reached_cap.add(config["config"])
        left_out = getattr(estimator, "rows_left_out", 0)
        if left_out:
            handed, used = self.drew_rows.get(config["config"], (0, 0))
            self.drew_rows[config["config"]] = (max(handed, n_rows),
                                                max(used, n_rows - left_out))


def fit_estimator(config, task, data, seed, n_jobs, notes=None, beside_others=False):
    """A fresh estimator of `config`, fitted on the fit's training rows.

    What a built-in fit says of itself goes to `notes`; its `ConvergenceWarning` never
    reaches the caller. A family of the seam is fitted as it is, and is never named (CP13
    section 3.2). `beside_others`: other fits run on other threads, whose warnings are held
    back once for them all.
    """
    estimator = config["make"](task, dict(config["params"]), seed, n_jobs)
    if models.seam_in_force():
        estimator.fit(data.train_x, data.train_y)
        return estimator
    if beside_others:
        estimator.fit(data.train_x, data.train_y)
        reached = bool(estimator.stopped_at_cap)
    else:
        reached = models.fit_reaching_cap(estimator, data.train_x, data.train_y)
    if notes is not None:
        notes.read(config, estimator, reached, len(data.train_y))
    return estimator


def fit_and_predict(config, task, data, seed, n_jobs, n_classes=2, notes=None,
                    beside_others=False):
    """A fresh estimator of `config`, fitted on the fit's training rows; its predictions."""
    estimator = fit_estimator(config, task, data, seed, n_jobs, notes, beside_others)
    return models.predict_values(estimator, data.predict_x, task, n_classes)


def fold_outcomes(configs, wanted, run_one, n_jobs):
    """`(index, outcome)` for each configuration of `wanted`, in order; `run_one(index,
    beside_others)` gives the outcome.

    The fits of a family that takes one thread, and long, run beside one another on up to
    `n_jobs` threads. Each is seeded on its own, so the numbers are those of one after
    another.
    """
    at = 0
    while at < len(wanted):
        block = [wanted[at]]
        if n_jobs > 1 and models.fits_side_by_side(configs[wanted[at]]["make"]):
            for index in wanted[at + 1:at + 4 * n_jobs]:
                if not models.fits_side_by_side(configs[index]["make"]):
                    break
                block.append(index)
        if len(block) == 1:
            yield block[0], run_one(block[0], False)
        else:
            with models.convergence_warnings_held_back(), \
                    ThreadPoolExecutor(max_workers=min(n_jobs, len(block))) as pool:
                outcomes = list(pool.map(lambda index: run_one(index, True), block))
            yield from zip(block, outcomes)
        at += len(block)


def class_scores(task_info, y_holdout, values):
    """`headline.class_scores` (three or more classes): each class's holdout rows and its
    ROC AUC against the rest (`values`, in class order), with its skill."""
    counts = np.bincount(np.asarray(y_holdout, dtype=np.int64), minlength=len(values))
    return [{"class": class_value(value), "n_holdout": int(counts[code]),
             "score": float(values[code]),
             "skill": metrics.skill("roc_auc_ovr", values[code], 0.5)}
            for code, value in enumerate(task_info["classes"])]


def prediction_frame(holdout_rows, y_true, holdout_pred, multiclass):
    """The holdout predictions: `row, y_true, y_pred`; with three or more classes
    `row, y_true, p_0, ..., p_{k-1}`, `p_i` the probability of class i."""
    frame = {"row": np.asarray(holdout_rows).astype(np.int64), "y_true": y_true}
    if multiclass:
        proba = np.asarray(holdout_pred, dtype=float)
        for code in range(proba.shape[1]):
            frame[f"p_{code}"] = proba[:, code]
    else:
        frame["y_pred"] = np.asarray(holdout_pred, dtype=float)
    return pd.DataFrame(frame)


def _error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def _score(metric, y, values):
    if metric == "roc_auc":
        return metrics.roc_auc(y, values)
    if metric == "roc_auc_ovr":
        return metrics.roc_auc_ovr(y, values)
    return metrics.mse(y, values)


def metric_of(task_type, n_classes):
    """The headline metric: ROC AUC with two classes, its mean over the classes each
    against the rest with three or more, squared error in a regression."""
    if task_type != "classification":
        return "mse"
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr"


def _mean_and_std(scores):
    """Mean and sample deviation of finite fold scores, computed so that neither overflows."""
    scores = np.asarray(scores, dtype=float)
    mean = float(np.mean(scores))
    if not np.isfinite(mean):
        mean = float(np.sum(scores / len(scores)))
    if len(scores) < 2:
        return mean, None
    spread = float(np.std(scores, ddof=1))
    if not np.isfinite(spread):
        # Scaled first: the squares of large deviations overflow before their mean does.
        deviations = scores - mean
        scale = float(np.max(np.abs(deviations)))
        spread = float(scale * np.sqrt(np.sum((deviations / scale) ** 2) / (len(scores) - 1)))
    return mean, spread


def _fail(record, error):
    """Record a configuration as failed in selection: no fold score is kept (D44)."""
    record["status"] = "failed"
    record["error"] = error
    record["fold_scores"] = [None] * len(record["fold_scores"])


def _fold_is_scored(task_type, y, fold, n_classes=2):
    """A fold is scored when its training and its validation rows hold every class."""
    if task_type != "classification":
        return True
    return (len(np.unique(y[fold["training"]])) == n_classes
            and len(np.unique(y[fold["validation"]])) == n_classes)


def fit_order(rows, fit_rank=None):
    """The positions that put `rows` in the order of the rows of a fit (step 9): by
    `fit_rank` (under time order the rank of a row's timestamp), then in file order."""
    rows = np.asarray(rows)
    if fit_rank is None:
        return np.argsort(rows, kind="stable")
    return np.lexsort((rows, fit_rank[rows]))


def largest_row(errors, rows):
    """Step 11: `(share, row)` of squared `errors` held by `rows`, both in the order in
    which the first of several largest counts; `(None, None)` when every error is 0."""
    share, position = metrics.largest_row_share(errors)
    if share is None:
        return None, None
    return float(share), int(rows[position])


def select(configs, features, kinds, y, folds, scored, task_type, metric, seed, n_jobs,
           n_classes, fit_rank=None, notes=None):
    """Step 9: every configuration on every scored fold. Returns the models records.

    `n_classes` is the task's number of classes (2 in a regression, where it is not
    read). In a regression each record that stays fitted also holds the share of its
    squared error over the pooled validation rows that its largest row carries. What
    the fits say of themselves goes to `notes`.
    """
    records = [{
        "config": c["config"], "family": c["family"], "params": dict(c["params"]),
        "status": "fitted", "error": None, "fold_scores": [None] * len(folds),
        "cv_mean": None, "cv_std": None, "chosen": False,
        "largest_row_share": None, "largest_row": None,
    } for c in configs]
    # Over the scored folds in order, each fold's validation rows in the order of a fit.
    pooled_rows, pooled_errors = [], [[] for _ in configs]
    for k, fold in enumerate(folds):
        if not scored[k]:
            continue
        data = FitData(features, kinds, y, fold["training"], fold["validation"],
                       fit_rank)
        order = fit_order(fold["validation"], fit_rank)
        pooled_rows.append(np.asarray(fold["validation"])[order])

        def values_or_error(index, beside_others):
            # Only what the model does can fail it: making it, its fit, its
            # prediction and the reading of what it handed back (step 9). The
            # scoring below is the tool's own; if it raises, the run ends.
            try:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    return fit_and_predict(configs[index], task_type, data, seed, n_jobs,
                                           n_classes, notes, beside_others)
            except errors.ProfileError:
                raise
            except Exception as exc:  # a configuration that raises is recorded, never dropped
                return exc

        wanted = [i for i, record in enumerate(records) if record["status"] != "failed"]
        for index, values in fold_outcomes(configs, wanted, values_or_error, n_jobs):
            record = records[index]
            if isinstance(values, Exception):
                _fail(record, _error_text(values))
                continue
            fold_score = _score(metric, data.predict_y, values)
            if not np.isfinite(fold_score):
                _fail(record,
                      f"its {metric} on fold {k + 1} is not finite ({fold_score!r}), from "
                      "predictions that are finite; its predictions are likely too large "
                      "for squared error")
                continue
            record["fold_scores"][k] = fold_score
            if task_type == "regression":
                # Finite: the fold score, their mean, is.
                pooled_errors[index].append(
                    metrics.squared_errors(data.predict_y, values)[order])
    for index, record in enumerate(records):
        if record["status"] != "fitted":
            continue
        fold_scores = [s for s in record["fold_scores"] if s is not None]
        record["cv_mean"], record["cv_std"] = _mean_and_std(fold_scores)
        if task_type == "regression":
            record["largest_row_share"], record["largest_row"] = largest_row(
                np.concatenate(pooled_errors[index]), np.concatenate(pooled_rows))
    return records


def _fold_baseline_errors(name, y, folds, scored, previous, fit_rank):
    """The headline baseline over the scored folds, predicted as the leak screen predicts
    it: `(squared errors, rows)`, pooled fold by fold, each fold in the order of a fit."""
    pooled_errors, pooled_rows = [], []
    for k, fold in enumerate(folds):
        if not scored[k]:
            continue
        rows = np.asarray(fold["validation"])
        rows = rows[fit_order(rows, fit_rank)]
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(np.mean(y[fold["training"]]))
        pred = np.full(len(rows), mean)
        if name == "previous_value":
            # A row with no previous value (an entity's first) is predicted by the mean.
            pred = np.where(np.isnan(previous[rows]), mean, previous[rows])
        pooled_errors.append(metrics.squared_errors(y[rows], pred))
        pooled_rows.append(rows)
    errors_all = np.concatenate(pooled_errors)
    if not np.all(np.isfinite(errors_all)):
        raise errors.NonFiniteScoreError(
            f"The {name} baseline's squared error over the selection folds is not finite: "
            + TARGET_TOO_LARGE)
    return errors_all, np.concatenate(pooled_rows)


def _percent(share):
    return f"{100.0 * share:.2f}%"


def _largest_row_warnings(headline, cv, model_records):
    """Step 11: one `largest_row_dominates` for each of the four statements above 0.5."""
    found = []
    tail = (" The score, the skill and the choice of model keep that row; if it is an "
            "error, remove it and run again.")
    for prefix, who in (("", f"the chosen configuration {headline['model']}"),
                        ("baseline_", f"the baseline {headline['baseline']}")):
        share = headline[f"{prefix}largest_row_share"]
        if share is not None and share > 0.5:
            found.append(_warning(
                "largest_row_dominates", None,
                f"On the holdout, row {headline[prefix + 'largest_row']} carries "
                f"{_percent(share)} of the squared error of {who}." + tail))
    ruled = [r for r in model_records
             if r["largest_row_share"] is not None and r["largest_row_share"] > 0.5]
    if ruled:
        found.append(_warning(
            "largest_row_dominates", None,
            "Over the selection folds, one row carries more than half of the squared error "
            f"of {len(ruled)} configuration(s): "
            + "; ".join(f"{r['config']}, row {r['largest_row']} "
                        f"({_percent(r['largest_row_share'])})" for r in ruled)
            + ". The choice of model, and the model fitted on the training rows, may rest "
            "on that row." + tail))
    share = cv["baseline_largest_row_share"]
    if share is not None and share > 0.5:
        found.append(_warning(
            "largest_row_dominates", None,
            f"Over the selection folds, row {cv['baseline_largest_row']} carries "
            f"{_percent(share)} of the squared error of the baseline {headline['baseline']}."
            + tail))
    return found


# ------------------------------------------- what the headline rests on (step 12a)

STATEMENT_KEYS = ("shuffled_score", "shuffled_skill", "skill_fall")
REST_SHUFFLES = 5
REST_FALL = 0.05
REST_MOST = 5
# The headline skill at which one column alone is excluded as a suspected leak.
NEAR_PERFECT = leakage.LEAK_SKILL
# In the `suspected_leak` message of a column read by its levels (spec 5.4; D78 point 6).
LEVELS_ENTITY_SENTENCE = (
    "If it names the entity each row belongs to, declare it as group_col (--group-col): "
    "the rows of one entity are then kept together.")
COPY_TOLERANCE = 1e-9
# The statement's permutations: a stream of their own, from the seed and the position of
# the feature (of the first member of a set of copies), drawn by no other step.
_STATEMENT_STREAM = 4
# At most this many bytes of shuffled matrices are held at once when forests predict
# side by side.
_SHUFFLE_BYTES = 4_000_000_000


def matrix_parts(preprocessor, name):
    """The columns of the preprocessed matrix that hold feature `name`."""
    if preprocessor.kinds[name] == "numeric":
        return [name]
    return [f"{name}={level}" for level in preprocessor.levels[name]]


def _numeric_copies(a, b):
    """Two matrix columns agree, or one agrees with the other's negation, within 1e-9."""
    return bool(np.all(np.abs(a - b) <= COPY_TOLERANCE)
                or np.all(np.abs(a + b) <= COPY_TOLERANCE))


def _block_key(block):
    """The columns of a block of level columns, as a sorted tuple of digests."""
    return tuple(sorted(hashlib.blake2b(np.ascontiguousarray(block[:, j]).tobytes(),
                                        digest_size=16).digest()
                        for j in range(block.shape[1])))


def _same_block(a, b):
    """Two blocks of level columns hold the same columns, in any order."""
    if a.shape != b.shape:
        return False
    rest = [b[:, j] for j in range(b.shape[1])]
    for i in range(a.shape[1]):
        found = next((j for j, col in enumerate(rest) if np.array_equal(a[:, i], col)), None)
        if found is None:
            return False
        rest.pop(found)
    return True


def copy_sets(names, preprocessor, train_x, predict_x):
    """The features in sets of copies as the models receive them (step 12a): lists of
    names in file order, the sets in the order of their first member. Two numeric
    features are copies when their columns of the training and the holdout matrix agree,
    or one agrees with the other's negation, within 1e-9; two categorical features when
    their blocks of level columns hold the same columns. Never two of different kinds."""
    sets, firsts, values_of, keys = [], [], {}, {}
    for name in names:
        parts = matrix_parts(preprocessor, name)
        values = np.concatenate([train_x[parts].to_numpy(dtype=float),
                                 predict_x[parts].to_numpy(dtype=float)])
        numeric = preprocessor.kinds[name] == "numeric"
        home = None
        if numeric:
            values = values[:, 0]
            head = np.abs(values[:16])
        else:
            keys[name] = _block_key(values)
        values_of[name] = values
        for k, first in enumerate(firsts):
            if (preprocessor.kinds[first] == "numeric") != numeric:
                continue
            other = values_of[first]
            if numeric:
                same = (np.all(np.abs(head - np.abs(other[:16])) <= COPY_TOLERANCE)
                        and _numeric_copies(values, other))
            else:
                same = keys[first] == keys[name] and _same_block(values, other)
            if same:
                home = k
                break
        if home is None:
            sets.append([name])
            firsts.append(name)
        else:
            sets[home].append(name)
    return sets


def _shuffled_matrix(matrix, columns, permutation):
    """`matrix` with `columns` moved among its rows by `permutation`; the rest in place."""
    values = matrix.to_numpy(dtype=float, copy=True)
    at = [matrix.columns.get_loc(c) for c in columns]
    values[:, at] = values[np.ix_(permutation, at)]
    return pd.DataFrame(values, index=matrix.index, columns=matrix.columns)


def shuffled_scores(estimator, config, task_type, metric, matrix, y_holdout, sets,
                    preprocessor, positions, seed, n_jobs, n_classes=2):
    """Step 12a: for each set of copies, the chosen configuration's score with the set's
    part of the holdout matrix shuffled among the holdout rows, the mean of five
    shuffles; None for a set on which it raised, or predicted or scored a value that is
    not finite."""
    n_rows = len(matrix)
    shuffles = []
    for index, members in enumerate(sets):
        columns = [c for name in members for c in matrix_parts(preprocessor, name)]
        rng = np.random.default_rng(np.random.SeedSequence(
            [int(seed), _STATEMENT_STREAM, int(positions[members[0]])]))
        for _ in range(REST_SHUFFLES):
            shuffles.append((index, columns, rng.permutation(n_rows)))

    def one(shuffle):
        _, columns, permutation = shuffle
        try:
            values = models.predict_values(
                estimator, _shuffled_matrix(matrix, columns, permutation), task_type,
                n_classes)
        except errors.ProfileError:
            raise
        except Exception:  # that set's statement cannot be made; the run goes on
            return None
        value = _score(metric, y_holdout, values)
        return float(value) if np.isfinite(value) else None

    workers = 1
    if models.predicts_side_by_side(config["make"]) and n_jobs > 1:
        per_matrix = max(1, matrix.size * 8 * 2)
        workers = int(max(1, min(n_jobs, len(shuffles), _SHUFFLE_BYTES // per_matrix)))
    if workers > 1:
        # Forests and the svm predict side by side; each result is kept in its shuffle's place.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(one, shuffles))
    else:
        values = [one(shuffle) for shuffle in shuffles]
    scores = [[] for _ in sets]
    for (index, _, _), value in zip(shuffles, values):
        scores[index].append(value)
    means = []
    for set_scores in scores:
        if any(v is None for v in set_scores):
            means.append(None)
            continue
        mean = float(np.mean(set_scores))
        if not np.isfinite(mean):
            mean = float(np.sum(np.asarray(set_scores) / len(set_scores)))
        means.append(mean if np.isfinite(mean) else None)
    return means


def rests_on_floor(headline, standin):
    """Step 12a: the larger of 0.05 and the half-width of the skill interval, or of its
    stand-in (`standin()`, None when there is none); None when skill is."""
    if headline["skill"] is None:
        return None
    low, high = headline["skill_low"], headline["skill_high"]
    half = (high - low) / 2.0 if low is not None and high is not None else standin()
    return REST_FALL if half is None else float(max(REST_FALL, half))


def rests_on_list(statements, positions, floor):
    """Step 12a: `{column, skill_fall}` of the features whose fall is at least the floor,
    at most five, the largest first, ties in file order."""
    if floor is None:
        return []
    found = sorted((-s["skill_fall"], positions[name], name)
                   for name, s in statements.items()
                   if s["skill_fall"] is not None and s["skill_fall"] >= floor)
    return [{"column": name, "skill_fall": statements[name]["skill_fall"]}
            for _, _, name in found[:REST_MOST]]


def near_perfect_warning(headline, statements):
    """Step 12a: the `near_perfect_headline` warning when skill is 0.98 or more, else
    None. It names the columns of `headline.rests_on` and changes nothing."""
    skill = headline["skill"]
    if skill is None or skill < NEAR_PERFECT:
        return None
    floor = headline["rests_on_floor"]
    listed = headline["rests_on"]
    opening = (f"The headline skill is {skill:.4f}, at or above {NEAR_PERFECT}, the level "
               "at which one column alone is excluded as a suspected leak.")
    if listed:
        parts = []
        for item in listed:
            name = item["column"]
            shuffled = statements[name]["shuffled_skill"]
            parts.append(f"{name!r} (shuffled skill {shuffled:.4f}, fall "
                         f"{item['skill_fall']:.4f})")
        body = (f" It rests on {', '.join(parts)}: the fall of skill when the column's "
                f"holdout values are shuffled is at least {floor:.4f}. Is each of these "
                "known before the outcome? If one is recorded after it, or derived from "
                "it, the headline does not hold.")
    else:
        body = (f" No column's fall reaches the floor of {floor:.4f}: the headline rests "
                "on no one column. Is each feature known before the outcome? A table "
                "that is easy carries this warning too.")
    return _warning("near_perfect_headline", None,
                    opening + body + " Nothing was excluded for this warning.")


def state_what_the_headline_rests_on(estimator, config, task_type, metric, final,
                                     y_holdout, headline, positions, seed, n_jobs,
                                     n_classes=2):
    """Step 12a: `(statements by feature, features not computed)`. Nothing is refitted
    and no other number changes."""
    names = sorted(final.preprocessor.kinds, key=lambda name: positions[name])
    sets = copy_sets(names, final.preprocessor, final.train_x, final.predict_x)
    means = shuffled_scores(estimator, config, task_type, metric, final.predict_x,
                            y_holdout, sets, final.preprocessor, positions, seed, n_jobs,
                            n_classes)
    statements, not_computed = {}, []
    for members, mean in zip(sets, means):
        shuffled_skill = fall = None
        if mean is not None and headline["skill"] is not None:
            shuffled_skill = metrics.skill(metric, mean, headline["baseline_score"])
            if shuffled_skill is not None:
                fall = float(headline["skill"] - shuffled_skill)
            if (shuffled_skill is None or not np.isfinite(shuffled_skill)
                    or not np.isfinite(fall)):
                mean = shuffled_skill = fall = None
        if mean is None:
            not_computed.extend(members)
        for name in members:
            statements[name] = {"shuffled_score": mean, "shuffled_skill": shuffled_skill,
                                "skill_fall": fall}
    not_computed.sort(key=lambda name: positions[name])
    return statements, not_computed


# ------------------------------------------------------------ the families (CP13)

def _left_out_warning(profile, names, seam):
    """`default_family_left_out`: the caller's `models` leaves out a default family of
    the profile. None when `models` was not passed, or under the seam."""
    if names is None or seam:
        return None
    missing = [name for name in models.DEFAULT_FAMILIES[profile] if name not in names]
    if not missing:
        return None
    return _warning(
        "default_family_left_out", None,
        f"models leaves out {', '.join(missing)}, of the {profile} profile's default "
        f"families ({', '.join(models.DEFAULT_FAMILIES[profile])}). The headline measures "
        "fewer kinds of model than the tool's default, and a low score from it says less.")


def cap_words(at_max_iter, any_svm, max_iter):
    """Where fits that did not converge stopped: at the run's `max_iter`, or at the svm's own.
    `at_max_iter`: whether a family of the first kind is among them."""
    own = f"at the svm's own cap, its max_iter in params ({catalogue.SVM_STEPS} unless given)"
    if not at_max_iter:
        return own
    text = f"at the cap of max_iter={max_iter} iterations or earlier"
    return f"{text} (the svm {own})" if any_svm else text


def _not_converged_warning(model_records, reached_cap, max_iter):
    """`not_converged`: the configurations a fit of which ended at the cap, in the order
    of the models table. None when there is none."""
    named = [r["config"] for r in model_records if r["config"] in reached_cap]
    if not named:
        return None
    svm = {r["config"] for r in model_records if r["family"] == "svm"} & set(named)
    return _warning(
        "not_converged", None,
        f"{', '.join(named)}: at least one fit stopped without converging, "
        f"{cap_words(len(svm) < len(named), bool(svm), max_iter)}; its result is used as it "
        "is. A larger max_iter lets a fit that reached the cap run further.")


def rows_drawn_warning(drew_rows):
    """`svm_rows_drawn`: at least one fit of the svm used a draw of its rows. None when
    every fit used all of them."""
    if not drew_rows:
        return None
    handed = max(handed for handed, _ in drew_rows.values())
    used = sorted({used for _, used in drew_rows.values()})
    most = (f"at most {used[0]}" if len(used) == 1
            else f"from {used[0]} to {used[-1]}, as max_rows was set,")
    return _warning(
        "svm_rows_drawn", None,
        f"svm: a fit was handed up to {handed} rows and used {most} of them, drawn at random, "
        "because the time of a support vector machine grows with the square of its rows or "
        "faster. The other families used every row. max_rows, under svm in params, sets how "
        "many it may use.")


# ------------------------------------------------------------ the run

def load_libraries():
    """Load what a run computes with. A limit on threads reaches only the libraries that are
    loaded when it is set, so without this the first call of a process has no limit on
    SciPy's linear algebra, and a later one has (D17, D99)."""
    import sklearn.ensemble  # noqa: F401  (and SciPy's linear algebra and OpenMP with it)


def run(data, target, task="auto", time_col=None, gap=0, profile="full", seed=0,
        out_dir=None, n_jobs=-1, duplicates="error", group_col=None, roles=None,
        models_arg=None, max_iter=models.DEFAULT_MAX_ITER, folds=N_FOLDS, params=None):
    """`profile()` itself: see spec 2.1 and section 3. `models_arg` is `profile()`'s
    `models`."""
    check_arguments(data, target, task, time_col, gap, profile, seed, out_dir, n_jobs,
                    duplicates, group_col, roles, models_arg, max_iter, folds)
    roles = check_roles(roles, target, time_col, group_col)
    names = models.check_models(models_arg, profile)
    families = {"names": names, "max_iter": models.check_max_iter(max_iter),
                "folds": check_folds(folds),
                "params": check_params(params, names, profile, task)}
    jobs = resolve_n_jobs(n_jobs)
    # `False` states that time order does not matter; past step 5 it reads as `None`.
    time_name = time_col if isinstance(time_col, str) else None
    stated = time_col is False
    started = time.perf_counter()
    load_libraries()
    # Arithmetic that overflows is checked where it matters (spec 3, "Numbers that are
    # not finite"); numpy's own messages are held back, and the caller's settings restored.
    with threadpool_limits(limits={"blas": 1, "openmp": jobs}), \
            np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        document, predictions = _run_profile(data, target, task, time_name, int(gap),
                                             profile, int(seed), jobs, duplicates,
                                             stated, group_col, roles, families)
    document["meta"]["n_jobs"] = jobs
    document["meta"]["timing"] = {"seconds": round(time.perf_counter() - started, 3)}
    result = ProfileResult(document, predictions)
    if out_dir is not None:
        result.write(out_dir)
    return result


def _run_profile(data, target, task, time_col, gap, profile, seed, n_jobs, duplicates,
                 time_order_stated, group_arg, caller_roles, families=None):
    """The run. `time_col` is a name or None; `time_order_stated` says whether None
    came from `time_col=False`. `group_arg` is `group_col` as passed; `caller_roles`
    the checked `roles` (a dict); `families` the checked `models` (`"names"`, a tuple in
    the fixed order or None), `max_iter`, `folds` and `params` (for each task the run may
    have, the values read, or the error that task ends in)."""
    if families is None:
        families = {"names": None, "max_iter": models.DEFAULT_MAX_ITER}
    n_folds = families.get("folds", N_FOLDS)
    # Step 1: load and count.
    loaded_frame, info = load_table(data)
    # Step 1a: object columns of numbers are read as numbers, once; every later
    # step reads the read table. The types as loaded are what the output reports.
    loaded_dtypes = {name: str(loaded_frame[name].dtype) for name in loaded_frame.columns}
    frame = read_number_columns(loaded_frame)
    warnings = list(info["warnings"])
    n_loaded = len(frame)
    duplicate_rows = _count_duplicate_rows(frame)
    if duplicate_rows:
        warnings.append(_warning(
            "duplicate_rows", None,
            f"{duplicate_rows} row(s) exactly repeat an earlier row; they are kept."))

    # Step 2: usable rows.
    counts = usable_rows(frame, target, time_col)
    usable = counts["usable"]
    # `group_col` as passed is recorded; a name is the entity column (D57).
    group_col = group_arg if isinstance(group_arg, str) else None
    if group_col is not None and group_col not in frame.columns:
        raise errors.ColumnNotFoundError(
            f"No column named {group_col!r}. The columns are: "
            f"{', '.join(repr(str(c)) for c in frame.columns)}.")
    check_roles_found(frame, caller_roles)
    if len(usable) < MIN_USABLE_ROWS:
        with_what = "a target" if time_col is None else "a target and a time value"
        raise errors.TooFewRowsError(
            f"{len(usable)} usable rows (with {with_what}); at least {MIN_USABLE_ROWS} "
            "are needed.")

    # The entity column, read once over every loaded row as it was loaded.
    entity = (None if group_col is None
              else _read_entity_column(loaded_frame[group_col], group_col, usable))
    grouped = group_col is not None and time_col is None

    # Step 3: under time order, the time column is read over all its loaded rows
    # (step 1a, and the 2**53 rule), and the keys of the usable rows are kept.
    time_ordered = time_col is not None
    if time_ordered:
        usable_keys, time_form = read_time(frame[time_col], rows=usable)
        no_key = (np.isnat(usable_keys) if np.issubdtype(usable_keys.dtype, np.datetime64)
                  else np.isnan(usable_keys))
        if no_key.any():
            raise errors.TimeColumnError(
                f"time column: {int(no_key.sum())} value(s) of {time_col!r} could not be read "
                "as a time.")

    # Step 4: the task, on the usable rows, before any cap. The target is read
    # once, text without the white space round it, and every later step uses it.
    target_read = read_target_values(frame[target]).reset_index(drop=True)
    task_info = decide_task(frame[target], task, rows=usable)
    for code in task_info["warnings"]:
        warnings.append(_warning(
            code, target,
            f"Every value of {target!r} is a whole number and the rule chose regression; "
            "declare task='classification' if its values are classes."))
    # What the caller's params ask of a task they do not fit is known only now (CP17).
    asked = families.get("params", {}).get(task_info["type"], {})
    if isinstance(asked, errors.InputError):
        raise asked

    # Step 5: column roles. Then both statements are asked for, whatever the table
    # holds, before the name collisions, the cap, the split and any fit (D63).
    # The caller's override is applied here; a refused one stops the run once both
    # statements have been asked for, before the name collisions (CP12).
    roles, overridden, refused = assign_roles(frame, target, time_col, loaded_dtypes,
                                              group_col, caller_roles)
    kept_dates = [name for name, why in overridden.items() if why == "datetime"]
    excluded_dates = set(_date_columns(roles))
    dates = [name for name in roles["name"] if name in kept_dates or name in excluded_dates]
    if time_col is None and not time_order_stated:
        raise errors.TimeOrderUndeclaredError(
            _time_order_message(dates, entities_unsaid=group_arg is None,
                                kept_dates=kept_dates))
    if group_arg is None:
        raise errors.EntitiesUndeclaredError(
            _entities_message(time_col, usable_keys if time_ordered else None))
    if refused:
        raise refusal_error(refused)
    warnings.extend(_column_warnings(roles, time_col, overridden))
    features, kinds, feature_missing = build_features(frame, roles)
    if not kinds:
        raise errors.NoFeaturesError(
            "No column can be used as a feature. Excluded: " + _excluded_text(roles) + ".")
    usable_features = features.iloc[usable]
    check_feature_names(kinds, {
        name: sorted(set(usable_features[name]))
        for name, kind in kinds.items() if kind == "categorical"})

    task_type = task_info["type"]
    # The classes are coded 0..k-1; two classes keep the binary rules throughout.
    n_classes = int(task_info["n_distinct"]) if task_type == "classification" else 2
    multiclass = task_type == "classification" and n_classes > 2

    def _units_among(rows):
        """Step 7's units among `rows` (or None: split one by one), and with
        `duplicates="group"` the number of those rows that agree with another of them
        in every feature column, whatever their targets."""
        if time_ordered:
            return None, None
        if duplicates != "group":
            return (None if entity is None else entity[rows]), None
        sets, n_same = same_feature_sets(features, rows)
        if entity is not None:
            return joined_units(entity[rows], sets), n_same
        return (sets if n_same else None), n_same

    def _full_profile_stop():
        """Raise the full profile's own error when, on every usable row, it would
        stop before its split is formed (`too_few_rows`, `gap_too_large`,
        `too_few_groups`)."""
        if task_type == "classification":
            y_usable = encode_target(target_read.iloc[usable].to_numpy(), task_info)
            message = class_floor_message(y_usable, task_info)
            if message is not None:
                raise errors.TooFewRowsError(message)
        if time_ordered:
            split_and_screen_folds(
                lambda n: split_time(usable_keys, gap=gap, n_folds=n), n_folds)
        usable_units, _ = _units_among(usable)
        if usable_units is not None:
            # Raises the full profile's own `too_few_groups` when it would stop too.
            usable_classes = (target_read.iloc[usable].to_numpy()
                              if task_type == "classification" else None)
            split_and_screen_folds(
                lambda n: split_random(len(usable), classes=usable_classes, seed=seed,
                                       groups=usable_units, n_folds=n), n_folds)

    def _fast_rows_error(reason):
        """Under a cap that left rows out: the full profile's error, or the cap's own."""
        _full_profile_stop()
        return errors.FastProfileRowsError(
            f"Under the fast profile's cap of {ROW_CAP} rows: {reason}; the full "
            "profile would run: use profile='full'.")

    # Step 6: the fast profile's row cap.
    if time_ordered:
        keep = _time_row_cap(usable_keys, profile, gap, n_folds)
        kept, kept_keys = usable[keep], usable_keys[keep]
    elif grouped:
        try:
            kept = _entity_row_cap(usable, units_of(entity[usable], len(usable)),
                                   profile, seed)
        except errors.FastProfileGroupError:
            _full_profile_stop()
            raise
    else:
        kept = _row_cap(usable, profile, seed)
    dropped_row_cap = len(usable) - len(kept)
    y_all = np.zeros(n_loaded, dtype=np.int64 if task_type == "classification" else float)
    y_all[kept] = encode_target(target_read.iloc[kept].to_numpy(), task_info)

    if len(kept) < MIN_USABLE_ROWS:
        message = f"{len(kept)} rows are left; at least {MIN_USABLE_ROWS} are needed."
        if dropped_row_cap:
            raise _fast_rows_error(message)
        raise errors.TooFewRowsError(message)
    if task_type == "classification":
        message = class_floor_message(y_all[kept], task_info)
        if message is not None:
            if dropped_row_cap:
                raise _fast_rows_error(message)
            raise errors.TooFewRowsError(message)

    # Step 7: the holdout and the folds, as positions of the kept rows. Under
    # `duplicates="group"` the rows that agree in every feature column of step 5 are
    # put together here, whatever their targets.
    units, n_rows_same_features = _units_among(kept)
    if n_rows_same_features:
        warnings.append(_warning(
            "same_features_grouped", None,
            f"{n_rows_same_features} of the {len(kept)} rows split agree with another of "
            "them in every feature column; with duplicates='group' the rows that agree "
            "were kept together, whatever their targets, on one side of the holdout split "
            "and in one fold, so no combination of feature values is on both sides. "
            "With duplicates='group' the headline measures whether a combination of feature "
            "values that the model has not seen can be predicted. On a table of few-valued "
            "columns that can give negative skill where duplicates='keep' finds signal."))
    if time_ordered:
        try:
            split, screen_folds = split_and_screen_folds(
                lambda n: split_time(kept_keys, gap=gap, n_folds=n), n_folds)
        except errors.TooFewRowsError as exc:
            if dropped_row_cap:
                raise _fast_error(
                    usable_keys, gap,
                    f"Under the fast profile's cap of {ROW_CAP} rows: {exc}; use "
                    "profile='full'.", n_folds) from exc
            raise
        warnings.extend(_large_time_holdout_warnings(kept_keys, split))
        timestamps_unique = len(np.unique(kept_keys)) == len(kept_keys)
    else:
        classes = target_read.iloc[kept].to_numpy() if task_type == "classification" else None
        try:
            split, screen_folds = split_and_screen_folds(
                lambda n: split_random(len(kept), classes=classes, seed=seed, groups=units,
                                       n_folds=n), n_folds)
        except errors.TooFewGroupsError as exc:
            if dropped_row_cap:
                raise _fast_rows_error(str(exc)) from exc
            raise
        if units is not None:
            warnings.extend(_large_unit_warnings(units, len(kept), classes, split["holdout"]))
        split["gap"] = split["holdout"][:0]
        for fold in split["folds"]:
            fold["gap"] = fold["training"][:0]
    training_rows = kept[split["training"]]
    holdout_rows = kept[split["holdout"]]
    gap_rows = kept[split["gap"]]
    folds = [{"training": kept[f["training"]], "validation": kept[f["validation"]],
              "gap": kept[f["gap"]]} for f in split["folds"]]
    screen_folds = [{"training": kept[f["training"]], "validation": kept[f["validation"]]}
                    for f in screen_folds]
    if multiclass:
        for name, rows in (("holdout", holdout_rows), ("training rows", training_rows)):
            message = class_missing_message(y_all[rows], task_info, name)
            if message is not None:
                raise errors.ClassMissingError(message)
    elif task_type == "classification":
        for name, rows in (("holdout", holdout_rows), ("training rows", training_rows)):
            if len(np.unique(y_all[rows])) < 2:
                raise errors.OneClassError(f"The {name} hold one class only.")
    scored = [_fold_is_scored(task_type, y_all, fold, n_classes) for fold in folds]
    screen_scored = [_fold_is_scored(task_type, y_all, fold, n_classes)
                     for fold in screen_folds]
    lacking = "lack a class" if multiclass else "hold one class"
    for k, is_scored in enumerate(scored):
        if not is_scored:
            warnings.append(_warning(
                "fold_not_scored", None,
                f"Fold {k + 1}: its training or validation rows {lacking}; it is "
                "not scored."))
    if n_folds != N_FOLDS:
        for k, is_scored in enumerate(screen_scored):
            if not is_scored:
                warnings.append(_warning(
                    "fold_not_scored", None,
                    f"The leak screen's own fold {k + 1} of {N_FOLDS}: its training or "
                    f"validation rows {lacking}; no column is read on it."))
    if not any(scored) or not any(screen_scored):
        if multiclass:
            raise errors.ClassMissingError(
                "No fold holds every class in its training and its validation rows, so "
                "no configuration can be chosen. What would run: the table without the "
                "rows of the rarest classes, or with them merged into another class.")
        raise errors.OneClassError("No fold holds both classes in training and validation.")
    # Step 9 under the grouped scheme: where a fold trains on fewer than 50 rows and on
    # fewer rows than it validates on, the folds cannot choose (D74 point 6).
    starved = ([len(f["training"]) for f in folds
                if len(f["training"]) < SELECTION_FLOOR
                and len(f["training"]) < len(f["validation"])]
               if units is not None else [])
    selection_made = not starved
    if starved:
        fewest = min(starved)
        warnings.append(_warning(
            "selection_not_made", None,
            f"No choice between configurations was made: under the grouped scheme a "
            f"selection fold trains on {fewest} rows, fewer than {SELECTION_FLOOR} and "
            "fewer than it validates on, so the fold scores cannot choose. Every fold was "
            "scored and is reported; the configurations were ranked in configuration "
            "order, and the first that has a cv_mean and fits is used."))

    # Step 11 under time order in a regression: each entity one series; a panel with
    # no entities (`group_col=False`) whose per-timestamp mean persists is warned of.
    by_entity = task_type == "regression" and time_ordered and entity is not None
    if by_entity:
        _check_one_row_per_stamp(kept_keys, entity[kept], group_col)
    panel_r = None
    if task_type == "regression" and time_ordered and entity is None and not timestamps_unique:
        r = _panel_autocorrelation(kept_keys[split["training"]], y_all[training_rows])
        if r is not None and r > PANEL_AUTOCORRELATION:
            panel_r = r

    # Step 11's baselines need no fit: scored on the holdout now, before any (D44).
    previous = previous_holdout = None
    n_without_previous = None
    if by_entity:
        # Each entity's latest row `gap + 1` distinct timestamps earlier, among the kept rows.
        previous = np.full(n_loaded, np.nan)
        previous[kept] = metrics.previous_value(y_all[kept], kept_keys, gap=gap,
                                                groups=entity[kept])
        previous_holdout = previous[holdout_rows]
        no_previous = np.isnan(previous_holdout)
        n_without_previous = int(no_previous.sum())
        # A row whose entity has no earlier row is predicted by what is known: the mean.
        previous_holdout = np.where(no_previous, float(np.mean(y_all[training_rows])),
                                    previous_holdout)
        if n_without_previous:
            warnings.append(_warning(
                "no_previous_value", None,
                f"{n_without_previous} holdout row(s) belong to an entity of {group_col!r} "
                f"with no row at least {gap + 1} timestamp(s) earlier; for them the "
                "previous-value baseline predicts the training mean."))
    elif task_type == "regression" and time_ordered:
        # The mean target of the timestamp `gap + 1` distinct timestamps earlier, over
        # the kept rows: at unique timestamps the target of the row `gap + 1` before.
        previous = np.full(n_loaded, np.nan)
        previous[kept] = metrics.previous_value(y_all[kept], kept_keys, gap=gap)
        previous_holdout = previous[holdout_rows]
    baselines, baseline_preds = holdout_baselines(
        task_type, y_all, training_rows, holdout_rows, previous_holdout=previous_holdout)
    panel_warning = None
    if panel_r is not None:
        used_name = next(b["name"] for b in baselines if b["used"])
        panel_warning = _warning(
            "autocorrelated_panel_target", target,
            f"The per-timestamp mean of {target!r} has lag-1 autocorrelation {panel_r:.2f} "
            f"over the training timestamps (above {PANEL_AUTOCORRELATION}). "
            f"Skill is measured against the baseline {used_name}. With no entity column "
            "the previous value of a row is the mean target of the timestamp before, over "
            "every series at once: if the rows are several series, declare group_col, and "
            "each series is measured against its own previous value.")

    # Step 8: the leak screen, on training rows only, over the selection folds. A column
    # the caller names as a feature keeps that role where rule 1 or 2 applies (CP12).
    roles = roles.copy()
    for record in leakage.screen(features, kinds, feature_missing, y_all, training_rows,
                                 screen_folds, screen_scored, task_type, seed, n_classes,
                                 previous=previous, previous_by_entity=by_entity):
        name = record["name"]
        if record["leak_rule"] is not None and caller_roles.get(name) == "feature":
            roles.loc[roles.index[roles["name"] == name], "leak_rule"] = record["leak_rule"]
            warnings.append(_warning(
                "leak_screen_overridden", name,
                f"{name!r} would be excluded as a suspected leak by the rule "
                f"{record['leak_rule']} on the training rows; it is kept as a feature because "
                "roles names it one. Check whether it is known before the outcome."))
        elif record["leak_rule"] is not None:
            at = roles.index[roles["name"] == name]
            roles.loc[at, "role"] = "excluded"
            roles.loc[at, "reason"] = "suspected_leak"
            roles.loc[at, "leak_rule"] = record["leak_rule"]
            del kinds[name]
            filled = ("it is filled in for one class and empty for another" if multiclass
                      else "it is filled in for one class and empty for the other")
            why = (filled
                   if record["leak_rule"] == "missing_by_class"
                   else f"on its own it predicts the target with skill {record['skill']:.3f}")
            entity_advice = (LEVELS_ENTITY_SENTENCE + " "
                             if record["leak_rule"] == "predicts_target"
                             and record.get("by_levels") else "")
            warnings.append(_warning(
                "suspected_leak", name,
                f"{name!r} is excluded as a suspected leak: {why} on the training rows. "
                + entity_advice + "Check whether it is known before the outcome."))
        elif record["warn"]:
            warnings.append(_warning(
                "strong_single_column", name,
                f"{name!r} on its own predicts the target with skill {record['skill']:.3f} "
                "on the training rows. It is kept as a feature; check that it is known "
                "before the outcome."))
        elif record["order_share"] is not None:
            warnings.append(_warning(
                "strong_single_column", name,
                f"{name!r} follows the target's order: with the training rows sorted by "
                f"it, the target moves against that order between "
                f"{100.0 * record['order_share']:.2f}% of neighbouring rows, and does not "
                "follow its own previous value as closely. It is kept as a feature; check "
                "that it is known before the outcome."))
        elif record.get("class_code") is not None:
            told = _class_text(task_info["classes"][record["class_code"]])
            warnings.append(_warning(
                "strong_single_column", name,
                f"{name!r} on its own tells class {told} from the rest with skill "
                f"{record['class_skill']:.3f} on the training rows ({record['skill']:.3f} over "
                "all classes). It is kept as a feature; check that it is known before the "
                "outcome."))
    if not kinds:
        raise errors.NoFeaturesError(
            "No feature is left after the leak screen. Excluded: "
            + _excluded_text(roles) + ".")
    features = features[list(kinds)]

    # Step 8a: holdout rows with a copy among the training rows, before anything is fitted.
    # Under `duplicates="group"` the units were formed on the features of step 5; once
    # the screen has excluded a column, one holdout row that agrees with a training row
    # in every feature that is left is enough to stop.
    n_copies = copy_share = None
    if not time_ordered:
        if duplicates == "group" and (roles["reason"] == "suspected_leak").any():
            n_alike = count_holdout_copies(features, None, training_rows, holdout_rows)
            if n_alike:
                raise errors.HoldoutCopiesError(
                    _alike_after_leak_message(n_alike, len(holdout_rows), roles))
        n_copies = count_holdout_copies(features, y_all, training_rows, holdout_rows)
        copy_share = n_copies / len(holdout_rows)
        if n_copies >= COPIES_MIN_ROWS and copy_share > COPIES_MAX_SHARE:
            if duplicates != "keep":
                raise errors.HoldoutCopiesError(
                    _copies_message(n_copies, len(holdout_rows), roles))
            warnings.append(_warning(
                "holdout_copies_kept", None,
                f"{n_copies} of the {len(holdout_rows)} holdout rows "
                f"({100.0 * copy_share:.1f}%) have a copy among the training rows; they "
                "were kept (duplicates='keep'), so the headline may be inflated by rows "
                "a model can recall."))
        bypassed = bypassed_copies_warning(features, overridden, y_all, training_rows,
                                           holdout_rows, n_copies)
        if bypassed is not None:
            warnings.append(bypassed)

    # Step 9: select by the folds inside the training rows.
    metric = metric_of(task_type, n_classes)
    greater_is_better = metric != "mse"
    seam = models.seam_in_force()
    configs = models.configurations(models.active_families(
        task_type, profile, families["names"], families["max_iter"], asked))
    left_out = _left_out_warning(profile, families["names"], seam)
    if left_out is not None:
        warnings.append(left_out)
    notes = FitNotes()
    fit_rank = None
    if time_ordered:
        # The rank of each kept row's timestamp: the order of the rows of a fit.
        fit_rank = np.zeros(n_loaded, dtype=np.int64)
        fit_rank[kept] = np.unique(kept_keys, return_inverse=True)[1].reshape(-1)
    model_records = select(configs, features, kinds, y_all, folds, scored, task_type,
                           metric, seed, n_jobs, n_classes, fit_rank=fit_rank,
                           notes=notes)

    # Steps 10 and 11: refit the chosen one on all training rows; score the holdout once.
    final = FitData(features, kinds, y_all, training_rows, holdout_rows, fit_rank)
    chosen_index, holdout_pred, chosen_estimator = None, None, None
    if selection_made:
        ranking = models.ranked_configurations(model_records, greater_is_better)
    else:
        ranking = [i for i, record in enumerate(model_records)
                   if record["status"] == "fitted" and record["cv_mean"] is not None]
    for index in ranking:
        try:
            estimator = fit_estimator(configs[index], task_type, final, seed, n_jobs, notes)
            holdout_pred = models.predict_values(estimator, final.predict_x, task_type,
                                                 n_classes)
        except errors.ProfileError:
            raise
        except Exception as exc:
            # Failing after the choice keeps the fold scores it was chosen on.
            model_records[index].update(status="failed", error=_error_text(exc))
            continue
        chosen_index, chosen_estimator = index, estimator
        break
    for record in model_records:
        if record["status"] == "failed":
            warnings.append(_warning(
                "model_failed", None,
                f"Configuration {record['config']} failed: {record['error']}"))
    for found in (_not_converged_warning(model_records, notes.reached_cap,
                                         families["max_iter"]),
                  rows_drawn_warning(notes.drew_rows)):
        if found is not None:
            warnings.append(found)
    if chosen_index is None:
        raise errors.AllModelsFailedError(
            "Every model configuration failed: " + "; ".join(
                f"{r['config']}: {r['error']}" for r in model_records))
    chosen = model_records[chosen_index]
    chosen["chosen"] = True

    y_holdout = y_all[holdout_rows]
    holdout_class_values = None
    if multiclass:
        # The headline is the mean of these: computed once, reported beside it.
        holdout_class_values = metrics.class_roc_auc(y_holdout, holdout_pred)
        score = float(np.mean(holdout_class_values))
    else:
        score = _score(metric, y_holdout, holdout_pred)
    if not np.isfinite(score):
        # A score, not a failure: the next configuration is not tried (D38, D44).
        raise errors.NonFiniteScoreError(
            f"The holdout {metric} of the chosen configuration {chosen['config']} is not "
            f"finite ({score!r}), from predictions that are finite. Likely cause: its "
            "predictions or the target values are too large for squared error.")
    if panel_warning is not None:
        warnings.append(panel_warning)
    baseline = next(b for b in baselines if b["used"])
    headline = {
        "metric": metric,
        "score": float(score),
        "model": chosen["config"],
        "baseline": baseline["name"],
        "baseline_score": float(baseline["score"]),
        "skill": metrics.skill(metric, score, baseline["score"]),
    }
    if headline["skill"] is not None and not np.isfinite(headline["skill"]):
        raise errors.NonFiniteScoreError(
            f"headline.skill is not finite ({headline['skill']!r}) from the score "
            f"{float(score)!r} and the {baseline['name']} baseline's score "
            f"{float(baseline['score'])!r}: the baseline's error is too small beside the "
            "model's for their ratio to be held.")
    if headline["skill"] is None:
        warnings.append(_warning(
            "skill_undefined", None,
            f"Skill has no value: the {baseline['name']} baseline predicts every holdout row "
            "exactly (squared error 0), so 1 - score / baseline score is undefined. The score "
            "and every baseline are reported as measured; there is no interval on skill and "
            "no p-value."))
    warnings.extend(_extreme_value_warnings(
        features, kinds, y_all, target, task_type,
        np.concatenate([training_rows, holdout_rows, gap_rows])))

    # Step 12: the interval and the p-value, from the holdout predictions alone.
    spread, spread_warnings = uncertainty.headline_uncertainty(
        metric, y_holdout, holdout_pred, baseline_preds[baseline["name"]],
        headline["skill"], profile, seed,
        holdout_keys=kept_keys[split["holdout"]] if time_ordered else None,
        holdout_groups=None if units is None else units[split["holdout"]])
    headline.update(spread)
    for code, message in spread_warnings:
        warnings.append(_warning(code, None, message))

    # Step 11: the share of each squared error that its largest row carries. A
    # statement about the result: no number above changes for it.
    largest = {key: None for key in LARGEST_ROW_KEYS}
    cv_largest = {key: None for key in LARGEST_ROW_KEYS}
    if task_type == "regression":
        holdout_order = fit_order(holdout_rows, fit_rank)
        ordered_holdout = holdout_rows[holdout_order]
        y_ordered = y_holdout[holdout_order]
        for prefix, pred in (("", holdout_pred),
                             ("baseline_", baseline_preds[baseline["name"]])):
            errors_h = metrics.squared_errors(
                y_ordered, np.asarray(pred, dtype=float)[holdout_order])
            (largest[f"{prefix}largest_row_share"],
             largest[f"{prefix}largest_row"]) = largest_row(errors_h, ordered_holdout)
        cv_largest["largest_row_share"] = chosen["largest_row_share"]
        cv_largest["largest_row"] = chosen["largest_row"]
        fold_errors, fold_rows = _fold_baseline_errors(
            baseline["name"], y_all, folds, scored, previous, fit_rank)
        (cv_largest["baseline_largest_row_share"],
         cv_largest["baseline_largest_row"]) = largest_row(fold_errors, fold_rows)
    headline.update(largest)
    warnings.extend(_largest_row_warnings(headline, cv_largest, model_records))
    if multiclass:
        per_class = np.bincount(y_holdout, minlength=n_classes)
        rarest = int(np.argmin(per_class))
        small = int(per_class[rarest]) < SMALL_HOLDOUT
        detail = (f"the rarest class ({_class_text(task_info['classes'][rarest])}) has "
                  f"{int(per_class[rarest])} holdout rows")
    elif task_type == "classification":
        rarer = int(min(y_holdout.sum(), len(y_holdout) - y_holdout.sum()))
        small = rarer < SMALL_HOLDOUT
        detail = f"the rarer class has {rarer} holdout rows"
    else:
        small = len(holdout_rows) < SMALL_HOLDOUT
        detail = f"the holdout has {len(holdout_rows)} rows"
    if small:
        warnings.append(_warning(
            "small_holdout", None,
            f"Small holdout: {detail} (fewer than {SMALL_HOLDOUT}); the score is uncertain."))

    # Step 12a: what the headline rests on. Nothing is refitted, and no number above
    # changes for it.
    positions = dict(zip(roles["name"], (int(p) for p in roles["position"])))
    statements, not_computed = state_what_the_headline_rests_on(
        chosen_estimator, configs[chosen_index], task_type, metric, final, y_holdout,
        headline, positions, seed, n_jobs, n_classes)
    floor = rests_on_floor(headline, lambda: uncertainty.standin_half_width(
        metric, y_holdout, holdout_pred, baseline_preds[baseline["name"]], profile, seed))
    headline["rests_on"] = rests_on_list(statements, positions, floor)
    headline["rests_on_floor"] = floor
    headline["class_scores"] = (class_scores(task_info, y_holdout, holdout_class_values)
                                if multiclass else None)
    for name in not_computed:
        warnings.append(_warning(
            "shuffled_score_not_computed", name,
            f"What the headline rests on could not be stated for {name!r}: the chosen "
            f"configuration {chosen['config']} raised, or predicted a value that is not "
            "finite, on the holdout with this column's holdout values shuffled. Its "
            "shuffled_score, shuffled_skill and skill_fall are null; the headline was scored "
            "before and is unchanged."))
    near = near_perfect_warning(headline, statements)
    if near is not None:
        warnings.append(near)

    # Accounting.
    scored_rows = np.concatenate([training_rows, holdout_rows])
    roles["n_imputed"] = [int(feature_missing[name][scored_rows].sum()) if name in kinds else 0
                          for name in roles["name"]]
    for key in STATEMENT_KEYS:
        roles[key] = pd.Series([statements[name][key] if name in statements else None
                                for name in roles["name"]], index=roles.index, dtype=object)
    rows = [
        {"item": "loaded", "count": n_loaded},
        {"item": "dropped_missing_target", "count": counts["dropped_missing_target"]},
        {"item": "dropped_missing_time", "count": counts["dropped_missing_time"]},
        {"item": "dropped_gap", "count": len(gap_rows)},
        {"item": "dropped_row_cap", "count": dropped_row_cap},
        {"item": "training", "count": len(training_rows)},
        {"item": "holdout", "count": len(holdout_rows)},
    ]
    if [r["item"] for r in rows] != ROWS_ITEMS or sum(r["count"] for r in rows[1:]) != n_loaded:
        raise RuntimeError(f"row accounting does not add up: {rows}")

    predictions = prediction_frame(holdout_rows, target_read.iloc[holdout_rows].to_numpy(),
                                   holdout_pred, multiclass)

    n_scored = int(sum(scored))
    validation = {
        "scheme": ("time_ordered" if time_ordered
                   else "grouped" if units is not None else "random"),
        "holdout_share": len(holdout_rows) / (len(training_rows) + len(holdout_rows)
                                              + len(gap_rows)),
        "n_folds": n_folds,
        "stratified": task_type == "classification" and not time_ordered,
        "gap": gap, "time_col": time_col, "time_form": None, "train_end": None,
        "holdout_start": None, "holdout_end": None, "n_train_timestamps": None,
        "n_holdout_timestamps": None, "timestamps_unique": None,
        "folds": [{"fold": k + 1, "training_rows": len(f["training"]),
                   "validation_rows": len(f["validation"]), "gap_rows": len(f["gap"]),
                   "scored": bool(scored[k])} for k, f in enumerate(folds)],
        "caveat": (None if time_ordered
                   else GROUPED_CAVEAT if units is not None else RANDOM_CAVEAT),
        "n_holdout_copies": n_copies,
        "holdout_copy_share": copy_share,
        "group_col": group_col,
        "n_groups_training": (
            int(len(np.unique(units[split["training"]]))) if units is not None
            else None if entity is None else int(len(np.unique(entity[training_rows])))),
        "n_groups_holdout": (
            int(len(np.unique(units[split["holdout"]]))) if units is not None
            else None if entity is None else int(len(np.unique(entity[holdout_rows])))),
        "n_holdout_without_previous": n_without_previous,
        "n_rows_same_features": n_rows_same_features,
    }
    for record in warnings:
        if (record["code"] == "date_column_undeclared" and validation["caveat"]
                and record["column"] in overridden):
            record["message"] = _kept_date_message(record["column"], validation["caveat"])
        elif record["code"] == "date_column_undeclared" and validation["caveat"]:
            record["message"] = (
                f"{record['column']!r} looks like a date and is excluded (time_col=False). "
                f"Pass it as time_col for a time-ordered split. {validation['caveat']}")
    if time_ordered:
        training_keys = kept_keys[split["training"]]
        holdout_keys = kept_keys[split["holdout"]]
        validation.update({
            "time_form": time_form,
            "train_end": _stamp_value(training_keys.max(), time_form),
            "holdout_start": _stamp_value(holdout_keys.min(), time_form),
            "holdout_end": _stamp_value(holdout_keys.max(), time_form),
            "n_train_timestamps": int(len(np.unique(training_keys))),
            "n_holdout_timestamps": int(len(np.unique(holdout_keys))),
            "timestamps_unique": bool(timestamps_unique),
        })
    document = {
        "meta": _meta(profile, seed),
        "input": {
            "source": info["source"], "kind": info["kind"], "target": target,
            "time_col": False if time_order_stated else time_col,
            "task": task, "gap": gap, "n_rows": n_loaded,
            "n_columns": int(frame.shape[1]), "duplicate_rows": duplicate_rows,
            "duplicates": duplicates, "group_col": group_arg,
            "roles": roles_in_column_order(frame, caller_roles),
            "models": list(dict.fromkeys(record["family"] for record in model_records)),
            "max_iter": families["max_iter"],
            "folds": n_folds, "params": catalogue.plain_values(asked),
        },
        "rows": rows,
        "columns": _column_records(roles),
        "task": {
            "type": task_type, "decided_by": task_info["decided_by"],
            "n_distinct": int(task_info["n_distinct"]),
            "target_dtype": loaded_dtypes[target],
            "classes": (None if task_info["classes"] is None
                        else [class_value(value) for value in task_info["classes"]]),
            "positive_class": (None if task_info["positive_class"] is None
                               else class_value(task_info["positive_class"])),
        },
        "validation": validation,
        "headline": headline,
        "baselines": baselines,
        "cv": {
            "metric": metric, "greater_is_better": greater_is_better, "n_folds": n_folds,
            "n_scored_folds": n_scored, "n_configurations": len(model_records),
            "chosen": chosen["config"], "chosen_mean": chosen["cv_mean"],
            "chosen_std": chosen["cv_std"], **cv_largest,
        },
        "models": model_records,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
    }
    return document, predictions


COLUMN_TEXT_KEYS = ("name", "dtype", "role", "kind", "reason", "leak_rule")


def _column_records(roles):
    """The `columns` records of `roles`: a text field with no value is None, never NaN.

    A text column of a frame marks a missing cell as NaN; the document says
    "does not apply" with null, and holds no number that is not finite.
    """
    records = roles.to_dict(orient="records")
    for record in records:
        for key in COLUMN_TEXT_KEYS:
            value = record.get(key)
            if not isinstance(value, str) and value is not None and pd.isna(value):
                record[key] = None
    return records


def _meta(profile, seed):
    import sklearn
    import threadpoolctl

    return {
        "tool": "predictable-professor", "schema_version": 1, "profile": profile, "seed": seed,
        "n_jobs": None,
        "versions": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "threadpoolctl": threadpoolctl.__version__,
        },
        "timing": {},
    }


__all__ = ["run", "check_arguments", "resolve_n_jobs", "select", "FitData",
           "build_features", "encode_target", "count_holdout_copies", "same_feature_sets",
           "joined_units"]
