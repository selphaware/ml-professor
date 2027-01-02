"""Command line (spec 2.2, 12.7): a thin wrapper over `profile()` and `forecast()`.

Exit codes: 0 finished, 2 unparsed command line (argparse), 3 a named error.
Each call says whether the rows are ordered in time (--time-col or
--no-time-order) and whether rows belong together (--group-col or
--no-entities); a pair left out passes None, and the run stops as profile() does.
"""
import argparse
import sys

from predictable_professor import errors
from predictable_professor import params as catalogue

ROLES = ("feature", "excluded")
FAMILIES = tuple(catalogue.PROFILE)
FORECAST_FAMILIES = tuple(catalogue.FORECAST)


def _families(value, families=FAMILIES):
    """`--models NAME[,NAME...]`: family names separated by commas, as a list in the
    order given; an empty value, an empty item or a name that is no family is refused."""
    if value == "":
        raise argparse.ArgumentTypeError("the value is empty; name at least one family")
    names = value.split(",")
    for name in names:
        if name == "":
            raise argparse.ArgumentTypeError(
                f"{value!r} holds an empty item; separate names by single commas, "
                "with no spaces")
        if name not in families:
            raise argparse.ArgumentTypeError(
                f"{name!r} is no model family; the families are " + ", ".join(families))
    return list(dict.fromkeys(names))


def _forecast_families(value):
    """`--models` of the forecast command, which has `sarima` and `predalpha` as well."""
    return _families(value, FORECAST_FAMILIES)


def _role(value):
    """One `--role COLUMN=ROLE`, cut at its last equals sign: `(column, role)`."""
    column, equals, role = value.rpartition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"{value!r} has no '='; write COLUMN=ROLE")
    if not column:
        raise argparse.ArgumentTypeError(f"{value!r} names no column; write COLUMN=ROLE")
    if role not in ROLES:
        raise argparse.ArgumentTypeError(
            f"{value!r}: the role must be 'feature' or 'excluded'; got {role!r}")
    return column, role


def _param(value):
    """One `--param FAMILY.PARAMETER=VALUES`: `(family, parameter, value)`."""
    try:
        return catalogue.read_text(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _params(given, parser):
    """The `--param` options as `{family: {parameter: value}}`, or None; one given twice is
    refused."""
    if not given:
        return None
    params = {}
    for family, name, value in given:
        if name in params.setdefault(family, {}):
            parser.error(f"argument --param: {family}.{name} is given twice; give its values "
                         "together, separated by commas")
        params[family][name] = value
    return params


def _add_settings(run, folds, families):
    """`--folds` and `--param`, which both commands take."""
    run.add_argument("--folds", type=int, default=folds, metavar="N",
                     help="how many cross-validation folds of the training rows compare the "
                          f"models, 2 to 20 (default: {folds})")
    run.add_argument("--param", action="append", type=_param, default=[],
                     metavar="FAMILY.PARAMETER=VALUES",
                     help="set a parameter of a family that runs (" + ", ".join(families)
                          + "): one value, several (svm.C=0.1,1,10), or a range "
                          "(forest.n_estimators=100:500:100 by steps, svm.gamma=0.001:1:x10 "
                          "multiplied). Any number of times; every combination runs. The "
                          "params command lists them")


class _GivenOnce(argparse.Action):
    """Stores the option's value; the option given a second time is refused."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"argument {option_string}: given more than once; give it once")
        setattr(namespace, self.dest, values)


def _roles(pairs, parser):
    """The `--role` options as a mapping, or None; a column given two roles is refused."""
    if not pairs:
        return None
    roles = {}
    for column, role in pairs:
        if roles.get(column, role) != role:
            parser.error(f"argument --role: {column!r} is given two roles, "
                         f"{roles[column]!r} and {role!r}")
        roles[column] = role
    return roles


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m predictable_professor",
        description="Measure how predictable one target column of one table is.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("profile", help="profile one target column")
    run.add_argument("--data", required=True, metavar="FILE.csv",
                     help="the table, as a CSV file")
    run.add_argument("--target", required=True, metavar="COLUMN",
                     help="the target column")
    run.add_argument("--out", required=True, metavar="FOLDER",
                     help="folder for profile.json and predictions.csv")
    run.add_argument("--task", default="auto",
                     choices=["auto", "classification", "regression"],
                     help="the task (default: auto)")
    time_order = run.add_mutually_exclusive_group()
    time_order.add_argument("--time-col", default=None, metavar="COLUMN",
                            help="the time column; enables the time-ordered scheme. One "
                                 "of --time-col and --no-time-order is needed")
    time_order.add_argument("--no-time-order", action="store_true",
                            help="state that the order of the rows in time does not "
                                 "matter: split at random even when a column holds dates. "
                                 "One of --time-col and --no-time-order is needed")
    run.add_argument("--gap", type=int, default=0, metavar="N",
                     help="whole timestamps between training and holdout (default: 0)")
    run.add_argument("--profile", default="full", choices=["full", "fast"],
                     help="full or fast (default: full). fast keeps at most 2,000 "
                          "usable rows: the latest whole timestamps under --time-col; "
                          "whole entities under --group-col, always every entity of a "
                          "quarter or more of the rows, and it stops with "
                          "fast_profile_group_too_large when it cannot")
    run.add_argument("--seed", type=int, default=0, metavar="N",
                     help="the random seed (default: 0)")
    run.add_argument("--n-jobs", type=int, default=-1, metavar="N",
                     help="threads; -1 for every core (default: -1)")
    run.add_argument("--duplicates", default="error", choices=["error", "keep", "group"],
                     help="rows that are copies of one another (no time column): stop when "
                          "holdout rows have copies among the training rows (error), go "
                          "ahead with a warning (keep), or keep together the rows that agree "
                          "in every feature column, whatever their targets, so that no "
                          "combination of feature values is on both sides of the split or "
                          "in two folds (group) (default: error)")
    entities = run.add_mutually_exclusive_group()
    entities.add_argument("--group-col", default=None, metavar="COLUMN",
                          help="the entity column: the rows of one entity (a customer, a "
                               "patient, a device) are kept together. One of --group-col "
                               "and --no-entities is needed")
    entities.add_argument("--no-entities", action="store_true",
                          help="state that no rows belong to one entity. One of "
                               "--group-col and --no-entities is needed")
    run.add_argument("--role", action="append", type=_role, default=[],
                     metavar="COLUMN=ROLE",
                     help="override a column's role: feature or excluded; any number of "
                          "times. The value is cut at its last '='")
    run.add_argument("--models", type=_families, default=None, action=_GivenOnce,
                     metavar="NAME[,NAME...]",
                     help="the model families that run, separated by commas: "
                          + ", ".join(FAMILIES) + " (default: the profile's own, "
                          "linear,forest,boosting under full and linear,tree under fast). "
                          "fast has linear and tree only")
    run.add_argument("--max-iter", type=int, default=1000, metavar="N",
                     help="the iteration cap of the logistic regression, the lasso and the "
                          "network (default: 1000)")
    _add_settings(run, 5, FAMILIES)
    _add_forecast(commands)
    listing = commands.add_parser(
        "params", help="list the parameters --param may set",
        description="List every parameter --param may set: its default, the values it takes "
                    "and what it does.")
    listing.add_argument("--forecast", action="store_true",
                         help="those of the forecast command (default: of profile)")
    listing.add_argument("--family", default=None, choices=FORECAST_FAMILIES, metavar="NAME",
                         help="one family alone")
    return parser


def _add_forecast(commands):
    run = commands.add_parser(
        "forecast", help="predict the next values of one target column",
        description="Predict the next values of one target column, and measure how good such "
                    "predictions were on the latest quarter of the series.")
    run.add_argument("--data", required=True, metavar="FILE.csv",
                     help="the table, as a CSV file")
    run.add_argument("--target", required=True, metavar="COLUMN",
                     help="the column to predict; numbers")
    run.add_argument("--time-col", required=True, metavar="COLUMN",
                     help="the column that orders the rows")
    run.add_argument("--steps", type=int, default=1, metavar="N",
                     help="how many rows ahead to predict, 1 to 60 (default: 1)")
    run.add_argument("--out", required=True, metavar="FOLDER",
                     help="folder for forecast.json, forecast.csv and backtest.csv (and "
                          "how_far.csv with predalpha)")
    season = run.add_mutually_exclusive_group()
    season.add_argument("--season", type=int, default=None, metavar="N",
                        help="rows in one season, such as 12 for months (default: worked "
                             "out from the timestamps)")
    season.add_argument("--no-season", action="store_true",
                        help="state that the series has no season")
    run.add_argument("--group-col", default=None, metavar="COLUMN",
                     help="the column that tells up to 5 series apart; each is predicted on "
                          "its own (default: the table is one series)")
    run.add_argument("--role", action="append", type=_role, default=[],
                     metavar="COLUMN=ROLE",
                     help="override a column's role: feature or excluded; any number of times")
    run.add_argument("--models", type=_forecast_families, default=None, action=_GivenOnce,
                     metavar="NAME[,NAME...]",
                     help="the model families that run, separated by commas: "
                          + ", ".join(FORECAST_FAMILIES)
                          + " (default: linear,forest,boosting,sarima)")
    run.add_argument("--max-iter", type=int, default=1000, metavar="N",
                     help="the iteration cap of the lasso, sarima and the network (default: "
                          "1000)")
    _add_settings(run, 3, FORECAST_FAMILIES)
    run.add_argument("--seed", type=int, default=0, metavar="N",
                     help="the random seed (default: 0)")
    run.add_argument("--n-jobs", type=int, default=-1, metavar="N",
                     help="threads; -1 for every core (default: -1)")


def main(argv=None):
    """Run the command line and return its exit code."""
    from predictable_professor import profile

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "params":
        return _list_params(args)
    roles, params = _roles(args.role, parser), _params(args.param, parser)
    if args.command == "forecast":
        return _forecast(args, roles, params)
    time_col = False if args.no_time_order else args.time_col
    group_col = False if args.no_entities else args.group_col
    try:
        result = profile(
            args.data, args.target, task=args.task, time_col=time_col,
            gap=args.gap, profile=args.profile, seed=args.seed,
            out_dir=args.out, n_jobs=args.n_jobs, duplicates=args.duplicates,
            group_col=group_col, roles=roles, models=args.models,
            max_iter=args.max_iter, folds=args.folds, params=params,
        )
    except errors.ProfileError as exc:
        print(f"error: {exc.code}: {exc}", file=sys.stderr)
        return 3
    print(_summary(result.to_dict(), args.out))
    return 0


def _list_params(args):
    """The params command: one block for each family, one line for each parameter."""
    from predictable_professor import model_params

    table = model_params(ahead=args.forecast)
    if args.family is not None:
        table = table[table["family"] == args.family]
        if table.empty:
            print(f"{args.family} belongs to the forecast command: add --forecast",
                  file=sys.stderr)
            return 2
    tasks = {"any": "", "classification": " (classes)", "regression": " (numbers)"}
    for family, rows in table.groupby("family", sort=False):
        print(family)
        for row in rows.to_dict("records"):
            only = "" if args.forecast else tasks[row["task"]]
            print(f"  {row['param']}{only} = {row['default']}: {row['what']} Takes "
                  f"{row['takes']}.")
    return 0


def _forecast(args, roles, params):
    """The forecast command. Returns the exit code."""
    from predictable_professor import forecast

    try:
        result = forecast(
            args.data, args.target, args.time_col, steps=args.steps,
            season=False if args.no_season else args.season, group_col=args.group_col,
            roles=roles, models=args.models, max_iter=args.max_iter, seed=args.seed,
            out_dir=args.out, n_jobs=args.n_jobs, folds=args.folds, params=params)
    except errors.ProfileError as exc:
        print(f"error: {exc.code}: {exc}", file=sys.stderr)
        return 3
    print(_forecast_summary(result.to_dict(), args.out))
    return 0


_VERDICTS = {"yes": "better than the best simple guess",
             "unclear": "not clearly better than the best simple guess",
             "no": "no better than the best simple guess"}


def _forecast_summary(document, out_dir):
    """Plain lines: each series, its skill, its forecast, the warnings and the files."""
    lines = []
    for series in document["series"]:
        headline = series["headline"]
        name = "" if series["name"] is None else f"series {series['name']!r}: "
        season = f"season {series['season']}" if series["season"] > 1 else "no season"
        lines.append(f"{name}{series['n_rows']} rows, {series['spacing']}, {season}; "
                     f"{series['holdout_rows']} held out")
        if headline["skill"] is None:
            lines.append(f"  skill: none with {headline['model']}")
        else:
            spread = ("" if headline["skill_low"] is None else
                      f" (95%: {_number(headline['skill_low'])} to "
                      f"{_number(headline['skill_high'])})")
            lines.append(f"  skill {_number(headline['skill'])}{spread} with "
                         f"{headline['model']}: {_VERDICTS[headline['beats_simple_guess']]}")
        setting = _setting_line(document, headline["model"], series["models"])
        if setting is not None:
            lines.append("  " + setting)
        for row in series["forecast"]:
            when = ("" if row["time"] is None
                    else " " + str(row["time"]).removesuffix("T00:00:00"))
            lines.append(f"  step {row['step']}{when}: {_number(row['forecast'])} "
                         f"({_number(row['low'])} to {_number(row['high'])})")
        lines += _how_far_lines(series.get("how_far"))
    lines.append(f"warnings: {len(document['warnings'])}")
    for warning in document["warnings"]:
        where = f" [{warning['column']}]" if warning["column"] is not None else ""
        lines.append(f"  {warning['code']}{where}: {' '.join(str(warning['message']).split())}")
    files = "forecast.json, forecast.csv and backtest.csv"
    if any(series.get("how_far") for series in document["series"]):
        files = "forecast.json, forecast.csv, backtest.csv and how_far.csv"
    lines.append(f"wrote {files} to {out_dir}")
    return "\n".join(lines)


def _how_far_lines(far):
    """What PredAlpha said of the size of the next row's change, where it ran."""
    if not far:
        return []
    unit = "%" if far["change"] == "percent" else ""
    scale = 100.0 if far["change"] == "percent" else 1.0
    nxt = far["next"]
    if far["skill"] is None:
        said = "  how far (predalpha), next row: skill has no value"
    else:
        spread = ("" if far["skill_low"] is None else
                  f" (95%: {_number(far['skill_low'])} to {_number(far['skill_high'])})")
        said = (f"  how far (predalpha), next row: skill {_number(far['skill'])}{spread}: "
                f"{_VERDICTS[far['beats_simple_guess']]}")
    return [said,
            f"    expected size {_number(scale * nxt['size'])}{unit}; nine in ten between "
            f"{_number(nxt['low'])} and {_number(nxt['high'])}; its range held "
            f"{_number(100 * far['inside'])}% of the held-out rows"]


def _number(value):
    return "n/a" if value is None else f"{value:.6g}"


def _setting_line(document, chosen, records):
    """The setting the folds chose of a family the caller set parameters of, and of how many;
    None for a family left at its usual settings, and for a simple guess."""
    record = next(r for r in records if r["config"] == chosen)
    family, setting = record["family"], dict(record["params"])
    if family not in (document["input"].get("params") or {}):
        return None
    said = []
    if "order" in setting:                      # a SARIMA, as its orders are usually written
        *seasonal, season = setting.pop("seasonal_order")
        said.append(f"{tuple(setting.pop('order'))}"
                    + (f"{tuple(seasonal)} with a season of {season}" if season else ""))
    said += [f"{name} {catalogue.shown(value)}" for name, value in setting.items()]
    tried = []                                  # a forecast runs one setting with and without columns
    for other in records:
        if other["family"] == family and other["params"] not in tried:
            tried.append(other["params"])
    count = f"one of {len(tried)} tried for" if len(tried) > 1 else "as set for"
    return f"setting: {', '.join(said)} ({count} {family})"


def _rests_on_line(headline):
    """One line for what the headline rests on (step 12a): the floor, and each listed
    column in quotes with its fall; `none` for an empty list."""
    floor = headline.get("rests_on_floor")
    listed = headline.get("rests_on") or []
    if floor is None:
        head = "rests on (no floor: skill has no value)"
    else:
        head = f"rests on (columns whose skill falls by at least {_number(floor)} shuffled)"
    if not listed:
        return f"{head}: none"
    return f"{head}: " + ", ".join(
        f"{entry['column']!r} {_number(entry['skill_fall'])}" for entry in listed)


def _per_class_line(class_scores):
    """Three or more classes: the lowest and the highest class's ROC AUC against the
    rest, the first in class order among equals."""
    scores = [record["score"] for record in class_scores]
    lowest = class_scores[scores.index(min(scores))]
    highest = class_scores[scores.index(max(scores))]
    return (f"per class: lowest {lowest['class']!r} {_number(lowest['score'])}, "
            f"highest {highest['class']!r} {_number(highest['score'])}")


def _summary(document, out_dir):
    """Plain lines: the task, the rows, the headline, its spread, each warning, the files."""
    headline = document["headline"]
    rows = {record["item"]: record["count"] for record in document["rows"]}
    if headline["skill"] is None:
        skill_text = "none (see skill_undefined)"
    else:
        skill_text = _number(headline["skill"])
    lines = [
        f"task: {document['task']['type']} ({document['task']['decided_by']}), "
        f"scheme: {document['validation']['scheme']}",
        f"rows: {rows['loaded']} loaded, {rows['training']} training, "
        f"{rows['holdout']} holdout",
        f"headline: {headline['metric']} {_number(headline['score'])} with "
        f"{headline['model']}; baseline {headline['baseline']} "
        f"{_number(headline['baseline_score'])}; skill {skill_text}",
    ]
    setting = _setting_line(document, headline["model"], document["models"])
    if setting is not None:
        lines.append(setting)
    if headline.get("class_scores"):
        lines.append(_per_class_line(headline["class_scores"]))
    if headline["interval_method"] is None:
        lines.append(f"interval: none: {headline['interval_reason']}")
    else:
        level = f"{100 * headline['interval_level']:g}%"
        lines.append(
            f"interval ({level}, {headline['interval_method']}): score "
            f"{_number(headline['interval_low'])} to {_number(headline['interval_high'])}")
        if headline["skill_low"] is None:
            lines.append("interval on skill: none (see the warnings)")
        else:
            lines.append(f"interval on skill: {_number(headline['skill_low'])} to "
                         f"{_number(headline['skill_high'])}")
    if headline["p_value"] is None:
        lines.append(f"p-value: none: {headline['p_value_reason']}")
    else:
        lines.append(f"p-value: {_number(headline['p_value'])} "
                     f"({headline['n_permutations']} shuffles)")
    lines.append(_rests_on_line(headline))
    lines.append(f"warnings: {len(document['warnings'])}")
    for warning in document["warnings"]:
        where = f" [{warning['column']}]" if warning["column"] is not None else ""
        message = " ".join(str(warning["message"]).split())
        lines.append(f"  {warning['code']}{where}: {message}")
    lines.append(f"wrote profile.json and predictions.csv to {out_dir}")
    return "\n".join(lines)
