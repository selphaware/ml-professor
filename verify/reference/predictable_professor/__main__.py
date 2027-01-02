"""python -m predictable_professor profile --data file.csv --target col --out dir"""
import argparse
import sys

from ._variant import BROKEN
from .core import FAMILY_ORDER, profile, role_value, summary
from .errors import ProfileError


def _roles_given(parser, given):
    """CP12 section 2: `--role COLUMN=ROLE`, cut at the last equals sign, as a dict.
    Refused here, exit 2: no equals sign, an empty name, a role that is not feature or
    excluded, one column given two roles. M88: cut at the first equals sign."""
    roles = {}
    for value in given or []:
        if "=" not in value:
            parser.error(f"--role {value!r}: expected COLUMN=ROLE, with ROLE feature or excluded")
        name, _, role = value.partition("=") if BROKEN == "M88" else value.rpartition("=")
        if not name:
            parser.error(f"--role {value!r}: the column's name is empty")
        if role_value(role) is None:
            parser.error(f"--role {value!r}: the role is {role!r}; it must be feature or excluded")
        role = role_value(role)
        if roles.get(name, role) != role:
            parser.error(f"--role gives column {name!r} two roles, {roles[name]} and {role}")
        roles[name] = role
    return roles


class _Once(argparse.Action):
    """CP13 2.3 (after the review): `--models` is given once. A command line that holds it
    twice is refused at parsing, exit 2, where the last would otherwise win in silence."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, "_models_seen", False):
            parser.error(f"{option_string} is given twice: name every family in one "
                         f"{option_string}, separated by commas")
        namespace._models_seen = True
        setattr(namespace, self.dest, values)


def _models_given(parser, value):
    """CP13 2.3: `--models NAME[,NAME...]` as a list of names, or None when not given.
    Refused here, exit 2: an empty value, an empty item, a name that is not one of the
    five families. A name given twice is one statement; the order is the function's."""
    if value is None:
        return None
    if not value:
        parser.error("--models is empty: name one family or more of " + ",".join(FAMILY_ORDER))
    names = value.split(",")
    for name in names:
        if not name:
            parser.error(f"--models {value!r} has an empty item: names are separated by one "
                         "comma, with no spaces")
        if name not in FAMILY_ORDER:
            parser.error(f"--models names {name!r}, which is no family: the families are "
                         + ",".join(FAMILY_ORDER))
    return names


def _plain(word):
    """CP17: one value of `--param` as Python has it."""
    if word.lower() in ("none", "true", "false"):
        return {"none": None, "true": True, "false": False}[word.lower()]
    for number in (int, float):
        try:
            return number(word)
        except ValueError:
            pass
    return word


def _params_given(parser, said):
    """CP17: every `--param FAMILY.PARAMETER=VALUES` as `{family: {parameter: value}}`, or
    None. VALUES is one value, values separated by commas, `min:max:step` or `min:max:xN`.
    Another form, or a parameter given twice, is refused here, exit 2. M129: the last of two
    is kept."""
    asked = {}
    for text in said or []:
        head, _, values = text.partition("=")
        family, _, name = head.partition(".")
        if not family or not name or not values:
            parser.error(f"--param {text!r} is not FAMILY.PARAMETER=VALUES")
        if name in asked.setdefault(family, {}) and BROKEN != "M129":
            parser.error(f"--param gives {family}.{name} twice")
        if ":" in values:
            ends = values.split(":")
            if len(ends) != 3:
                parser.error(f"--param {text!r}: a range is MIN:MAX:STEP or MIN:MAX:xTIMES")
            by = "times" if ends[2][:1] in ("x", "X") else "step"
            read = [_plain(ends[0]), _plain(ends[1]),
                    _plain(ends[2][1:] if by == "times" else ends[2])]
            if any(isinstance(v, (bool, str)) or v is None for v in read):
                parser.error(f"--param {text!r}: a range is of numbers")
            asked[family][name] = {"min": read[0], "max": read[1], by: read[2]}
        else:
            words = values.split(",")
            if "" in words:
                parser.error(f"--param {text!r} has an empty item")
            asked[family][name] = [_plain(w) for w in words]
    return asked or None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="predictable_professor",
                                     description="Measure how predictable a target column is.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("profile", help="profile one table")
    p.add_argument("--data", required=True, help="path to a CSV file")
    p.add_argument("--target", required=True, help="name of the target column")
    p.add_argument("--out", required=True, help="folder for profile.json and predictions.csv")
    p.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    # D63: one of each pair is needed. Neither group is `required` for argparse: a
    # missing pair is the function's own named error, exit 3, with its message.
    when = p.add_mutually_exclusive_group()
    when.add_argument("--time-col", default=None,
                      help="the time column: the holdout is then the latest rows. This or "
                           "--no-time-order is needed")
    when.add_argument("--no-time-order", action="store_true",
                      help="state that the order of the rows in time does not matter "
                           "(time_col=False): the rows are split at random")
    p.add_argument("--gap", type=int, default=0)
    p.add_argument("--profile", default="full", choices=["full", "fast"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--duplicates", default="error", choices=["error", "keep", "group"],
                   help="what to do when holdout rows have copies among the training rows "
                        "and there is no time order: stop (error, the default), run (keep), "
                        "or keep the rows that agree in every feature column on one side of "
                        "the split (group)")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--group-col", default=None,
                     help="the entity column: the rows of one entity stay on one side of the "
                          "split, or under time order have their own previous value. This or "
                          "--no-entities is needed")
    who.add_argument("--no-entities", action="store_true",
                     help="state that no rows belong together (group_col=False)")
    p.add_argument("--role", action="append", default=None, metavar="COLUMN=ROLE",
                   help="override the role step 5 gives a column: feature or excluded. Any "
                        "number of times")
    p.add_argument("--models", default=None, metavar="NAME[,NAME...]", action=_Once,
                   help="the model families to run, separated by commas: "
                        + ", ".join(FAMILY_ORDER) + ". The default is the profile's own set")
    p.add_argument("--max-iter", type=int, default=1000, metavar="N",
                   help="the iteration cap of the logistic regression and of the network "
                        "(default 1000)")
    p.add_argument("--folds", type=int, default=5, metavar="N",
                   help="how many folds of the training rows compare the models, 2 to 20 "
                        "(default 5)")
    p.add_argument("--param", action="append", default=None, metavar="FAMILY.PARAMETER=VALUES",
                   help="set a parameter of a family that runs: one value, several separated "
                        "by commas, or a range MIN:MAX:STEP or MIN:MAX:xTIMES")
    args = parser.parse_args(argv)
    roles = _roles_given(p, args.role)
    params = _params_given(p, args.param)
    models = _models_given(p, args.models)
    try:
        result = profile(args.data, args.target, task=args.task,
                         time_col=False if args.no_time_order else args.time_col,
                         gap=args.gap, profile=args.profile, seed=args.seed,
                         out_dir=args.out, n_jobs=args.n_jobs, duplicates=args.duplicates,
                         group_col=False if args.no_entities else args.group_col,
                         roles=roles, models=models, max_iter=args.max_iter,
                         folds=args.folds, params=params)
    except ProfileError as exc:
        print(f"error: {exc.code}: {exc}", file=sys.stderr)
        return 3
    print(summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
