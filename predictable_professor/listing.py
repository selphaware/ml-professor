"""What `params` may set, as a table and as plain data for a form (spec 4.1.1)."""
import pandas as pd

from predictable_professor import models, sarima
from predictable_professor import params as catalogue
from predictable_professor import series as engine

COLUMNS = ["family", "task", "param", "default", "takes", "what"]
DEFAULT_FOLDS = {"profile": 5, "forecast": engine.N_FOLDS}


def _specs(ahead):
    """`(family, task, param)` in the order of the families and of their parameters."""
    for family, tasks in (catalogue.FORECAST if ahead else catalogue.PROFILE).items():
        for task, specs in tasks.items():
            for spec in specs:
                yield family, task, spec


def _default(spec):
    text = catalogue.shown(spec.default)
    if spec.seasonal is None or spec.seasonal == spec.default:
        return text
    return f"{text}, or {catalogue.shown(spec.seasonal)} with a season"


def _in_one_order(parts):
    """`[(task, param)]` of `{task: params}`: one list in which every task keeps its own
    order, a parameter that is the same in both standing once, under "any"."""
    if len(parts) == 1:
        return [(task, spec) for task, specs in parts.items() for spec in specs]
    left = {task: list(specs) for task, specs in parts.items()}
    first, second = left.values()
    merged = []
    for shared in [spec for spec in first if spec in second] + [None]:
        for task, specs in left.items():
            while specs and specs[0] != shared:
                merged.append((task, specs.pop(0)))
        if shared is not None:
            merged.append(("any", shared))
            first.pop(0), second.pop(0)
    return merged


def table(ahead=False):
    """One row for each parameter; a parameter that is the same in both tasks has one row."""
    return pd.DataFrame([{
        "family": family, "task": task, "param": spec.name,
        "default": _default(spec), "takes": spec.takes(), "what": spec.what,
    } for family, parts in (catalogue.FORECAST if ahead else catalogue.PROFILE).items()
        for task, spec in _in_one_order(parts)], columns=COLUMNS)


def _usual(family, task, ahead):
    """The settings a family runs when none of its parameters is set, as plain data."""
    if not ahead:
        return [models.written(s) for s in models.usual_settings(family, task)]
    if family == "sarima":
        return {"no season": sarima.grid(1), "season": sarima.grid(12)}
    return [models.written(s) for s in engine._GRIDS.get(family, [{}])]


def as_data(ahead=False):
    """The catalogue as plain data, for a program that draws a form: for each family and task
    the parameters, each with its default, its values and its bounds, and the usual settings.
    It holds nothing that JSON cannot."""
    found = {}
    for family, task, spec in _specs(ahead):
        part = found.setdefault(family, {}).setdefault(
            task, {"usual": _usual(family, task, ahead), "params": []})
        part["params"].append({
            "name": spec.name, "default": _plain(spec.default), "what": spec.what,
            "takes": spec.takes(), "main": spec.main,
            "whole": None if spec.whole is None else list(spec.whole),
            "number": None if spec.number is None else {
                "low": spec.number[0], "high": spec.number[1],
                "above": spec.above, "below": spec.below},
            "words": list(spec.words), "none": spec.none, "yes_no": spec.yes_no,
            "sequence": None if spec.sequence is None else list(spec.sequence),
            "with_a_season": _plain(spec.seasonal)})
    return found


def _plain(value):
    return list(value) if isinstance(value, tuple) else value


__all__ = ["table", "as_data"]
