"""The `predalpha` family of `forecast()`: the next change of a series, and how far it will
be (spec 13.10; D103 to D107).

PredAlpha reads changes, not levels, one row at a time: it says what it expects of the next
row, is handed that row, and learns from it. So one walk through a series gives the forecast
made from every origin, each from the rows up to it and no other.
"""
import numpy as np

WARMUP = 120                # changes PredAlpha must have seen before it says anything
PERCENT, DIFFERENCE = "percent", "difference"
RANGE_LEVEL = 0.9           # what PredAlpha's own low and high are made to hold
N_GROUPS = 5
SHORT, LONG, LONG_AT_LEAST = 20, 250, 60    # rows the simple guesses of size look back on
FADE = 0.06                 # the weight of the latest row in the fading average (EWMA 0.94)
LARGEST_POT = 700.0         # a pot is written as a number: e**700 is the largest one kept
SIZE_GUESSES = ("last_change", "last_20", "last_250", "all_before", "fading_average")
HOW_FAR_KEYS = ["series", "origin_row", "row", "time", "y_true", "change", "expected_change",
                "size", "simple_size", "low", "high"]

LIMITATIONS = [
    "PredAlpha goes on learning through the holdout: each forecast is made from the rows "
    "before it alone, but the other models are fitted once, before the holdout begins.",
    "How far is measured for the next row only, however many steps were asked for.",
    "PredAlpha is early research, built for prices. Nothing here is investment advice.",
]


def load():
    """Import PredAlpha, before the run limits its threads."""
    import predalpha  # noqa: F401


def kind_of_change(y, cut):
    """Percent where every training value is above zero, the plain difference otherwise."""
    return PERCENT if float(np.min(y[:cut])) > 0 else DIFFERENCE


def changes_of(y, kind):
    """`changes[k]` is the change from row k to row k + 1."""
    y = np.asarray(y, dtype=float)
    return y[1:] / y[:-1] - 1.0 if kind == PERCENT else np.diff(y)


class Moves:
    """What PredAlpha said from every origin of one series. Entry t of each array was made
    from the rows up to t, and is about row t + 1; it is not a number before the warm-up."""

    def __init__(self, y, cut, given=None):
        from predalpha import PredAlpha, Settings

        self.y = np.asarray(y, dtype=float)
        self.kind = kind_of_change(self.y, cut)
        if self.kind == PERCENT and float(np.min(self.y)) <= 0:
            raise ValueError(
                "the training rows are all above zero, so changes are read as percentages, and "
                "a later value is zero or below it, where a percentage has no meaning")
        self.changes = changes_of(self.y, self.kind)
        n = len(self.y)
        self.said = np.full((n, 4), np.nan)     # expected change, size, low, high
        model = PredAlpha(["market"], settings=Settings(**(given or {})), questions=())
        for origin in range(n):
            if origin:
                model.update(self.changes[origin - 1:origin])
            said = model.forecast()
            size = said.scenarios.average(np.abs)[0]
            self.said[origin] = said.change[0], size, said.low[0], said.high[0]
        self.expected, self.size, self.low, self.high = self.said.T
        self.direction_pot = float(np.exp(min(model.pot.log_best, LARGEST_POT)))
        self.size_pot = float(np.exp(min(model.size_model.pot.log_best, LARGEST_POT)))

    def ready(self, origins):
        """Whether everything it said from each of `origins` is a number."""
        return bool(np.all(np.isfinite(self.said[origins])))

    def values(self, origins, steps):
        """`(origins, steps)` values: the expected change of the next row, carried on."""
        origins, steps = np.asarray(origins), np.asarray(steps, dtype=float)
        if not self.ready(origins):
            raise ValueError(
                f"PredAlpha says nothing until it has seen more than {WARMUP} changes, or where "
                f"the series does not move; the first row asked of it here is row "
                f"{int(origins.min())}")
        latest, expected = self.y[origins][:, None], self.expected[origins][:, None]
        if self.kind == PERCENT:
            return latest * (1.0 + expected) ** steps[None, :]
        return latest + expected * steps[None, :]

    def level(self, origin, change):
        """A change after `origin` as the value it leads to."""
        return float(self.y[origin] * (1.0 + change) if self.kind == PERCENT
                     else self.y[origin] + change)


def simple_sizes(sizes):
    """`{name: guesses}` of each row's size from the sizes before it: the last one, the mean
    of the latest 20, of the latest 250, of all, and an average in which older rows fade.
    Entry k is a guess of `sizes[k]`; it is not a number where too few rows came before."""
    sizes = np.asarray(sizes, dtype=float)
    n = len(sizes)
    guesses = {name: np.full(n, np.nan) for name in SIZE_GUESSES}
    total = np.concatenate([[0.0], np.cumsum(sizes)])
    variance = ratio_sum = 0.0
    ratios = 0
    for k in range(1, n):
        guesses["last_change"][k] = sizes[k - 1]
        if k >= SHORT:
            guesses["last_20"][k] = (total[k] - total[k - SHORT]) / SHORT
        if k >= LONG_AT_LEAST:
            start = max(0, k - LONG)
            guesses["last_250"][k] = (total[k] - total[start]) / (k - start)
            guesses["all_before"][k] = total[k] / k
        # The fading average is of squares; the mean ratio so far turns it into a size.
        variance = sizes[0] ** 2 if k == 1 else (1 - FADE) * variance + FADE * sizes[k - 1] ** 2
        spread = float(np.sqrt(variance))
        if ratios >= LONG_AT_LEAST and spread > 0:
            guesses["fading_average"][k] = spread * ratio_sum / ratios
        if spread > 0:
            ratio_sum, ratios = ratio_sum + sizes[k] / spread, ratios + 1
    return guesses


def closest_in_size(walks, first, cut):
    """The name of the walk whose expected sizes came closest, in mean squared error, to the
    sizes of the changes from row `first` up to row `cut`, all before the holdout; the first
    among equals. `walks` is `{name: Moves}`."""
    def error(moves):
        origins = np.arange(first - 1, cut - 1)
        if not moves.ready(origins):
            return np.inf
        return float(np.mean((moves.size[origins] - np.abs(moves.changes[origins])) ** 2))

    return min(walks, key=lambda name: error(walks[name]))


def how_far(moves, plan, rows, at, next_time, name, seed, interval, verdict,
            config="predalpha-0"):
    """The record of `how_far` for one series, and the lines of `how_far.csv`; neither where
    PredAlpha said nothing of some holdout row. `at` gives the time of a row of the series as
    the output writes it.

    Every holdout row is predicted from the row before it. The size PredAlpha expected is set
    against the size that came, and against the best of five simple guesses of it on the same
    rows; its own low and high against the share of the rows they held.
    """
    import pandas as pd

    if not moves.ready(np.arange(plan.cut - 1, plan.n_rows)):
        return None, None                               # nothing said of a held-out row
    held = np.arange(plan.cut, plan.n_rows)             # the rows predicted
    origins = held - 1
    change = moves.changes[origins]                     # the change that led to each
    actual, said = np.abs(change), moves.size[origins]
    guesses = {key: values[origins] for key, values in simple_sizes(np.abs(moves.changes)).items()}
    known = [key for key in SIZE_GUESSES if np.all(np.isfinite(guesses[key]))]
    errors = {key: float(np.mean((guesses[key] - actual) ** 2)) for key in known}
    best = min(known, key=lambda key: errors[key])      # the first among equals
    model_error = float(np.mean((said - actual) ** 2))
    skill = None if errors[best] <= 0 else float(1.0 - model_error / errors[best])
    between, reason = (None, "No interval: skill has no value.") if skill is None else interval(
        ((said - actual) ** 2)[:, None], ((guesses[best] - actual) ** 2)[:, None], 1, seed)

    inside = (change >= moves.low[origins]) & (change <= moves.high[origins])
    order = np.argsort(np.argsort(said, kind="stable"), kind="stable")
    group = order * N_GROUPS // len(held)
    last = plan.n_rows - 1
    record = {
        "model": config, "change": moves.kind, "n_rows": len(held),
        "skill": skill, "skill_low": between[0] if between else None,
        "skill_high": between[1] if between else None, "interval_level": 0.95,
        "interval_reason": reason, "beats_simple_guess": verdict(None, skill, between),
        "rmse": float(np.sqrt(model_error)), "simple_guess": best,
        "simple_rmse": float(np.sqrt(errors[best])),
        "simple_rmses": {key: float(np.sqrt(errors[key])) for key in known},
        "range_level": RANGE_LEVEL, "inside": float(np.mean(inside)),
        "groups": [{"group": g + 1, "n_rows": int(np.sum(group == g)),
                    "predicted": float(np.mean(said[group == g])),
                    "actual": float(np.mean(actual[group == g]))} for g in range(N_GROUPS)],
        "next": {
            "time": next_time, "expected_change": float(moves.expected[last]),
            "size": float(moves.size[last]), "low_change": float(moves.low[last]),
            "high_change": float(moves.high[last]),
            "forecast": moves.level(last, moves.expected[last]),
            "low": moves.level(last, moves.low[last]),
            "high": moves.level(last, moves.high[last]),
        },
        "evidence": {"direction_pot": moves.direction_pot, "size_pot": moves.size_pot},
        "limitations": list(LIMITATIONS),
    }
    lines = pd.DataFrame({
        "series": pd.Series([name] * len(held), dtype=object), "origin_row": rows[origins],
        "row": rows[held], "time": np.array([at(row) for row in held], dtype=object),
        "y_true": moves.y[held],
        "change": change, "expected_change": moves.expected[origins], "size": said,
        "simple_size": guesses[best], "low": moves.low[origins], "high": moves.high[origins]},
        columns=HOW_FAR_KEYS)
    return record, lines


__all__ = ["Moves", "how_far", "closest_in_size", "simple_sizes", "kind_of_change", "changes_of", "load",
           "HOW_FAR_KEYS", "SIZE_GUESSES", "WARMUP", "LIMITATIONS"]
