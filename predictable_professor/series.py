"""Predicting one series ahead: its split, the models' inputs, the choice and the scores.

Positions count the rows of the series in time order. An origin is the row a forecast
starts from: everything up to and including it is known, nothing after it is. Step h of a
forecast from origin t is the target of row t + h.
"""
from dataclasses import dataclass

import numpy as np

from predictable_professor import errors, models, moves, sarima, uncertainty
from predictable_professor import params as catalogue
from predictable_professor.preprocess import Preprocessor

MIN_ROWS = 40               # usable rows of a series
MIN_ORIGINS = 10            # holdout origins that see every step
MIN_FOLD_ORIGINS = 5
MIN_FIT_ROWS = 20           # rows before the first origin of a selection fold
MIN_PAIRS = 10              # rows a model that reads the past is fitted on, at least
USUAL_LAGS = 12
SELECTION_STEPS = 6         # steps the folds score, spread evenly from the first to the last
MIN_INTERVAL_ORIGINS = 30
MIN_BLOCKS = 4              # stretches of the holdout, each as long as a block, an interval needs
N_RESAMPLES = 1000
RANGE_LEVEL = 0.8
N_FOLDS = 3                 # selection folds, unless the caller asks for another number
MIN_STRETCHES = 10          # as long as the step, for a range read off the errors' own ranks
EXACT = 1e-9

SIMPLE = "simple"
PAST, PAST_AND_COLUMNS = "past values", "past values and columns"
_BOOTSTRAP_STREAM = 7

# The usual settings of the families that read the past as a table, index 0 first.
_GRIDS = {
    "linear": [{"alpha": 1.0}, {"alpha": 0.01}, {"alpha": 100.0}],
    "lasso": [{"alpha": 0.01}, {"alpha": 0.001}, {"alpha": 0.1}],
    "tree": [{}],
    "forest": [{"min_samples_leaf": 1, "max_features": 1 / 3},
               {"min_samples_leaf": 5, "max_features": 1 / 3}],
    "boosting": [{"max_leaf_nodes": 31, "learning_rate": 0.1, "max_iter": 100},
                 {"max_leaf_nodes": 7, "learning_rate": 0.1, "max_iter": 100}],
    "svm": [{"C": 1.0, "gamma": "scale"}, {"C": 10.0, "gamma": 0.01}],
    "network": [{"hidden_layer_sizes": [32], "alpha": 0.01},
                {"hidden_layer_sizes": [100], "alpha": 0.0001}],
}


@dataclass(frozen=True)
class Plan:
    """The split of one series, fixed by its number of rows, the steps and the season."""

    n_rows: int
    cut: int                # the first holdout row
    steps: int
    season: int             # 1: none
    fold_ends: tuple        # each fold trains on the rows before its end
    fold_steps: tuple       # the steps the folds score
    n_lags: int             # past values a model reads, the latest among them
    screen_ends: tuple      # the leak screen's own three folds, whatever the caller asks for

    @property
    def holdout_origins(self):
        return np.arange(self.cut - 1, self.n_rows - self.steps)

    def fold_origins(self, end):
        return np.arange(end - 1, self.cut - self.steps)

    @property
    def all_steps(self):
        return tuple(range(1, self.steps + 1))


def most_steps(n_rows):
    """The most steps a series of `n_rows` rows can be judged on."""
    n_holdout = -(-n_rows // 4)
    cut = n_rows - n_holdout
    return min(n_holdout - MIN_ORIGINS + 1, cut - MIN_FIT_ROWS - MIN_FOLD_ORIGINS + 1)


def _latest_fold_end(cut, steps):
    return min(int(0.8 * cut), cut - steps - MIN_FOLD_ORIGINS + 1)


def season_fits(n_rows, steps, season):
    """Whether two whole seasons lie before the last fold's first origin."""
    cut = n_rows - (-(-n_rows // 4))
    return 2 * season + 2 <= _latest_fold_end(cut, steps)


def _fold_ends(first, last, n_folds):
    """`n_folds` ends spread evenly from `first` to `last`, each once."""
    return tuple(sorted({first + (last - first) * i // (n_folds - 1) for i in range(n_folds)}))


def make_plan(n_rows, steps, season, n_folds=N_FOLDS):
    """The latest quarter is the holdout; the folds, three unless the caller asks for
    another number, expand inside the rows before it."""
    cut = n_rows - (-(-n_rows // 4))
    last = _latest_fold_end(cut, steps)
    first = min(max(cut // 2, MIN_FIT_ROWS, 2 * season + 2 if season > 1 else 0), last)
    ends = _fold_ends(first, last, n_folds)
    spread = np.linspace(1, steps, min(steps, SELECTION_STEPS)).round().astype(int)
    lags = min(max(USUAL_LAGS, season + 1), first - steps - MIN_PAIRS)
    return Plan(n_rows, cut, steps, season, ends, tuple(int(h) for h in np.unique(spread)),
                max(1, lags), _fold_ends(first, last, N_FOLDS))


def simple_guesses(y, origins, steps, end, season):
    """`{name: (origins, steps) guesses}`: what needs no model. The slope and the mean are
    of the rows before `end`."""
    origins, steps = np.asarray(origins), np.asarray(steps)
    slope = (y[end - 1] - y[0]) / (end - 1)
    guesses = {
        "last_value": np.repeat(y[origins][:, None], len(steps), axis=1),
        "drift": y[origins][:, None] + slope * steps[None, :],
        "training_mean": np.full((len(origins), len(steps)), float(np.mean(y[:end]))),
    }
    if season > 1:
        back = season * -(-steps // season) - steps
        guesses["last_season"] = np.stack([y[origins - b] for b in back], axis=1)
        guesses["last_season_and_trend"] = (guesses["last_season"]
                                            + slope * (steps + back)[None, :])
    return guesses


def truth(y, origins, steps):
    return np.stack([y[np.asarray(origins) + h] for h in steps], axis=1)


def mean_squares(predicted, actual):
    """The mean squared error of each step."""
    return np.mean((predicted - actual) ** 2, axis=0)


def exact_below(y, end):
    """A mean squared error under this is rounding, not error: a billionth of the spread of
    the rows before `end`, squared."""
    return float((EXACT * np.std(y[:end])) ** 2)


def step_skills(model_mse, guess_mse, exact=0.0):
    """For each step, 1 - the model's error over the best simple guess's, or None where
    that guess is exact; and the name of the guess, the first among equals."""
    names = list(guess_mse)
    table = np.stack([guess_mse[name] for name in names])
    best = np.argmin(table, axis=0)
    skills = []
    for k, index in enumerate(best):
        floor = table[index, k]
        skills.append(None if floor <= exact else float(1.0 - model_mse[k] / floor))
    return skills, [names[i] for i in best]


def mean_skill(skills):
    """The mean over the steps that have a skill, each counting equally; None with none."""
    known = [s for s in skills if s is not None]
    return float(np.mean(known)) if known else None


class Past:
    """What a model that reads the past is given, for every origin of one series.

    The latest value, and the change to it from each of the values before it: a tree
    cannot predict beyond the values it was fitted on, and changes stay in range where a
    level drifts. `columns` are the table's other columns on the origin's own row.
    """

    def __init__(self, y, n_lags, columns, kinds):
        self.y = np.asarray(y, dtype=float)
        self.n_lags = n_lags
        self.columns = columns
        self.kinds = kinds
        self._ready = {}

    def _values(self, origins):
        latest = self.y[origins]
        changes = [latest - self.y[origins - k] for k in range(1, self.n_lags)]
        return np.column_stack([latest, *changes])

    def fit_rows(self, end, step):
        """The origins a fit on the rows before `end` may use: their target is before it."""
        return np.arange(self.n_lags - 1, end - step)

    def matrices(self, end, step, with_columns, origins):
        """The fit's inputs and targets (changes from the origin), and the inputs at
        `origins`, each prepared from the rows of the fit alone."""
        key = (end, step, with_columns, int(origins[0]), int(origins[-1]))
        if key not in self._ready:
            fit_rows = self.fit_rows(end, step)
            fit_x, new_x = self._values(fit_rows), self._values(origins)
            mean, spread = fit_x.mean(axis=0), fit_x.std(axis=0)
            spread = np.where(spread > 0, spread, 1.0)
            fit_x, new_x = (fit_x - mean) / spread, (new_x - mean) / spread
            if with_columns:
                known = self.columns            # each as it stands on the origin's row
                ready = Preprocessor(self.kinds).fit(known.iloc[fit_rows])
                fit_x = np.hstack([fit_x, ready.transform(known.iloc[fit_rows])])
                new_x = np.hstack([new_x, ready.transform(known.iloc[origins])])
            change = self.y[fit_rows + step] - self.y[fit_rows]
            self._ready[key] = fit_x, change, new_x
        return self._ready[key]

    def forget(self):
        self._ready.clear()


def configurations(families, season, has_columns, max_iter, asked=None):
    """Every configuration in the order of the models table: the simple guesses, then each
    family's settings on the past alone, then the same settings with the columns. A family
    in `asked` (`{family: {parameter: values}}`) runs every combination of those values."""
    asked = asked or {}
    guesses = ["last_value", "drift", "training_mean"]
    if season > 1:
        guesses += ["last_season", "last_season_and_trend"]
    configs = [{"config": name, "family": SIMPLE, "params": {"guess": name}, "inputs": PAST}
               for name in guesses]
    for family in families:
        given = [models.written(s) for s in catalogue.settings(asked.get(family, {}))]
        if family == "sarima":
            grid = (sarima.asked_grid(asked[family], season) if family in asked
                    else sarima.grid(season))
            configs += [{"config": f"sarima-{i}", "family": family, "params": params,
                         "inputs": PAST} for i, params in enumerate(grid)]
            continue
        if family == "predalpha":
            configs += [{"config": f"predalpha-{i}", "family": family, "params": params,
                         "inputs": PAST} for i, params in enumerate(given)]
            continue
        maker = models.Maker(family, max_iter, catalogue.FORECAST)
        grid = given if family in asked else _GRIDS[family]
        for inputs in (PAST, PAST_AND_COLUMNS)[:2 if has_columns else 1]:
            tail = "" if inputs == PAST else "-columns"
            configs += [{"config": f"{family}-{i}{tail}", "family": family,
                         "params": dict(params), "inputs": inputs, "make": maker}
                        for i, params in enumerate(grid)]
    return configs


class Forecaster:
    """Fits and reads configurations on one series."""

    def __init__(self, y, plan, columns, kinds, seed, n_jobs, max_iter):
        self.y = np.asarray(y, dtype=float)
        self.plan = plan
        self.past = Past(self.y, plan.n_lags, columns, kinds)
        self.seed, self.n_jobs, self.max_iter = seed, n_jobs, max_iter
        self.reached_cap = set()
        self.drew_rows = {}     # {configuration: (most rows handed to a fit, most it used)}
        self._walks = {}

    def walk(self, config=None):
        """PredAlpha's one walk through the series with one setting (its usual one when none
        is given), made when first asked for."""
        config = config or {"config": "predalpha-0", "params": {}}
        if config["config"] not in self._walks:
            given = {name: tuple(v) if isinstance(v, list) else v
                     for name, v in config["params"].items()}
            self._walks[config["config"]] = moves.Moves(self.y, self.plan.cut, given)
        return self._walks[config["config"]]

    def predict(self, config, end, origins, steps):
        """`(origins, steps)` predictions from one fit on the rows before `end`, each from
        the values up to its own origin."""
        steps = list(steps)
        if config["family"] == SIMPLE:
            guesses = simple_guesses(self.y, origins, steps, end, self.plan.season)
            return guesses[config["params"]["guess"]]
        if config["family"] == "predalpha":
            # It learns row by row, so each origin has its own state and `end` fits nothing.
            out = self.walk(config).values(origins, steps)
        elif config["family"] == "sarima":
            model = sarima.Sarima(config["params"], self.max_iter).fit(self.y[:end])
            if model.stopped_at_cap:
                self.reached_cap.add(config["config"])
            seen = self.y[:int(np.max(origins)) + 1]
            out = model.forecasts(seen, origins, max(steps))[:, [h - 1 for h in steps]]
        else:
            out = np.empty((len(origins), len(steps)))
            with_columns = config["inputs"] == PAST_AND_COLUMNS
            for k, step in enumerate(steps):
                fit_x, change, new_x = self.past.matrices(end, step, with_columns, origins)
                estimator = config["make"](models.REGRESSION, dict(config["params"]),
                                           self.seed, self.n_jobs)
                if models.fit_reaching_cap(estimator, fit_x, change):
                    self.reached_cap.add(config["config"])
                left_out = getattr(estimator, "rows_left_out", 0)
                if left_out:
                    handed, used = self.drew_rows.get(config["config"], (0, 0))
                    self.drew_rows[config["config"]] = (max(handed, len(change)),
                                                        max(used, len(change) - left_out))
                out[:, k] = (models.predict_values(estimator, new_x, models.REGRESSION)
                             + self.y[origins])
        if not np.all(np.isfinite(out)):
            raise ValueError("the model predicted a value that is not finite")
        return out


def _finite_guesses(guess_mse, where):
    for name, values in guess_mse.items():
        if not np.all(np.isfinite(values)):
            raise errors.NonFiniteScoreError(
                f"The squared error of the simple guess {name} on the {where} is not finite. "
                "Likely cause: target values too large for squared error.")


def choose(forecaster, configs):
    """Score every configuration on every fold. One record each, in table order."""
    plan, y = forecaster.plan, forecaster.y
    records = [{"config": c["config"], "family": c["family"], "inputs": c["inputs"],
                "params": c["params"], "status": "fitted", "error": None,
                "fold_skills": [], "cv_skill": None, "cv_rmse": None, "chosen": False}
               for c in configs]
    fold_mse = {c["config"]: [] for c in configs}
    for end in plan.fold_ends:
        origins = plan.fold_origins(end)
        actual = truth(y, origins, plan.fold_steps)
        guess_mse = {name: mean_squares(guess, actual) for name, guess in simple_guesses(
            y, origins, plan.fold_steps, end, plan.season).items()}
        _finite_guesses(guess_mse, "training rows")
        for config, record in zip(configs, records):
            if record["status"] == "failed":
                continue
            try:
                predicted = forecaster.predict(config, end, origins, plan.fold_steps)
                mse = mean_squares(predicted, actual)
                if not np.all(np.isfinite(mse)):
                    raise ValueError("a fold's squared error is not finite")
            except Exception as exc:
                record.update(status="failed", fold_skills=[],
                              error=f"{type(exc).__name__}: {exc}")
                continue
            exact = exact_below(y, end)
            record["fold_skills"].append(mean_skill(step_skills(mse, guess_mse, exact)[0]))
            fold_mse[config["config"]].append(float(np.mean(np.where(mse <= exact, 0.0, mse))))
        forecaster.past.forget()
    for record in records:
        known = [s for s in record["fold_skills"] if s is not None]
        record["cv_skill"] = float(np.mean(known)) if known else None
        if record["status"] == "fitted":
            record["cv_rmse"] = float(np.sqrt(np.mean(fold_mse[record["config"]])))
    return records


def ranking(records):
    """Positions of the configurations to try, best first; ties keep table order. Where a
    simple guess is exact on every fold there is no skill, and the smallest error is first."""
    fitted = [i for i, r in enumerate(records) if r["status"] == "fitted"]
    if all(records[i]["cv_skill"] is None for i in fitted):
        return sorted(fitted, key=lambda i: (records[i]["cv_rmse"], i))
    return sorted(fitted, key=lambda i: (records[i]["cv_skill"] is None,
                                         -(records[i]["cv_skill"] or 0.0), i))


def _students_t(level, freedom):
    from scipy.special import stdtrit       # scikit-learn's own dependency

    return float(stdtrit(freedom, level))


def skill_interval(model_errors, guess_errors, steps, seed, exact=0.0):
    """The middle 95% of the mean skill over resampled blocks of consecutive origins, or
    None with the reason. A block is at least as long as the forecast. The resamples of a
    few blocks spread too little: their distance from the skill is stretched as Student's t
    is wider than the normal curve at so many blocks (D102)."""
    n = len(model_errors)
    length = max(uncertainty.block_length(n), steps)
    if n < max(MIN_INTERVAL_ORIGINS, MIN_BLOCKS * length):
        return None, (f"No interval: the holdout has {n} starting rows; the block bootstrap "
                      f"needs at least {max(MIN_INTERVAL_ORIGINS, MIN_BLOCKS * length)}.")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), _BOOTSTRAP_STREAM]))
    starts = rng.integers(0, n - length + 1, size=(N_RESAMPLES, -(-n // length)))
    skills = []
    for row in starts:
        drawn = (row[:, None] + np.arange(length)[None, :]).reshape(-1)[:n]
        model, guess = model_errors[drawn].mean(axis=0), guess_errors[drawn].mean(axis=0)
        known = guess > exact
        if known.any():
            skills.append(float(np.mean(1.0 - model[known] / guess[known])))
    if 2 * len(skills) < N_RESAMPLES:
        return None, "No interval: the best simple guess is exact in most resamples."
    low, high = np.percentile(skills, [2.5, 97.5])
    model, guess = model_errors.mean(axis=0), guess_errors.mean(axis=0)
    known = guess > exact
    middle = float(np.mean(1.0 - model[known] / guess[known]))
    blocks = n / length
    stretch = (_students_t(0.975, blocks - 1) / _students_t(0.975, np.inf)
               * np.sqrt(blocks / (blocks - 1)))
    return (float(middle - stretch * (middle - low)),
            float(min(middle + stretch * (high - middle), 1.0))), None


def error_range(differences, steps):
    """The low and high of `RANGE_LEVEL` of what comes, as differences from the forecast, at
    each step.

    `differences` are the holdout's (actual - predicted). Errors made h steps ahead from
    neighbouring origins share most of their rows, so `n` origins hold n / h stretches that
    are apart. With ten or more, the range is the ranks of the errors themselves, one place
    wider than the plain quantiles. With fewer, their ranks say little: it is their root mean
    square either way, by Student's t at so many stretches. It always holds the forecast.
    """
    n = len(differences)
    ordered = np.sort(differences, axis=0)
    # Four in five, in whole numbers: a tenth is left out at each end.
    low, high = ordered[max((n + 1) // 10 - 1, 0)], ordered[min(-(-9 * (n + 1) // 10), n) - 1]
    stretches = n / np.asarray(steps, dtype=float)
    spread = np.sqrt(np.mean(np.square(differences), axis=0))
    wide = np.array([_students_t(0.9, max(1.0, s)) for s in stretches]) * spread
    few = stretches < MIN_STRETCHES
    low, high = np.where(few, -wide, low), np.where(few, wide, high)
    return np.minimum(low, 0.0), np.maximum(high, 0.0)


__all__ = ["Plan", "make_plan", "most_steps", "season_fits", "configurations", "Forecaster",
           "choose", "ranking", "simple_guesses", "exact_below", "step_skills", "mean_skill", "truth",
           "mean_squares", "skill_interval", "error_range"]
