"""predictable_professor: how predictable one target column of one table is (spec 2.1), and what
it will be some steps ahead (spec 13)."""
from predictable_professor.forecast_result import ForecastResult
from predictable_professor.result import ProfileResult


def profile(data, target, task="auto", time_col=None, gap=0,
            profile="full", seed=0, out_dir=None, n_jobs=-1, duplicates="error",
            group_col=None, roles=None, models=None, max_iter=1000, folds=5, params=None):
    """Measure how predictable `target` is in `data`. Returns a ProfileResult.

    Every call says two things: `time_col` (a column's name or False) and
    `group_col` (a column's name or False). None, the default of each, is "not
    said", and the run stops with a named error (spec 2.1, step 5).

    `profile="fast"` keeps at most 2,000 usable rows (step 6). With an entity
    column and no time column it keeps whole entities, always every entity of
    a quarter or more of the usable rows; when it cannot, the run stops with
    `fast_profile_group_too_large` and the full profile is the answer.

    `roles` maps a column's name to `"feature"` or `"excluded"`: the caller's
    override of the role step 5 and the leak screen would give that column.

    `models` names the model families that run (`linear`, `lasso`, `tree`, `forest`,
    `boosting`, `svm`, `network`); None runs the profile's default set. `max_iter` is the
    iteration cap of the logistic regression, the lasso and the network.

    `folds` is how many cross-validation folds of the training rows compare the models,
    from 2 to 20. `params` sets a family's parameters: `{"svm": {"C": [1, 10], "gamma":
    {"min": 0.001, "max": 1, "times": 10}}}`. Each takes one value, a list, or a range, and
    every combination runs; `model_params()` lists them. The holdout is scored once whatever
    is asked for.
    """
    from predictable_professor.pipeline import run

    return run(data, target, task=task, time_col=time_col, gap=gap, profile=profile,
               seed=seed, out_dir=out_dir, n_jobs=n_jobs, duplicates=duplicates,
               group_col=group_col, roles=roles, models_arg=models, max_iter=max_iter,
               folds=folds, params=params)


def forecast(data, target, time_col, steps=1, season=None, group_col=None, roles=None,
             models=None, max_iter=1000, seed=0, out_dir=None, n_jobs=-1, folds=3,
             params=None):
    """Predict `target` the next `steps` rows after the last one, and measure how good
    such predictions were on the latest quarter of the series. Returns a ForecastResult.

    `time_col` names the column that orders the rows; a step is one row. The table is one
    series, with one row for each timestamp, unless `group_col` names the column that tells
    up to five series apart; each is then predicted on its own.

    `season` is the number of rows in one season (12 for months), `False` for none; None
    works it out from the spacing of the timestamps, and the result says what was used.

    `models` names the families that run (`linear`, `lasso`, `tree`, `forest`, `boosting`,
    `svm`, `network`, `sarima`, `predalpha`); None runs linear, forest, boosting and sarima.
    `predalpha` is for prices: it also measures how far the next row moves
    (`result.how_far`, and `how_far` in each series' record). The simple
    guesses (the last value, a straight line on, the average, the same time last season)
    always run beside them, and are used where no model did better. `roles`, `max_iter`,
    `folds` and `params` are as in `profile()`; `model_params(ahead=True)` lists what
    `params` may set here.
    """
    from predictable_professor.ahead import run

    return run(data, target, time_col, steps=steps, season=season, group_col=group_col,
               roles=roles, models_arg=models, max_iter=max_iter, seed=seed,
               out_dir=out_dir, n_jobs=n_jobs, folds=folds, params=params)


def model_params(ahead=False):
    """Every parameter `params` may set, as a table: the family, the task it is for, the
    parameter, its default, the values it takes and what it does. `ahead=True` lists those of
    `forecast()`."""
    from predictable_professor.listing import table

    return table(ahead)


__all__ = ["profile", "ProfileResult", "forecast", "ForecastResult", "model_params"]
