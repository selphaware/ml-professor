"""mlprofessor: how predictable one target column of one table is (spec 2.1), and what
it will be some steps ahead (spec 13)."""
from mlprofessor.forecast_result import ForecastResult
from mlprofessor.result import ProfileResult


def profile(data, target, task="auto", time_col=None, gap=0,
            profile="full", seed=0, out_dir=None, n_jobs=-1, duplicates="error",
            group_col=None, roles=None, models=None, max_iter=1000):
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

    `models` names the model families that run (`linear`, `tree`, `forest`,
    `boosting`, `network`); None runs the profile's default set. `max_iter` is the
    iteration cap of the logistic regression and the network.
    """
    from mlprofessor.pipeline import run

    return run(data, target, task=task, time_col=time_col, gap=gap, profile=profile,
               seed=seed, out_dir=out_dir, n_jobs=n_jobs, duplicates=duplicates,
               group_col=group_col, roles=roles, models_arg=models, max_iter=max_iter)


def forecast(data, target, time_col, steps=1, season=None, group_col=None, roles=None,
             models=None, max_iter=1000, seed=0, out_dir=None, n_jobs=-1):
    """Predict `target` the next `steps` rows after the last one, and measure how good
    such predictions were on the latest quarter of the series. Returns a ForecastResult.

    `time_col` names the column that orders the rows; a step is one row. The table is one
    series, with one row for each timestamp, unless `group_col` names the column that tells
    up to five series apart; each is then predicted on its own.

    `season` is the number of rows in one season (12 for months), `False` for none; None
    works it out from the spacing of the timestamps, and the result says what was used.

    `models` names the families that run (`linear`, `tree`, `forest`, `boosting`,
    `network`, `sarima`, `predalpha`); None runs linear, forest, boosting and sarima.
    `predalpha` is for prices: it also measures how far the next row moves
    (`result.how_far`, and `how_far` in each series' record). The simple
    guesses (the last value, a straight line on, the average, the same time last season)
    always run beside them, and are used where no model did better. `roles` and `max_iter`
    are as in `profile()`.
    """
    from mlprofessor.ahead import run

    return run(data, target, time_col, steps=steps, season=season, group_col=group_col,
               roles=roles, models_arg=models, max_iter=max_iter, seed=seed,
               out_dir=out_dir, n_jobs=n_jobs)


__all__ = ["profile", "ProfileResult", "forecast", "ForecastResult"]
