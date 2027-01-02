"""A caller's parameters and folds for `forecast()` (CP17; spec 13.1, 13.4, 13.11; D108 to
D111), task T102: the families of `profile()`, and `sarima` and `predalpha` beside them."""
import inspect

import numpy as np
import pandas as pd
import pytest

import cp7_helpers as s
import cp14_helpers as c
import cp16_helpers as p
import cp17_helpers as t
import mlp_helpers as h

pytestmark = c.needs_forecast

LONG = [f for f in t.FAMILIES if f != "network"]


def fitted(result):
    return {r["config"]: r for r in c.one(result)["models"]}


def of_family(result, family):
    return [r for r in c.one(result)["models"] if r["family"] == family]


# ------------------------------------------------------------ what cannot be meant

@pytest.mark.parametrize("options, holds", [
    ({"params": {"sarima": {"p": 13}}}, "p"), ({"params": {"sarima": {"s": 12}}}, "trend"),
    ({"params": {"sarima": {"trend": "t"}}}, "trend"), ({"params": {"sarima": {"d": 0.5}}}, "d"),
    ({"params": {"linear": {"C": 1}}}, "alpha"), ({"params": {"svm": {"C": 1}}}, "svm"),
    ({"params": {"trees": {}}}, "trees"), ({"params": "sarima.p=1"}, "params"),
    ({"models": ["predalpha"], "params": {"predalpha": {"warmup": 5}}}, "shrinkage"),
    ({"models": ["predalpha"], "params": {"predalpha": {"vol_half_lives": [(5,)]}}}, "vol_half_lives"),
    ({"folds": 1}, "folds"), ({"folds": 21}, "folds"), ({"folds": True}, "folds")], ids=repr)
def test_what_cannot_be_meant_stops_before_anything_is_loaded(options, holds):
    message = c.stopped("input_error", c.forecast, "/no/such/file.csv", **options)
    assert holds in message, message


@pytest.mark.parametrize("said", t.ODD)
def test_whatever_a_value_is_no_error_is_without_a_name(said):
    """It is refused by name, or the call goes on and ends at the file that is not there."""
    for family, name in (("sarima", "p"), ("predalpha", "shrinkage"), ("lasso", "alpha"),
                         ("predalpha", "memory_half_lives"), ("predalpha", "tax")):
        c.stopped("input_error", c.forecast, "/no/such/file.csv", models=[family],
                  params={family: {name: t.ODD[said]}})


def test_the_signature_ends_in_folds_and_params():
    import predictable_professor

    params = inspect.signature(predictable_professor.forecast).parameters
    assert list(params)[-2:] == ["folds", "params"]
    assert params["folds"].default == 3 and params["params"].default is None


# ------------------------------------------------------------ what runs

def test_every_combination_runs_on_the_past_alone_and_with_the_columns():
    result = c.forecast(c.driven(), models=["lasso", "tree"], params={
        "tree": {"max_depth": [2, 3], "min_samples_leaf": 9}, "lasso": {"alpha": [0.1, 0.01]}})
    names = [r["config"] for r in c.one(result)["models"] if r["family"] != "simple"]
    assert names == ["lasso-0", "lasso-1", "lasso-0-columns", "lasso-1-columns",
                     "tree-0", "tree-1", "tree-0-columns", "tree-1-columns"]
    table = fitted(result)
    assert table["tree-1-columns"]["params"] == {"max_depth": 3, "min_samples_leaf": 9}
    assert [table[f"lasso-{i}"]["params"] for i in (0, 1)] == [{"alpha": 0.1}, {"alpha": 0.01}]
    said = result.to_dict()["input"]
    assert said["params"] == {"lasso": {"alpha": [0.1, 0.01]},
                              "tree": {"max_depth": [2, 3], "min_samples_leaf": [9]}}
    assert said["folds"] == 3 and said["models"] == ["lasso", "tree"]


def test_the_two_new_families_have_usual_settings_and_read_the_past():
    result = c.forecast(c.driven(), models=["lasso", "svm"])
    assert [r["params"] for r in of_family(result, "lasso") if "columns" not in r["config"]] == [
        {"alpha": 0.01}, {"alpha": 0.001}, {"alpha": 0.1}]
    assert [r["params"] for r in of_family(result, "svm") if "columns" not in r["config"]] == [
        {"C": 1.0, "gamma": "scale"}, {"C": 10.0, "gamma": 0.01}]
    assert all(r["status"] == "fitted" for r in c.one(result)["models"])
    # `orders` of the row before makes the target: both find it
    record = c.one(result)
    assert record["headline"]["skill"] > 0.4 and "-columns" in record["headline"]["model"]
    default = c.forecast(c.walk(120), models=None)
    assert {r["family"] for r in c.one(default)["models"]} == {
        "simple", "linear", "forest", "boosting", "sarima"}
    assert default.to_dict()["input"]["params"] == {}


@pytest.mark.parametrize("family", LONG)
def test_a_parameter_of_each_family_reaches_its_fits(family):
    one = {"linear": ("alpha", 7.5), "lasso": ("alpha", 0.03), "tree": ("max_depth", 2),
           "forest": ("n_estimators", 7), "boosting": ("max_iter", 9), "svm": ("C", 3.5)}[family]
    fits = t.Fits(family, t.REG)
    with fits.watched():
        c.forecast(c.walk(120), models=[family], params={family: dict([one])})
    assert fits.seen and {f["params"][one[0]] for f in fits.seen} == {one[1]}


# ------------------------------------------------------------ the folds

@pytest.mark.parametrize("n_folds", [2, 3, 6])
def test_so_many_folds_before_the_holdout_and_the_holdout_where_it_was(n_folds):
    table = c.driven(300)
    usual, other = (c.forecast(table, models=["linear"], params={"linear": {"alpha": 1}}, folds=n)
                    for n in (3, n_folds))
    a, b = c.one(usual), c.one(other)
    assert all(len(r["fold_skills"]) == n_folds for r in b["models"])
    ends = b["cv"]["fold_training_rows"]
    # spread evenly between the first and the last of the usual three
    assert len(ends) == n_folds and ends == sorted(ends)
    assert (ends[0], ends[-1]) == (a["cv"]["fold_training_rows"][0], a["cv"]["fold_training_rows"][-1])
    assert max(np.diff(ends)) - min(np.diff(ends)) <= 1
    assert other.to_dict()["input"]["folds"] == n_folds and "fewer_folds" not in c.codes(other)
    # the columns' setting is chosen by far, so the held-out rows are predicted by one model
    assert a["headline"]["model"] == b["headline"]["model"] == "linear-0-columns"
    assert usual.backtest.equals(other.backtest)
    for key in ("training_rows", "holdout_rows", "n_past_values", "headline", "steps", "forecast"):
        assert a[key] == b[key], key


def test_a_series_with_no_room_for_so_many_folds_says_how_many_it_has():
    result = c.forecast(c.walk(60), models=["linear"], folds=20)
    told = [w["message"] for w in result.to_dict()["warnings"] if w["code"] == "fewer_folds"]
    ran = len(c.one(result)["cv"]["fold_training_rows"])
    assert {len(r["fold_skills"]) for r in c.one(result)["models"]} == {ran}
    assert len(told) == 1 and ran < 20 and str(ran) in told[0] and "20" in told[0], told
    assert "fewer_folds" not in c.codes(c.forecast(c.walk(60), models=["linear"]))


def test_the_leak_screen_reads_its_own_three_folds():
    """A column close to a later value is kept or not whatever number of folds is asked for,
    and is judged by the same number."""
    table = c.driven(260, seed=5)
    rng = np.random.default_rng(1)
    table["near"] = np.r_[table["y"].to_numpy()[1:], 0.0] + rng.normal(scale=0.12, size=260)
    said = {}
    for n in (3, 2, 8):
        warnings = c.forecast(table, models=["linear"], folds=n).to_dict()["warnings"]
        said[n] = [(w["code"], w["message"]) for w in warnings if w["column"] == "near"]
    assert said[3] and said[2] == said[8] == said[3], said


# ------------------------------------------------------------ SARIMA

def test_the_orders_asked_for_are_fitted_and_written_as_sarima_writes_them():
    result = c.forecast(c.seasonal(), time_col="month", models=["sarima"], season=12, params={"sarima": {
        "p": [0, 1], "d": 1, "q": 1, "P": 0, "D": 1, "Q": 1}})
    assert [r["params"] for r in of_family(result, "sarima")] == [
        {"order": [0, 1, 1], "seasonal_order": [0, 1, 1, 12]},
        {"order": [1, 1, 1], "seasonal_order": [0, 1, 1, 12]}]
    assert all(r["status"] == "fitted" for r in of_family(result, "sarima"))


def test_an_order_left_out_is_that_of_the_first_usual_setting():
    walk = c.forecast(c.walk(120), models=["sarima"], season=False, params={"sarima": {"p": 1}})
    months = c.forecast(c.seasonal(), time_col="month", models=["sarima"], season=12,
                        params={"sarima": {"p": 1}})
    assert of_family(walk, "sarima")[0]["params"] == {"order": [1, 0, 1], "seasonal_order": [0, 0, 0, 0]}
    assert of_family(months, "sarima")[0]["params"] == {"order": [1, 1, 1], "seasonal_order": [0, 1, 1, 12]}


def test_an_order_of_a_season_where_there_is_none_is_a_failed_setting():
    result = c.forecast(c.walk(120), models=["sarima"], season=False, params={"sarima": {"P": [0, 1]}})
    first, second = of_family(result, "sarima")
    assert first["status"] == "fitted" and second["status"] == "failed" and "season" in second["error"]


def test_the_forecast_of_an_asked_setting_is_statsmodels_own():
    """A steady climb that carries over: SARIMA(1, 1, 0) with a drift beats every simple guess
    in the folds, so the forecast is its own, and statsmodels says the same."""
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng, step = np.random.default_rng(4), np.zeros(200)
    for i in range(1, 200):
        step[i] = 0.4 + 0.8 * step[i - 1] + rng.normal(scale=0.5)
    table = pd.DataFrame({"day": c.days(200), "y": 100 + np.cumsum(step)})
    result = c.forecast(table, models=["sarima"], steps=3, season=False, params={"sarima": {
        "p": 1, "d": 1, "q": 0, "trend": "c", "enforce_stationarity": False}})
    record = c.one(result)
    y = table["y"].to_numpy()
    mean, spread = y.mean(), y.std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX((y - mean) / spread, order=(1, 1, 0), trend="c", enforce_stationarity=False).fit(
            disp=False, maxiter=1000)
    setting = of_family(result, "sarima")[0]
    assert setting["params"] == {"order": [1, 1, 0], "seasonal_order": [0, 0, 0, 0], "trend": "c",
                                 "enforce_stationarity": False}
    assert setting["status"] == "fitted" and record["headline"]["model"] == "sarima-0"
    said = [row["forecast"] for row in record["forecast"]]
    assert np.allclose(said, fit.forecast(3) * spread + mean, rtol=0, atol=0.02)


# ------------------------------------------------------------ PredAlpha

@pytest.mark.parametrize("seed", [4, 5])
def test_predalphas_settings_reach_it_and_how_far_is_said_by_the_one_closest_before_the_holdout(
        seed):
    from predalpha import Settings

    table = p.prices(420, seed=seed)
    settings = [(5, 20), (10, 60), (60, 250)]
    result = p.forecast(table, params={"predalpha": {"vol_half_lives": settings, "shrinkage": 300}})
    records = of_family(result, "predalpha")
    assert [r["params"] for r in records] == [{"shrinkage": 300.0, "vol_half_lives": list(map(float, v))}
                                              for v in settings]
    # by a loop of its own here: the sizes each setting expected of the rows the folds score
    from predalpha import PredAlpha
    y = table["y"].to_numpy()
    changes, cut = y[1:] / y[:-1] - 1, len(y) - (-(-len(y) // 4))
    first = min(cut // 2, cut)
    errors, on_the_holdout = [], []
    for lives in settings:
        model, sizes = PredAlpha(["market"], settings=Settings(shrinkage=300.0, vol_half_lives=lives),
                                 questions=()), []
        for origin in range(len(changes)):
            if origin:
                model.update(changes[origin - 1:origin])
            sizes.append(model.forecast().scenarios.average(np.abs)[0])
        missed = (np.array(sizes) - np.abs(changes)) ** 2
        errors.append(np.mean(missed[first - 1:cut - 1]))
        on_the_holdout.append(np.mean(missed[cut - 1:]))
    # on both tables another setting comes closest on the holdout, which may not choose (P38)
    assert int(np.argmin(errors)) != int(np.argmin(on_the_holdout))
    assert p.far(result)["model"] == f"predalpha-{int(np.argmin(errors))}"
    assert len(result.how_far) == p.far(result)["n_rows"]


def test_with_nothing_said_predalpha_runs_as_it_did():
    table, usual = p.made()
    said = p.forecast(table, params={"predalpha": {"shrinkage": 400, "house_share": 0.5}})
    assert of_family(usual, "predalpha")[0]["params"] == {}
    assert of_family(said, "predalpha")[0]["fold_skills"] == of_family(usual, "predalpha")[0]["fold_skills"]
    assert p.far(said)["model"] == "predalpha-0" and p.far(said)["skill"] == p.far(usual)["skill"]


# ------------------------------------------------------------ what the run says

def test_a_draw_of_the_svms_rows_is_named():
    result = c.forecast(c.walk(300), models=["svm"], params={"svm": {"C": 1, "max_rows": 100}})
    told = [w["message"] for w in result.to_dict()["warnings"] if w["code"] == "svm_rows_drawn"]
    assert len(told) == 1 and "100" in told[0] and "max_rows" in told[0], told
    assert "svm_rows_drawn" not in c.codes(c.forecast(c.walk(300), models=["svm"], params={"svm": {"C": 1}}))


def test_a_fit_that_stops_at_a_cap_names_which_cap():
    result = c.forecast(c.walk(200), models=["svm", "lasso"], max_iter=1, params={
        "svm": {"C": 10, "max_iter": 2}, "lasso": {"alpha": 0.0001}})
    told, = [w["message"] for w in result.to_dict()["warnings"] if w["code"] == "not_converged"]
    assert "svm-0" in told and "lasso-0" in told and "max_iter=1" in told and "svm's own cap" in told


def test_the_command_line_takes_both(tmp_path):
    data = tmp_path / "walk.csv"
    c.walk(120).to_csv(data, index=False)
    call = ["forecast", "--data", data, "--target", "y", "--time-col", "day", "--n-jobs", "1",
            "--models", "sarima,lasso", "--out", tmp_path / "out"]
    done = s.run_cli([*call, "--folds", "2", "--param", "sarima.p=0:1:1", "--param", "sarima.d=1",
                      "--param", "sarima.q=0", "--param", "lasso.alpha=0.001:0.1:x10"])
    assert done.returncode == 0, done.stderr
    doc = h.load_json_strict(tmp_path / "out" / "forecast.json")
    assert doc["input"]["folds"] == 2
    assert doc["input"]["params"] == {"lasso": {"alpha": [0.001, 0.01, 0.1]},
                                      "sarima": {"p": [0, 1], "d": [1], "q": [0]}}
    chosen = next(r for r in doc["series"][0]["models"] if r["chosen"])
    lines = [x.strip() for x in done.stdout.splitlines() if x.strip().startswith("setting:")]
    assert len(lines) == (chosen["family"] != "simple")
    refused = s.run_cli([*call, "--param", "sarima.p=13"])
    assert refused.returncode == 3 and "input_error" in refused.stderr
    assert s.run_cli([*call, "--param", "sarima"]).returncode == 2


def test_the_summary_writes_the_chosen_orders_as_a_sarimas_are_written(capsys):
    """13.7: the setting under the skill, its orders in brackets, and out of how many; a family
    with columns counts each setting once, though it runs with them and without."""
    from predictable_professor import cli

    result = c.forecast(c.seasonal(120), "month", steps=6, models=["sarima"], season=12,
                        params={"sarima": {"p": [0, 1, 2], "q": 1, "enforce_stationarity": False}})
    order = c.one(result)["headline"]["model"]
    p = int(order.rsplit("-", 1)[1])
    said = [x for x in cli._forecast_summary(result.to_dict(), "out").splitlines() if "setting:" in x]
    assert said == [f"  setting: ({p}, 1, 1)(0, 1, 1) with a season of 12, enforce_stationarity "
                    "false (one of 3 tried for sarima)"]
    table = c.driven(240)
    result = c.forecast(table, models=["linear"], params={"linear": {"alpha": [0.1, 1]}})
    said = [x for x in cli._forecast_summary(result.to_dict(), "out").splitlines() if "setting:" in x]
    assert len(said) == 1 and said[0].endswith("(one of 2 tried for linear)")


def test_the_same_call_gives_the_same_numbers_at_any_number_of_cores():
    table = c.driven(240)
    said = {"models": ["svm", "lasso"], "params": {"svm": {"C": [1, 5], "max_rows": 120}}, "folds": 4}
    one, four = (c.forecast(table, n_jobs=n, **said) for n in (1, 4))
    a, b = one.to_dict(), four.to_dict()
    for doc in (a, b):
        doc["meta"].pop("timing"), doc["meta"].pop("n_jobs")
    assert a == b
