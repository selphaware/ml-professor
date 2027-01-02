"""The SARIMA family is statsmodels', read at every origin (spec 13.5)."""
import re
import warnings

import numpy as np
import pytest

import cp14_helpers as c

pytestmark = c.needs_forecast

SETTINGS = [((1, 0, 0), (0, 0, 0, 0)), ((2, 0, 1), (0, 0, 0, 0)), ((0, 1, 1), (0, 1, 1, 12)),
            ((1, 0, 1), (1, 0, 1, 12)), ((0, 2, 2), (0, 0, 0, 0)), ((1, 0, 0), (0, 1, 1, 12))]


@pytest.mark.parametrize("order, seasonal", SETTINGS)
def test_each_origin_gives_statsmodels_own_forecast(order, seasonal):
    """With the same parameters and the values up to the origin, its `forecast()`."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    from predictable_professor.sarima import Sarima

    y = c.seasonal(n=160, seed=1)["y"].to_numpy()
    model = Sarima({"order": order, "seasonal_order": seasonal}, 500).fit(y[:120])
    origins = np.array([119, 131, 150])
    ours = model.forecasts(y, origins, 15)
    trend = "c" if order[1] + seasonal[1] == 0 else "n"
    for i, origin in enumerate(origins):
        seen = (y[:origin + 1] - y[:120].mean()) / y[:120].std()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = SARIMAX(seen, order=order, seasonal_order=seasonal,
                             trend=trend).filter(model.params_).forecast(15)
        np.testing.assert_allclose(ours[i], theirs * y[:120].std() + y[:120].mean(), rtol=1e-8)


def test_a_later_value_reaches_no_earlier_origin():
    from predictable_professor.sarima import Sarima

    y = c.seasonal(n=160, seed=1)["y"].to_numpy()
    model = Sarima({"order": (1, 1, 1), "seasonal_order": (0, 1, 1, 12)}, 500).fit(y[:120])
    changed = y.copy()
    changed[140:] = 0.0
    origins = np.arange(119, 150)
    a, b = model.forecasts(y, origins, 3), model.forecasts(changed, origins, 3)
    np.testing.assert_array_equal(a[origins < 140], b[origins < 140])
    assert (a[origins >= 140] != b[origins >= 140]).all()


def test_the_grids():
    from predictable_professor import sarima

    assert len(sarima.grid(1)) == 6 and len(sarima.grid(12)) == 8
    assert all(s["seasonal_order"] == [0, 0, 0, 0] for s in sarima.grid(1))
    assert {s["seasonal_order"][3] for s in sarima.grid(12)} == {0, 12}
    record = c.one(c.forecast(c.seasonal(), "month", steps=2, models=["sarima"]))
    params = [m["params"] for m in record["models"] if m["family"] == "sarima"]
    assert params == sarima.grid(12)


def test_a_fit_reads_the_latest_thousand_rows():
    from predictable_professor.sarima import Sarima

    y = c.walk(1500)["y"].to_numpy()
    params = {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 0)}
    whole, latest = Sarima(params, 500).fit(y), Sarima(params, 500).fit(y[-1000:])
    np.testing.assert_array_equal(whole.params_, latest.params_)


def test_too_few_rows_fail_the_configuration_not_the_run():
    """Two seasons of 12 do not hold (2, 0, 1)(0, 1, 1): it is named, the others go on."""
    result = c.forecast(c.seasonal(n=50), "month", steps=1, models=["sarima"])
    failed = [m for m in c.one(result)["models"] if m["status"] == "failed"]
    assert failed and all(m["family"] == "sarima" and "too few" in m["error"] for m in failed)
    assert c.codes(result).count("model_failed") == len(failed)
    assert sum(m["chosen"] for m in c.one(result)["models"]) == 1


def test_a_fit_at_its_cap_is_named_and_nothing_reaches_python_warnings():
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        capped = c.forecast(c.seasonal(), "month", steps=2, models=["sarima"], max_iter=1)
        free = c.forecast(c.seasonal(), "month", steps=2, models=["sarima"])
    assert not heard, [str(w.message) for w in heard]

    def named(result):
        said = [w["message"] for w in result.to_dict()["warnings"] if w["code"] == "not_converged"]
        return set(re.findall(r"sarima-\d+", " ".join(said))), " ".join(said)

    fitted = {m["config"] for m in c.one(capped)["models"]
              if m["family"] == "sarima" and m["status"] == "fitted"}
    names, message = named(capped)
    assert names == fitted and "max_iter=1 " in message
    # With room to end, they are not all named. One may be, on some processors: sarima-6 with
    # OpenBLAS's Sandybridge kernel, sarima-2 with its SkylakeX, none with Haswell (spec 13.9).
    assert len(named(free)[0]) < len(fitted)


@pytest.mark.parametrize("scale, shift", [(1e9, 0.0), (1e-9, 0.0), (1.0, 1e7), (-3.0, 5.0)])
def test_units_do_not_matter(scale, shift):
    table = c.seasonal()
    other = table.assign(y=table["y"] * scale + shift)
    a = c.forecast(table, "month", steps=3, models=["sarima"])
    b = c.forecast(other, "month", steps=3, models=["sarima"])
    assert c.one(a)["headline"]["model"] == c.one(b)["headline"]["model"]
    np.testing.assert_allclose(b.forecast["forecast"].astype(float),
                               a.forecast["forecast"].astype(float) * scale + shift, rtol=1e-4)
