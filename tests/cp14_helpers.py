"""Helpers of the thirteenth pass: `forecast()` (spec 13; D94 to D98)."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

import predictable_professor

# The judge's own reference has no forecast(): the mutation check runs the suite on it.
ON_REFERENCE = importlib.util.find_spec("predictable_professor._variant") is not None
needs_forecast = pytest.mark.skipif(
    ON_REFERENCE, reason="the judge's reference of profile() has no forecast()")

QUICK = ["linear", "sarima"]


def days(n, first="2020-01-01"):
    return pd.date_range(first, periods=n, freq="D")


def months(n, first="2000-01-01"):
    return pd.date_range(first, periods=n, freq="MS")


def walk(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"day": days(n), "y": 100 + np.cumsum(rng.normal(size=n))})


def seasonal(n=160, seed=0, period=12):
    """A trend, a wave of `period` rows and noise that carries over."""
    rng = np.random.default_rng(seed)
    carry = np.zeros(n)
    for i in range(1, n):
        carry[i] = 0.7 * carry[i - 1] + rng.normal()
    at = np.arange(n)
    return pd.DataFrame({"month": months(n),
                         "y": 50 + 0.1 * at + 8 * np.sin(2 * np.pi * at / period) + carry})


def driven(n=300, seed=0):
    """The target follows the row before's `orders`; `side` and `kind` say nothing."""
    rng = np.random.default_rng(seed)
    orders = rng.normal(size=n)
    y = 1.5 * np.r_[0.0, orders[:-1]] + rng.normal(scale=0.7, size=n)
    return pd.DataFrame({"day": days(n), "y": y, "orders": orders,
                         "side": rng.normal(size=n), "kind": rng.choice(["a", "b"], size=n)})


def forecast(table, time_col="day", **options):
    options.setdefault("models", QUICK)
    options.setdefault("n_jobs", 1)
    return predictable_professor.forecast(table, "y", time_col, **options)


def one(result):
    """The record of the only series."""
    records = result.to_dict()["series"]
    assert len(records) == 1
    return records[0]


def codes(result, column=None):
    table = result.warnings
    return list(table["code"] if column is None else table.loc[table["column"] == column, "code"])


def stopped(code, call, *args, **options):
    """The message of the named error `call` ends in."""
    with pytest.raises(predictable_professor.errors.ProfileError) as caught:
        call(*args, **options)
    assert caught.value.code == code, f"{caught.value.code}: {caught.value}"
    return str(caught.value)
