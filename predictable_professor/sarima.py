"""The SARIMA family of `forecast()`: statsmodels' SARIMAX, one fit read at many origins.

The parameters are estimated once, on the rows of the fit. The forecasts from a later
origin use those parameters and every value observed up to that origin, and no other.
"""
import warnings
from contextlib import contextmanager

import numpy as np

from predictable_professor import params as catalogue

MAX_FIT_ROWS = 1000     # the latest rows of a fit; the time of a fit grows with them
LONG_SEASON = 24        # above it, and with the season: the latest twelve seasons
MIN_SPARE_ROWS = 10     # rows a fit needs beyond its lags and its parameters

# (order, seasonal order) of each configuration, index 0 (the default) first.
GRID = [((2, 0, 1), (0, 0, 0)), ((0, 1, 1), (0, 0, 0)), ((1, 1, 1), (0, 0, 0)),
        ((1, 0, 0), (0, 0, 0)), ((2, 1, 2), (0, 0, 0)), ((0, 2, 2), (0, 0, 0))]
SEASONAL_GRID = [((0, 1, 1), (0, 1, 1)), ((2, 0, 1), (0, 0, 0)), ((0, 1, 1), (0, 0, 0)),
                 ((1, 1, 1), (0, 0, 0)), ((1, 0, 0), (0, 1, 1)), ((1, 1, 1), (0, 1, 1)),
                 ((2, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 0, 1))]


@contextmanager
def _quiet():
    """statsmodels' own warnings stay out of the caller's. Its import adds a filter that
    shows them, so it is imported before they are ignored."""
    with warnings.catch_warnings():
        import statsmodels.tsa.statespace.sarimax  # noqa: F401

        warnings.simplefilter("ignore")
        yield


def load():
    """Import statsmodels, and with it the libraries it computes with."""
    with _quiet():
        pass


def grid(season):
    """The configurations' settings as the models table writes them. `season` of 1: none."""
    rows = SEASONAL_GRID if season > 1 else GRID
    return [{"order": list(order), "seasonal_order": [*seasonal, season if any(seasonal) else 0]}
            for order, seasonal in rows]


def asked_grid(values, season):
    """The settings of `{parameter: values}` for a series, as the models table writes them.
    An order the caller did not give is that of the family's first usual setting."""
    specs = catalogue.FORECAST["sarima"]["regression"]
    usual = {p.name: p.seasonal if season > 1 else p.default for p in specs
             if p.seasonal is not None}
    rows = []
    for setting in catalogue.settings(values):
        orders = {**usual, **{n: v for n, v in setting.items() if n in usual}}
        seasonal = [orders[n] for n in "PDQ"]
        rows.append({"order": [orders[n] for n in "pdq"],
                     "seasonal_order": [*seasonal, season if any(seasonal) and season > 1 else 0],
                     **{n: v for n, v in setting.items() if n not in usual}})
    return rows


class Sarima:
    """One SARIMA configuration. The series is standardised over the rows of the fit."""

    def __init__(self, params, max_iter):
        self.order = tuple(int(n) for n in params["order"])
        self.seasonal_order = tuple(int(n) for n in params["seasonal_order"])
        self.max_iter = int(max_iter)
        if any(self.seasonal_order[:3]) and self.seasonal_order[3] < 2:
            raise ValueError("P, D and Q are of a season, and this series has none; set season, "
                             "or leave them at 0")
        # A constant only where nothing is differenced: elsewhere it is a fixed trend.
        differenced = self.order[1] + self.seasonal_order[1] > 0
        self.trend = params.get("trend", "auto")
        if self.trend == "auto":
            self.trend = "n" if differenced else "c"
        self.enforced = {name: bool(params.get(name, True))
                         for name in ("enforce_stationarity", "enforce_invertibility")}

    def _model(self, values, simple_differencing):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(values, order=self.order, seasonal_order=self.seasonal_order,
                       trend=self.trend, simple_differencing=simple_differencing,
                       **self.enforced)

    def rows_needed(self):
        p, d, q = self.order
        sp, sd, sq, season = self.seasonal_order
        lags = p + d + (sp + sd) * season
        return lags + q + sq * season + MIN_SPARE_ROWS

    def fit(self, values):
        """Estimate the parameters on `values`, the target of the fit's rows in time order."""
        season = self.seasonal_order[3]
        most = min(MAX_FIT_ROWS, 12 * season) if season > LONG_SEASON else MAX_FIT_ROWS
        values = np.asarray(values, dtype=float)[-most:]
        if len(values) < self.rows_needed():
            raise ValueError(f"{len(values)} rows are too few for this SARIMA; it needs "
                             f"{self.rows_needed()}")
        self.mean_ = float(np.mean(values))
        self.scale_ = float(np.std(values)) or 1.0
        standard = (values - self.mean_) / self.scale_
        with _quiet():
            fitted = self._model(standard, True).fit(
                disp=0, maxiter=self.max_iter, cov_type="none")
        self.params_ = np.asarray(fitted.params, dtype=float)
        if not np.all(np.isfinite(self.params_)):
            raise ValueError("the SARIMA fit gave a parameter that is not finite")
        self.stopped_at_cap = not bool(fitted.mle_retvals.get("converged", True))
        self.n_fit_ = len(values)
        return self

    def forecasts(self, values, origins, steps):
        """`(origins, steps)` forecasts. Row i uses `values` up to position `origins[i]`."""
        origins = np.asarray(origins, dtype=np.intp)
        values = np.asarray(values, dtype=float)
        first = max(0, int(origins.min()) + 1 - max(self.n_fit_, self.rows_needed()))
        seen = (values[first:int(origins.max()) + 1] - self.mean_) / self.scale_
        with _quiet():
            model = self._model(seen, False)
            model.update(self.params_)
            # The covariances of every row are not needed, and are large at long seasons.
            model.ssm.memory_no_forecast_cov = True
            model.ssm.memory_no_predicted_cov = True
            model.ssm.memory_no_filtered_cov = True
            model.ssm.memory_no_gain = True
            model.ssm.memory_no_smoothing = True
            state = np.array(model.ssm.filter().predicted_state)
        design = np.asarray(model.ssm["design"], dtype=float).reshape(-1, state.shape[0])[0]
        transition = np.asarray(model.ssm["transition"], dtype=float)
        transition = transition.reshape(state.shape[0], state.shape[0])
        drift = np.asarray(model.ssm["state_intercept"], dtype=float)
        drift = drift.reshape(state.shape[0], -1)[:, :1]
        level = float(np.asarray(model.ssm["obs_intercept"], dtype=float).reshape(-1)[0])
        ahead = state[:, origins - first + 1]
        out = np.empty((len(origins), steps))
        for step in range(steps):
            out[:, step] = design @ ahead + level
            ahead = transition @ ahead + drift
        return out * self.scale_ + self.mean_


__all__ = ["Sarima", "grid", "asked_grid", "load", "MAX_FIT_ROWS"]
