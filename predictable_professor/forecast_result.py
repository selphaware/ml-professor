"""`ForecastResult` (spec 13.6): the whole of `forecast.json`, and its two tables."""
import copy
import json
import os

import pandas as pd

from predictable_professor.moves import HOW_FAR_KEYS
from predictable_professor.result import WARNING_KEYS, _frame, check_finite, plain

FORECAST_KEYS = ["series", "step", "time", "forecast", "low", "high", "simple"]
BACKTEST_KEYS = ["series", "origin_row", "step", "row", "time", "y_true", "y_pred", "y_simple"]
STEP_KEYS = ["series", "step", "skill", "rmse", "mae", "simple_guess", "simple_rmse"]
FORECAST_MODEL_KEYS = ["series", "config", "family", "inputs", "params", "status", "error",
                       "fold_skills", "cv_skill", "cv_rmse", "chosen"]
FORECAST_COLUMN_KEYS = ["name", "position", "dtype", "role", "kind", "reason", "leak_rule",
                        "n_missing", "n_coerced", "n_infinite"]

FORECAST_LIMITATIONS = [
    "Skill here says how much smaller the squared error was than that of the best simple "
    "guess (the last value, a straight line on, the average, the same time last season, or "
    "that plus the trend), on the latest quarter of the series.",
    "A forecast assumes the series goes on behaving as it did. A change that has not "
    "happened before is not foreseen.",
    "The low and high are taken from the errors made on the holdout. They are approximate, "
    "and rough where the holdout is short beside the number of steps.",
    "The table's other columns are used as they stand on the row a forecast starts from. A "
    "column filled in or corrected after that date makes the skill too high.",
    "A step is one row. Where dates are missing, the rows on either side count as "
    "neighbours.",
    "Low skill is not proof that the series cannot be predicted.",
    "High skill is not proof of cause, nor that acting on the forecast would pay.",
]


class ForecastResult:
    """The outcome of `forecast()`: the headline, the forecast, the backtest and the output."""

    def __init__(self, document, backtest, how_far=None):
        check_finite(document)
        self._document = plain(document)
        self._backtest = backtest.reset_index(drop=True).copy()
        self._how_far = (pd.DataFrame(columns=HOW_FAR_KEYS) if how_far is None
                         else how_far.reset_index(drop=True).copy())

    def _records(self, part):
        return [{"series": series["name"], **record}
                for series in self._document["series"] for record in series[part]]

    @property
    def headline(self):
        return copy.deepcopy(self._document["headline"])

    @property
    def forecast(self):
        """The predicted values after the last row: one row per series and step."""
        return _frame(self._records("forecast"), FORECAST_KEYS)

    @property
    def backtest(self):
        """Every prediction made on the holdout, with what happened."""
        return self._backtest.copy()

    @property
    def how_far(self):
        """Every holdout row as PredAlpha saw it coming: the size it expected, its low and
        high, and the change that came. Empty unless the `predalpha` family ran."""
        return self._how_far.copy()

    @property
    def steps(self):
        """The skill and the errors on the holdout at each step."""
        return _frame(self._records("steps"), STEP_KEYS)

    @property
    def models(self):
        return _frame(self._records("models"), FORECAST_MODEL_KEYS)

    @property
    def columns(self):
        return _frame(self._document["columns"], FORECAST_COLUMN_KEYS)

    @property
    def rows(self):
        return _frame(self._document["rows"], ["item", "count"])

    @property
    def warnings(self):
        return _frame(self._document["warnings"], ["series", *WARNING_KEYS])

    def to_dict(self):
        """The whole of `forecast.json`, as a new dict each call."""
        return copy.deepcopy(self._document)

    def to_json(self, path):
        text = json.dumps(self._document, indent=2, allow_nan=False, ensure_ascii=False)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")

    def write(self, out_dir):
        """Create `out_dir` if missing; write `forecast.json`, `forecast.csv`, `backtest.csv`,
        and `how_far.csv` where the `predalpha` family measured it."""
        folder = os.fspath(out_dir)
        os.makedirs(folder, exist_ok=True)
        self.to_json(os.path.join(folder, "forecast.json"))
        tables = [("forecast.csv", self.forecast), ("backtest.csv", self._backtest)]
        if len(self._how_far):
            tables.append(("how_far.csv", self._how_far))
        for name, table in tables:
            pd.DataFrame(table).to_csv(os.path.join(folder, name), index=False,
                                       encoding="utf-8", lineterminator="\n")

    def __repr__(self):
        headline = self._document["headline"]
        return (f"ForecastResult(steps={self._document['input']['steps']}, "
                f"skill={headline['skill']!r}, series={headline['n_series']})")


__all__ = ["ForecastResult", "FORECAST_LIMITATIONS", "BACKTEST_KEYS", "FORECAST_KEYS",
           "HOW_FAR_KEYS"]
