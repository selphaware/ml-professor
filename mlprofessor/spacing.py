"""How far apart the rows of a series are: its unit, its usual season and its next dates."""
import numpy as np
import pandas as pd

from mlprofessor.columns import is_date_number

REGULAR_SHARE = 0.9     # the share of the gaps that must be one unit long
MAX_SEASON = 60

_DAY = np.timedelta64(1, "D")
# A fixed gap in seconds: the unit's name and the season usual for it.
_FIXED = {1800: ("half-hourly", 48), 3600: ("hourly", 24), 86400: ("daily", 7),
          7 * 86400: ("weekly", 52)}
# Whole months apart: the unit's name and its season.
_MONTHS = {1: ("monthly", 12), 3: ("quarterly", 4), 6: ("half-yearly", 2), 12: ("yearly", 1)}


def _none(unit="irregular"):
    return {"unit": unit, "regular": False, "season": 1, "n_uneven": None, "next": None}


def _months(stamps):
    """Months, quarters or years: at most one row in a month, on the same day of it, or
    always in its first or last week (a first or last trading day)."""
    dates = pd.DatetimeIndex(stamps)
    if not (dates == dates.normalize()).all():
        return None
    at_end = bool((dates.day >= 25).all()) and dates.day.nunique() != 1
    at_start = bool((dates.day <= 7).all())
    if not at_end and not at_start and dates.day.nunique() != 1:
        return None
    gaps = np.diff(np.asarray(dates.year * 12 + dates.month, dtype=np.int64))
    values, counts = np.unique(gaps, return_counts=True)
    gap = int(values[np.argmax(counts)])
    share = counts.max() / len(gaps)
    if gap not in _MONTHS or share < REGULAR_SHARE or gaps.min() < 1:
        return None
    name, season = _MONTHS[gap]
    last = dates[-1]

    def following(steps):
        out = []
        for k in range(1, steps + 1):
            stamp = last + pd.DateOffset(months=gap * k)
            if at_end:
                stamp = stamp + pd.offsets.MonthEnd(0)
            elif dates.day.nunique() != 1:
                stamp = stamp.replace(day=1)
            out.append(stamp)
        return out

    return {"unit": name, "regular": True, "season": season,
            "n_uneven": int(np.count_nonzero(gaps != gap)), "next": following}


def _business_days(stamps):
    """Monday to Friday only, with at most a tenth of the gaps longer than one such day."""
    dates = pd.DatetimeIndex(stamps)
    if not (dates == dates.normalize()).all() or (dates.day_of_week > 4).any():
        return None
    days = stamps.astype("datetime64[D]")
    if not (np.diff(days) > _DAY).any():
        return None
    gaps = np.busday_count(days[:-1], days[1:])
    if np.mean(gaps == 1) < REGULAR_SHARE:
        return None

    def following(steps):
        ahead = np.busday_offset(days[-1], np.arange(1, steps + 1), roll="forward")
        return [pd.Timestamp(day) for day in ahead]

    return {"unit": "business days", "regular": True, "season": 5,
            "n_uneven": int(np.count_nonzero(gaps != 1)), "next": following}


def _written_dates(keys):
    """Dates written as whole numbers YYYYMMDD, as dates; None for any other numbers."""
    if not all(is_date_number(int(key)) and key == int(key) for key in keys):
        return None
    return pd.to_datetime([str(int(key)) for key in keys],
                          format="%Y%m%d").to_numpy("datetime64[ns]")


def read_spacing(keys, form):
    """The spacing of one series' timestamps, sorted and distinct.

    `unit`, whether it is `regular`, the `season` usual for the unit (1: none), the number
    of gaps that are not one unit (`n_uneven`), and `next(steps)`, the timestamps that
    follow the last one, or None where the rows are not evenly spaced.
    """
    keys = np.asarray(keys)
    if len(keys) < 3:
        return _none()
    if form == "numeric":
        dates = _written_dates(keys)
        if dates is not None:
            found = read_spacing(dates, "datetime")
            if found["next"] is not None:
                as_dates = found["next"]
                found["next"] = lambda steps: [int(stamp.strftime("%Y%m%d"))
                                               for stamp in as_dates(steps)]
            return found
        gaps = np.diff(keys)
        values, counts = np.unique(gaps, return_counts=True)
        gap = values[np.argmax(counts)]
        if counts.max() / len(gaps) < REGULAR_SHARE:
            return _none()
        return {"unit": f"{gap:g} apart" if gap != 1 else "one apart", "regular": True,
                "season": 1, "n_uneven": int(len(gaps) - counts.max()),
                "next": lambda steps: [keys[-1] + gap * k for k in range(1, steps + 1)]}
    for reading in (_months, _business_days):
        found = reading(keys)
        if found is not None:
            return found
    gaps = np.diff(keys).astype("timedelta64[ns]").astype(np.int64)
    values, counts = np.unique(gaps, return_counts=True)
    gap = int(values[np.argmax(counts)])
    if counts.max() / len(gaps) < REGULAR_SHARE:
        return _none()
    name, season = _FIXED.get(gap / 1e9, (f"every {pd.Timedelta(gap)}", 1))
    return {"unit": name, "regular": True, "season": season,
            "n_uneven": int(len(gaps) - counts.max()),
            "next": lambda steps: [pd.Timestamp(keys[-1]) + pd.Timedelta(gap * k)
                                   for k in range(1, steps + 1)]}


__all__ = ["read_spacing", "MAX_SEASON"]
