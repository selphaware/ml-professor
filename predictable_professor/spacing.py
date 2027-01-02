"""How far apart the rows of a series are: its unit, its usual season and its next dates.

Rows are put in order by the moment they stand for. The calendar (months, business days, days
and weeks) is read on the clock the table is written in, and so are the dates that follow: a day
in London starts at midnight there, whatever UTC says (D101).
"""
import datetime

import numpy as np
import pandas as pd

from predictable_professor.columns import is_date_number
from predictable_professor.split import read_time

REGULAR_SHARE = 0.9     # the share of the gaps that must be one unit long
TRADING_SHARE = 0.75    # of rows on a month's first or last weekday; holidays move the others
MAX_SEASON = 60

_DAY = np.timedelta64(1, "D")
_DAY_NS = 86400 * 10 ** 9
# A fixed gap in seconds: the unit's name and the season usual for it.
_FIXED = {1800: ("half-hourly", 48), 3600: ("hourly", 24), 86400: ("daily", 7),
          7 * 86400: ("weekly", 52)}
# Whole months apart: the unit's name and its season.
_MONTHS = {1: ("monthly", 12), 3: ("quarterly", 4), 6: ("half-yearly", 2), 12: ("yearly", 1)}
FIRST_MONTH_NUMBER, LAST_MONTH_NUMBER = 190001, 210012
OUT_OF_RANGE = (pd.errors.OutOfBoundsDatetime, OverflowError)


# ------------------------------------------------------------ the clock

def _as_dates(values):
    """A column of Python dates or datetimes as pandas' own type; any other as it is."""
    if values.dtype != object:
        return values
    present = values[values.notna()]
    if len(present) == 0 or not all(isinstance(v, datetime.date) for v in present):
        return values
    try:
        return pd.to_datetime(values)
    except (ValueError, TypeError, OverflowError):
        return values


def read_clock(values, rows):
    """The time column of the usable `rows`: `(keys, form, local, zone, to_local)`.

    `keys` and `form` are `read_time`'s, in the order of `rows`; datetimes with a zone are in UTC.
    `local` are the same times on the clock the table is written in, `zone` the name of that
    clock (None where the table gives none), and `to_local(keys)` puts later moments on it.
    """
    values = _as_dates(values)
    keys, form = read_time(values, rows=rows)
    keys = np.asarray(keys)

    def same(moments):
        return moments

    if form == "numeric":
        whole = np.all(np.isfinite(keys)) and np.all(keys == np.floor(keys)) and (
            len(keys) == 0 or np.abs(keys).max() <= 2 ** 53)
        return keys, form, keys.astype(np.int64) if whole else keys, None, same
    written = values.reset_index(drop=True).iloc[rows]
    if form == "datetime":
        zone = getattr(written.dt, "tz", None)
        if zone is None:
            return keys, form, keys, None, same

        def on_the_clock(moments):
            moved = pd.DatetimeIndex(np.asarray(moments)).tz_localize("UTC").tz_convert(zone)
            return moved.tz_localize(None).to_numpy("datetime64[ns]")

        return keys, form, on_the_clock(keys), str(zone), on_the_clock
    ends = written.astype(str).str.extract(r"(Z|[+-]\d{2}:\d{2})$")[0]
    if ends.isna().all():
        return keys, form, keys, None, same
    offsets = pd.to_timedelta(ends.map(_offset)).to_numpy("timedelta64[ns]")
    # A named zone is not known from offsets alone: later moments take the last row's.
    last = offsets[int(np.argmax(keys))] if len(keys) else np.timedelta64(0, "ns")
    distinct = sorted(set(ends.replace({"Z": "+00:00"})))
    named = ("UTC" if distinct == ["+00:00"] else
             " and ".join(f"UTC{offset}" for offset in distinct[:2]) if len(distinct) <= 2
             else "offsets as written")
    return keys, form, keys + offsets, named, lambda moments: np.asarray(moments) + last


def _offset(text):
    if text == "Z":
        return pd.Timedelta(0)
    size = pd.Timedelta(hours=int(text[1:3]), minutes=int(text[4:6]))
    return -size if text[0] == "-" else size


def stamp(key, form):
    """A time as the output writes it: ISO text, or a number, whole where they all are."""
    if form != "numeric":
        return pd.Timestamp(key).isoformat()
    return int(key) if isinstance(key, (int, np.integer)) else float(key)


# ------------------------------------------------------------ the spacing

def _none(unit="irregular"):
    return {"unit": unit, "regular": False, "season": 1, "n_uneven": None, "next": None}


def _days_and_hour(local):
    """The dates of the rows and the one time of day they share, or None where they differ."""
    dates = pd.DatetimeIndex(local)
    days = dates.normalize()
    hours = dates - days
    if not (hours == hours[0]).all():
        return None, None
    return days, hours[0]


def _same_weekday(dates):
    """The third Friday of the month, say: one weekday, in the same week of each month."""
    return dates.day_of_week.nunique() == 1 and ((dates.day - 1) // 7).nunique() == 1


def _following_months(dates, gap):
    """`next` for rows `gap` months apart, by the rule their days of the month follow; None
    where they follow none, and the next dates are not known."""
    last = dates[-1]
    usual = int(dates.day.max())
    ends = dates.days_in_month
    weekdays = bool((dates.day_of_week <= 4).all())

    def months_on(k):
        return (last.replace(day=1) + pd.DateOffset(months=gap * k))

    if (dates.day == ends).all() and (usual == 31 or dates.day.nunique() > 1):
        return lambda k: months_on(k) + pd.offsets.MonthEnd(0)
    if (dates.day == np.minimum(usual, ends)).all():
        return lambda k: months_on(k) + pd.Timedelta(
            days=min(usual, months_on(k).days_in_month) - 1)
    if _same_weekday(dates):
        weekday, week = int(dates.day_of_week[0]), int((dates.day[0] - 1) // 7)
        return lambda k: months_on(k) + pd.Timedelta(
            days=(weekday - months_on(k).day_of_week) % 7 + 7 * week)
    if not weekdays:
        return None
    firsts = dates.to_period("M").to_timestamp()
    if np.mean(dates == firsts + pd.offsets.BMonthEnd(0)) >= TRADING_SHARE:
        return lambda k: months_on(k) + pd.offsets.BMonthEnd(0)
    if np.mean(dates == firsts + pd.offsets.BMonthBegin(0)) >= TRADING_SHARE:
        return lambda k: months_on(k) + pd.offsets.BMonthBegin(0)
    return None


def _months(local):
    """Months, quarters or years: at most one row in a month, on the same day of it (cut to
    the month's length) or the same weekday of the same week, or always in its first or last
    week (a first or last trading day)."""
    dates, hour = _days_and_hour(local)
    if dates is None:
        return None
    same_day = (dates.day == np.minimum(int(dates.day.max()), dates.days_in_month)).all()
    if not (same_day or _same_weekday(dates) or (dates.day >= 25).all()
            or (dates.day <= 7).all()):
        return None
    gaps = np.diff(np.asarray(dates.year * 12 + dates.month, dtype=np.int64))
    values, counts = np.unique(gaps, return_counts=True)
    gap = int(values[np.argmax(counts)])
    share = counts.max() / len(gaps)
    if gap not in _MONTHS or share < REGULAR_SHARE or gaps.min() < 1:
        return None
    name, season = _MONTHS[gap]
    rule = _following_months(dates, gap)
    following = None if rule is None else (
        lambda steps: [rule(k) + hour for k in range(1, steps + 1)])
    return {"unit": name, "regular": True, "season": season,
            "n_uneven": int(np.count_nonzero(gaps != gap)), "next": following}


def _business_days(local):
    """Monday to Friday only, with at most a tenth of the gaps longer than one such day."""
    dates, hour = _days_and_hour(local)
    if dates is None or (dates.day_of_week > 4).any():
        return None
    days = dates.to_numpy("datetime64[ns]").astype("datetime64[D]")
    if not (np.diff(days) > _DAY).any():
        return None
    gaps = np.busday_count(days[:-1], days[1:])
    if np.mean(gaps == 1) < REGULAR_SHARE:
        return None

    def following(steps):
        ahead = np.busday_offset(days[-1], np.arange(1, steps + 1), roll="forward")
        return [pd.Timestamp(day) + hour for day in ahead]

    return {"unit": "business days", "regular": True, "season": 5,
            "n_uneven": int(np.count_nonzero(gaps != 1)), "next": following}


def _fixed(moments, to_local):
    """One gap throughout: a number of days or weeks, or of hours, minutes or seconds."""
    gaps = np.diff(moments).astype("timedelta64[ns]").astype(np.int64)
    values, counts = np.unique(gaps, return_counts=True)
    gap = int(values[np.argmax(counts)])
    if counts.max() / len(gaps) < REGULAR_SHARE:
        return None
    name, season = _FIXED.get(gap / 1e9, (f"every {pd.Timedelta(gap)}", 1))

    def following(steps):
        return [pd.Timestamp(to_local(np.array([pd.Timestamp(moments[-1])
                                                + pd.Timedelta(gap * k)],
                                               dtype="datetime64[ns]"))[0])
                for k in range(1, steps + 1)]

    return {"gap": gap, "unit": name, "regular": True, "season": season,
            "n_uneven": int(len(gaps) - counts.max()), "next": following}


def _written_as_numbers(keys):
    """Dates written as whole numbers YYYYMMDD, or months written YYYYMM, as dates and the
    pattern they are written in; `(None, None)` for any other numbers."""
    if not all(float(key).is_integer() for key in keys):
        return None, None
    whole = [int(key) for key in keys]
    if all(is_date_number(key) for key in whole):
        pattern = "%Y%m%d"
    elif all(FIRST_MONTH_NUMBER <= key <= LAST_MONTH_NUMBER and 1 <= key % 100 <= 12
             for key in whole):
        pattern = "%Y%m"
    else:
        return None, None
    return (pd.to_datetime([str(key) for key in whole], format=pattern)
            .to_numpy("datetime64[ns]"), pattern)


def _read_numbers(keys):
    dates, pattern = _written_as_numbers(keys)
    if dates is not None:
        found = read_spacing(dates, "datetime")
        if pattern == "%Y%m%d" or found["unit"] in {name for name, _ in _MONTHS.values()}:
            if found["next"] is not None:
                as_dates = found["next"]
                found["next"] = lambda steps: [int(date.strftime(pattern))
                                               for date in as_dates(steps)]
            return found
    gaps = np.diff(keys)
    values, counts = np.unique(gaps, return_counts=True)
    gap = values[np.argmax(counts)]
    if counts.max() / len(gaps) < REGULAR_SHARE:
        return _none()
    if np.issubdtype(keys.dtype, np.integer):       # exact, and never past the end of the type
        first, step = int(keys[-1]), int(gap)
    else:
        first, step = keys[-1], gap
    return {"unit": f"{gap:g} apart" if gap != 1 else "one apart", "regular": True,
            "season": 1, "n_uneven": int(len(gaps) - counts.max()),
            "next": lambda steps: [first + step * k for k in range(1, steps + 1)]}


def read_spacing(keys, form, local=None, to_local=None):
    """The spacing of one series' timestamps, sorted and distinct.

    `unit`, whether it is `regular`, the `season` usual for the unit (1: none), the number
    of gaps that are not one unit (`n_uneven`), and `next(steps)`, the times that follow the
    last one on the table's own clock (`local`, `to_local`: see `read_clock`), or None where
    the rows are not evenly spaced or follow no day of the month.
    """
    keys = np.asarray(keys)
    if len(keys) < 3:
        return _none()
    if form == "numeric":
        return _read_numbers(keys if local is None else np.asarray(local))
    local = keys if local is None else np.asarray(local)
    to_local = to_local or (lambda moments: moments)
    for reading in (_months, _business_days):
        found = reading(local)
        if found is not None:
            return found
    # Whole days are counted on the clock, where a day may last 23 or 25 hours.
    days = _fixed(local, lambda moments: moments)
    if days is not None and days["gap"] % _DAY_NS == 0:
        return days
    return _fixed(keys, to_local) or _none()


__all__ = ["read_clock", "read_spacing", "stamp", "MAX_SEASON", "OUT_OF_RANGE"]
