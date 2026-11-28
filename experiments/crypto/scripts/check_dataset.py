"""Independent checks of the built BTC daily dataset: tables A to F.

    python check_dataset.py

Prints one line per check, PASS or FAIL with the reason (some checks add
indented detail lines under theirs). Exits 0 only when checks 1 to 6, 8 and
9 pass; check 7 is a report. It does not import labels.py, features.py,
build_dataset.py or backtest_swing.py: it reads the raw and built files,
recomputes what it checks in its own code, and runs build_dataset.py and
backtest_swing.py only in separate processes (check 9 counts
backtest_swing's random draws in one). Its temporary folders are made
under data/scratch/ and removed.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RAW = DATA / "raw"
BUILT = DATA / "built"
PROFILER = DATA / "profiler"
SCRATCH = DATA / "scratch"
BUILD = HERE / "build_dataset.py"
BACKTEST = HERE / "backtest_swing.py"
# Check 9's test of the random draw (ruling 45 as amended): on 10 days, two
# trips of 2 days (a trip of 2 days sells on day t and buys back on t+2),
# and a trip of 1 day with one of 5, where which trip comes last matters.
DRAW_CASES = ((10, (2, 2)), (10, (1, 5)))
UNIFORM_DRAWS = 100_000
UNIFORM_TOL = 0.01      # each arrangement's share within 0.01 of uniform
DAY = pd.Timedelta(days=1)

A_FIRST = pd.Timestamp("2012-12-17")   # ruling 12; table C's first row too
B_FIRST = pd.Timestamp("2019-12-09")   # ruling 13; table D's first row too
CM_LIVE_FROM = pd.Timestamp("2021-02-24")  # ruling 15
SEED = 20261128
N_DATES = 40
TOL = 1e-9
TABLES = ("a", "b", "c", "d")
FIRSTS = {"a": A_FIRST, "b": B_FIRST, "c": A_FIRST, "d": B_FIRST, "e": A_FIRST, "f": B_FIRST}
PROFILER_FILES = {f"{t}_{target}.csv": target for t in TABLES for target in ("up_7d", "down_7d")}

# Tables E and F and the turning-point targets (03-turning-points.md,
# rulings 35 to 47 and 48 onwards). The four exchange-flow columns of the
# prompt are not built (ruling 39).
TP_TABLES = ("a", "b", "e", "f")
TP_TARGETS = ("top_7d", "bottom_7d", "top_30d", "bottom_30d")
TP_H = {"top_7d": 7, "bottom_7d": 7, "top_30d": 30, "bottom_30d": 30}
TP_PROFILER_FILES = {f"{t}_{target}.csv": target for t in TP_TABLES for target in TP_TARGETS}
ALL_TARGETS = ("up_7d", "down_7d") + TP_TARGETS
TP_COLS = ["dd_30_sig", "dd_90_sig", "up_30_sig", "up_90_sig", "days_since_high_30",
           "days_since_low_30", "down_streak", "up_streak", "puell", "hash_ribbon",
           "hash_ribbon_days"]
F_ONLY_COLS = ["fund_neg_days_30", "fund_neg_streak", "fund_neg_sum_14", "fng", "fng_mean_7",
               "fng_chg_7", "fng_z_90", "fng_fear_days_30"]
TP_DROPPED = ("exnet_7", "exnet_30", "exsply_g30", "exsply_z365")
FNG = Path("fng") / "fng_all.json"
LABEL_NAMES = ("fwd_ret_7", "z_7", "class_7")
# Dates where a rule bites, always among the 40 (besides the four required):
# the 2015 Bitstamp gap, Coin Metrics rows that use an earlier day, and the
# Easter weekend of 2026, whose Saturday, Sunday and Monday (a TARGET
# closing day) all carry the fixing of Thursday 2026-04-02 (ruling 25).
RULE_DATES = ("2015-01-06", "2015-01-07", "2015-01-08", "2015-01-09",
              "2021-02-25", "2024-08-16", "2025-05-03",
              "2026-04-04", "2026-04-05", "2026-04-06",
              "2024-10-27")   # the row that would use the missing Fear and Greed day
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# The FX columns of tables C and D, in catalogue order (02-add-fx.md), and
# how many fixings before the row's own fixing each one reads.
FX_SERIES = ("eurusd", "usdjpy", "gbpusd", "usdchf", "audusd", "usdcad", "dxy")
FX_COLS = ([f"fx_{s}_{p}" for s in FX_SERIES
            for p in ("ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "vol_z_250")]
           + ["btc_dxy_corr_60"])
FX_REACH = {**{f"fx_{s}_ret_{n}": n for s in FX_SERIES for n in (1, 5, 20, 60)},
            **{f"fx_{s}_vol_20": 20 for s in FX_SERIES},
            **{f"fx_{s}_vol_z_250": 249 + 20 for s in FX_SERIES},
            "btc_dxy_corr_60": 60}
ECB_API = Path("ecb") / "exr_daily.csv"
ECB_CURRENCIES = ("USD", "JPY", "GBP", "CHF", "AUD", "CAD", "SEK")

# Check 8. Tables A and B as recorded before the FX session changed any
# script (reports/fx_sources.md, section 1), and the SHA-256 of
# manifest.json as it was before the ECB entry was added: the entries of
# Bitstamp, Coin Metrics and Binance re-serialise to exactly that file.
RECORDED = {
    "built/btc_daily_full.csv": "c2f44ab747f6e403c0a802c44ac677bb23a5080bbc62be604b0741e3b1abc72e",
    "built/build_info.json": "fecb623d730ffabf641212ad57984e70cce4835b3e1be3edce632f6bdfd4d72a",
    "profiler/a_down_7d.csv": "f962cdfc2063d1e1a12ee45b5c44a8cfe9f32a9390722e1e61b885e6a0483383",
    "profiler/a_short_down_7d.csv": "7d8d34e00a2f8db4b8a1122e71756c04d27e8017a8e2af39a5fd5ab4b00bfa60",
    "profiler/a_short_up_7d.csv": "d067c2285c422f291a6b34a7b59b4474b914c89b12662c79c1a972c26dee7aae",
    "profiler/a_up_7d.csv": "64b652325c3c50c75223d53b89f2863b03db3e892c74e1f8f2d5dc9c6875903a",
    "profiler/b_down_7d.csv": "b3016a45489c765f96d0202c91a97c70c84364b5ffa3dd225d797edfe424a555",
    "profiler/b_up_7d.csv": "8c76019717bcd3ba9e585d203ed4b5056610548673bfbabb5d6e289e1c5f9d21",
}
PRE_FX_MANIFEST_SHA256 = "78c02d3c6641856f245bf7af3526187d1984743556bbfc27551d561ae9a9f187"

# Check 8, since the turning-point session: every file of data/built/ and
# data/profiler/ as recorded before any script changed
# (reports/tp_sources.md, section 1), and the SHA-256 of manifest.json as it
# was before the fng entry was added.
RECORDED_TP = {
    **RECORDED,
    "built/build_info_cd.json": "3773cb7efd21661a4be3aa8deb72126b70d45104a8b856afc84d5bc9cd14e7da",
    "built/fx_daily.csv": "95fca2cada1bc828daca45dd5bcb148e1300de9ea92f336e18d78d037a9b7b28",
    "profiler/c_down_7d.csv": "4e2552a51b44277797a7e3de0824d0764f4dfcd547d3f5d09f27d80502159aa0",
    "profiler/c_up_7d.csv": "3730bad52f2cca0a04b93644d6ec34f208b7e0dcb8e5def7a62234038e1b0ef2",
    "profiler/d_down_7d.csv": "29974a3b2056163988855299ed6baf98edf95cadfb8f16f9d63b814a4d42c7fb",
    "profiler/d_up_7d.csv": "840cdc27e16c9d1c89c0ad2e6fd47b1cfc07befc91591fa96afc6948f1bb80e8",
}
PRE_TP_MANIFEST_SHA256 = "9835f046397bcc1540451d3447dc932be5c46752d1fdb2c04596c8ab49a500b7"


# ----------------------------------------------------------------- read --

def manifest(raw: Path = RAW) -> dict:
    return json.loads((raw / "manifest.json").read_text(encoding="utf-8"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bitstamp_frame(raw: Path = RAW) -> pd.DataFrame:
    candles = {}
    for path in sorted((raw / "bitstamp").glob("ohlc_*.json")):
        for c in json.loads(path.read_bytes())["data"]["ohlc"]:
            candles[int(c["timestamp"])] = c
    frame = pd.DataFrame([candles[k] for k in sorted(candles)])
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"].astype("int64"), unit="s"))
    return frame[["open", "high", "low", "close", "volume"]].astype(float)


@functools.lru_cache(maxsize=None)
def ecb_rows(raw: str = str(RAW)) -> tuple[list, list]:
    """The header and rows of the ECB API file, parsed once."""
    text = (Path(raw) / ECB_API).read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    return rows[0], rows[1:]


def ecb_fixings(raw: Path = RAW) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Fixing dates, read in this file's own code: the dates with a value.

    Returns them, and those among them that lack one of the seven
    currencies (which have no value in any FX series).
    """
    header, rows = ecb_rows(str(raw))
    at = {name: header.index(name) for name in ("CURRENCY", "TIME_PERIOD", "OBS_VALUE")}
    seen: dict[str, set] = {}
    for r in rows:
        if r and r[at["OBS_VALUE"]].strip() and r[at["CURRENCY"]] in ECB_CURRENCIES:
            seen.setdefault(r[at["TIME_PERIOD"]], set()).add(r[at["CURRENCY"]])
    dates = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in seen))
    partial = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d, c in seen.items() if len(c) < 7))
    return dates, partial


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"date": str, "class_7": str, "cm_day": str, "fx_day": str,
                                    "fng_day": str},
                       keep_default_na=False, na_values=[""])


def numeric_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(all="ignore"):
        diff = np.abs(a - b)
        close = (diff <= TOL) | (diff <= TOL * np.maximum(np.abs(a), np.abs(b)))
    return both_nan | (close & ~np.isnan(a) & ~np.isnan(b))


def feature_columns() -> dict[str, list[str]]:
    """Each table's feature columns, from the header of its up_7d file."""
    cols = {t: pd.read_csv(PROFILER / f"{t}_up_7d.csv", nrows=0).columns.tolist()[1:-1]
            for t in TABLES}
    for t in ("e", "f"):
        cols[t] = pd.read_csv(PROFILER / f"{t}_top_7d.csv", nrows=0).columns.tolist()[1:-1]
    return cols


def runs_text(dates) -> str:
    days = sorted(pd.Timestamp(d) for d in dates)
    parts, start, prev = [], None, None
    for day in days + [None]:
        if day is not None and prev is not None and day == prev + DAY:
            prev = day
            continue
        if start is not None:
            n = (prev - start).days + 1
            parts.append(f"{start.date()}" if n == 1 else f"{start.date()}..{prev.date()} ({n})")
        start = prev = day
    return ", ".join(parts)


# --------------------------------------------------------- own labels --

def own_labels(k: float) -> pd.DataFrame:
    """z_t, the class and the targets, recomputed from raw Bitstamp."""
    bs = bitstamp_frame()
    last = pd.Timestamp(manifest()["bitstamp"]["last_complete_day"])
    bs = bs[bs.index <= last]
    first = bs.index.min()
    cal = pd.date_range(first, last, freq="D")
    close = bs["close"].where(bs["volume"] > 0).reindex(cal)
    present = close.notna().to_numpy()
    run, inside = 0, np.zeros(len(cal), dtype=bool)
    for i, p in enumerate(present):
        run = 0 if p else run + 1
        inside[i] = run >= 3
    c = close.to_numpy()
    r = np.full(len(c), np.nan)
    r[1:] = np.log(c[1:] / c[:-1])
    sigma = np.full(len(c), np.nan)
    for i in range(30, len(c)):          # returns i-29..i need closes from i-30
        if inside[i]:
            continue
        window = r[i - 29:i + 1]
        ok = window[~np.isnan(window)]
        if len(ok) >= 27:
            sigma[i] = float(np.std(ok, ddof=1))
    fwd = np.full(len(c), np.nan)
    fwd[:-7] = np.log(c[7:] / c[:-7])
    z = fwd / (sigma * math.sqrt(7))
    cls = np.where(np.isnan(z), "", np.where(z > k, "UP", np.where(z < -k, "DOWN", "RANGE")))
    return pd.DataFrame({"fwd": fwd, "z": z, "cls": cls, "sigma": sigma}, index=cal)


def own_turning() -> pd.DataFrame:
    """top_h and bottom_h, recomputed from raw Bitstamp in this file's own code."""
    bs = bitstamp_frame()
    last = pd.Timestamp(manifest()["bitstamp"]["last_complete_day"])
    bs = bs[bs.index <= last]
    cal = pd.date_range(bs.index.min(), last, freq="D")
    c = bs["close"].where(bs["volume"] > 0).reindex(cal).to_numpy()
    out = {}
    for name in TP_TARGETS:
        h = TP_H[name]
        v = np.full(len(c), np.nan)
        for i in range(len(c) - h):
            ahead = c[i + 1:i + h + 1]
            if np.isnan(c[i]) or np.isnan(ahead).any():
                continue
            v[i] = float(all(c[i] > a for a in ahead)) if name.startswith("top") \
                else float(all(c[i] < a for a in ahead))
        out[name] = v
    return pd.DataFrame(out, index=cal)


def check_turning_labels(state: dict) -> tuple[list, str]:
    """Check 1 for the four turning-point targets, in every file that holds them."""
    own = own_turning()
    problems = []
    files = [("built/tp_daily.csv", state["tp"])] + [
        (f"profiler/{n}", f) for n, f in state["tp_profilers"].items()]
    for name, frame in files:
        idx = pd.DatetimeIndex(frame["date"])
        for target in TP_TARGETS:
            if target not in frame.columns:
                continue
            want = own[target].reindex(idx).to_numpy()
            got = frame[target].to_numpy(dtype=float)
            if not numeric_equal(got, want).all():
                problems.append(f"{name} {target} differs on {int((~numeric_equal(got, want)).sum())} rows")
            values = set(pd.read_csv(DATA / name, usecols=[target], dtype=str,
                                     keep_default_na=False)[target])
            if not values <= {"0", "1", ""}:
                problems.append(f"{name} {target} holds {sorted(values - {'0', '1', ''})[:3]}")
    a_idx = pd.DatetimeIndex(state["tp"]["date"])
    blanks = {t: int(own[t].reindex(a_idx).isna().sum()) for t in TP_TARGETS}
    text = (f"top_7d, bottom_7d, top_30d and bottom_30d recomputed from raw Bitstamp agree on "
            f"every row of tp_daily.csv and the {len(state['tp_profilers'])} profiler files of "
            f"tables A, B, E and F, written as 0 and 1; on table A's rows they are blank on "
            + ", ".join(f"{n} {t}" for t, n in blanks.items()) + " rows, exactly where C_t or a "
            f"close of t+1..t+h is missing (the last h rows among them)")
    return problems, text


def own_k(z: pd.Series) -> float:
    rows = z[(z.index >= A_FIRST)].dropna()
    early = rows.iloc[: int(math.floor(0.75 * len(rows)))]
    return round(float(np.quantile(np.abs(early.to_numpy()), 1 / 3)), 2)


# --------------------------------------------------------------- checks --

def check_labels(state: dict):
    k = state["info"]["k"]
    lab = own_labels(k)
    state["labels"] = lab
    k_own = own_k(lab["z"])
    problems = []
    if k_own != k:
        problems.append(f"k by rule 5 is {k_own}, build_info says {k}")
    if state["info_cd"].get("k") != k:
        problems.append(f"build_info_cd.json says k = {state['info_cd'].get('k')}")
    full = state["full"]
    idx = pd.DatetimeIndex(full["date"])
    mine = lab.reindex(idx)
    if not numeric_equal(full["z_7"], mine["z"]).all():
        problems.append(f"z_7 differs on {int((~numeric_equal(full['z_7'], mine['z'])).sum())} rows")
    if not numeric_equal(full["fwd_ret_7"], mine["fwd"]).all():
        problems.append("fwd_ret_7 differs")
    cls = full["class_7"].fillna("").to_numpy()
    if (cls != mine["cls"].to_numpy()).any():
        problems.append(f"class_7 differs on {int((cls != mine['cls'].to_numpy()).sum())} rows")
    expected = {"up_7d": np.where(mine["cls"] == "", np.nan, (mine["cls"] == "UP").astype(float)),
                "down_7d": np.where(mine["cls"] == "", np.nan, (mine["cls"] == "DOWN").astype(float))}
    for name, frame in [("btc_daily_full.csv", full)] + list(state["profilers"].items()):
        for target in ("up_7d", "down_7d"):
            if target not in frame.columns:
                continue
            idx_f = pd.DatetimeIndex(frame["date"])
            want = pd.Series(expected[target], index=idx).reindex(idx_f).to_numpy()
            got = frame[target].to_numpy(dtype=float)
            if not numeric_equal(got, want).all():
                problems.append(f"{name} {target} differs on "
                                f"{int((~numeric_equal(got, want)).sum())} rows")
            raw_text = (PROFILER / name if name != "btc_daily_full.csv" else BUILT / name)
            values = set(pd.read_csv(raw_text, usecols=[target], dtype=str,
                                     keep_default_na=False)[target])
            if not values <= {"0", "1", ""}:
                problems.append(f"{name} {target} holds {sorted(values - {'0', '1', ''})[:3]}")
    # C's targets are A's and D's are B's, row for row.
    for mine_t, theirs in (("c", "a"), ("d", "b")):
        for target in ("up_7d", "down_7d"):
            x = state["profilers"][f"{mine_t}_{target}.csv"]
            y = state["profilers"][f"{theirs}_{target}.csv"]
            if x["date"].tolist() != y["date"].tolist():
                problems.append(f"{mine_t}_{target}.csv's dates differ from {theirs}_{target}.csv's")
            elif not numeric_equal(x[target], y[target]).all():
                problems.append(f"{mine_t}_{target}.csv's targets differ from {theirs}_{target}.csv's")
    blank = int(np.isnan(mine["z"]).sum())
    tp_problems, tp_text = check_turning_labels(state)
    problems += tp_problems
    reason = (f"k = {k} (rule 5 recomputed: {k_own}); z, class, up_7d, down_7d recomputed from "
              f"raw Bitstamp agree on {len(full)} rows of btc_daily_full.csv and every row of the "
              f"8 profiler files; C's targets equal A's and D's equal B's, row for row; blank on "
              f"{blank} rows, exactly where C_t, C_t+7 or sigma30_t is missing")
    return (not problems, "; ".join(problems[:6]) if problems else reason, [f"    {tp_text}"])


def cut_raw(day: pd.Timestamp, src: Path, dst: Path) -> None:
    """Copy the raw folder as it was known at the close of ``day``."""
    close = day + DAY
    (dst / "bitstamp").mkdir(parents=True)
    (dst / "coinmetrics").mkdir()
    (dst / "binance").mkdir()
    (dst / "ecb").mkdir()
    (dst / "fng").mkdir()
    limit_s = int(day.timestamp())
    for path in sorted((src / "bitstamp").glob("*.json")):
        doc = json.loads(path.read_bytes())
        doc["data"]["ohlc"] = [c for c in doc["data"]["ohlc"] if int(c["timestamp"]) <= limit_s]
        (dst / "bitstamp" / path.name).write_bytes(json.dumps(doc).encode("utf-8"))
    # A day's completion time is one metric among the series files: read it
    # from all of them before cutting any.
    completion: dict[str, float] = {}
    for path in sorted((src / "coinmetrics").glob("series_*.json")):
        for row in json.loads(path.read_bytes())["data"]:
            if row.get("AssetEODCompletionTime") is not None:
                completion[row["time"]] = float(row["AssetEODCompletionTime"])
    for path in sorted((src / "coinmetrics").glob("*.json")):
        if not path.name.startswith("series_"):
            shutil.copyfile(path, dst / "coinmetrics" / path.name)
            continue
        doc = json.loads(path.read_bytes())
        kept = []
        for row in doc["data"]:
            d = pd.Timestamp(row["time"][:10])
            if d > day - DAY:
                continue
            if d >= CM_LIVE_FROM:
                done = completion.get(row["time"])
                if done is None or pd.Timestamp(int(done), unit="s") > close:
                    continue
            kept.append(row)
        doc["data"] = kept
        (dst / "coinmetrics" / path.name).write_bytes(json.dumps(doc).encode("utf-8"))
    limit_ms = int(day.timestamp()) * 1000
    close_ms = int(close.timestamp()) * 1000
    for path in sorted((src / "binance").glob("*.json")):
        rows = json.loads(path.read_bytes())
        if path.name.startswith("funding_"):
            rows = [r for r in rows if (r["fundingTime"] // 3_600_000) * 3_600_000 < close_ms]
        else:
            rows = [r for r in rows if r[0] <= limit_ms]
        (dst / "binance" / path.name).write_bytes(json.dumps(rows).encode("utf-8"))
    # Ruling 25: the API file cut to fixing dates on or before the day. The
    # fixing of F is published by about 16:00 CET on F, before F's close.
    # The zip and the probes are not read by the build (ruling 21).
    header, rows = ecb_rows(str(src))
    at = header.index("TIME_PERIOD")
    limit = day.strftime("%Y-%m-%d")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(r for r in rows if r and r[at] <= limit)
    (dst / ECB_API).write_bytes(out.getvalue().encode("utf-8"))
    # Fear and Greed, cut by the lag rule: row t takes the value of day t-1
    # (ruling 46), so the copy keeps the values dated on or before t-1, in
    # the file's own layout.
    doc = json.loads((src / FNG).read_bytes())
    doc["data"] = [r for r in doc["data"] if int(r["timestamp"]) <= limit_s - 86400]
    (dst / FNG).write_bytes(json.dumps(doc).encode("utf-8"))
    man = manifest(src)
    for entry in man.values():
        entry["last_complete_day"] = day.strftime("%Y-%m-%d")
        entry["cut_for_check"] = True
    (dst / "manifest.json").write_bytes(json.dumps(man, indent=2).encode("utf-8"))


def run_build(raw: Path, out: Path, k: float | None,
              unchecked: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-B", str(BUILD), "--raw", str(raw), "--out", str(out)]
    if k is not None:
        cmd += ["--k", repr(k)]
    if unchecked:
        cmd.append("--k-unchecked")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def check_point_in_time(state: dict):
    full, fxd = state["full"], state["fx"]
    k = state["info"]["k"]
    cols = state["columns"]
    dates = pd.DatetimeIndex(full["date"])
    date_set = set(dates)
    last_target = dates[full["up_7d"].notna().to_numpy()].max()
    chosen = [A_FIRST, B_FIRST, last_target, dates.max()]
    chosen += [pd.Timestamp(d) for d in RULE_DATES]
    chosen = list(dict.fromkeys(d for d in chosen if d in date_set))
    rng = np.random.default_rng(SEED)
    taken = set(chosen)
    rest = [d for d in dates if d not in taken]
    picks = rng.choice(len(rest), size=N_DATES - len(chosen), replace=False)
    chosen += [rest[i] for i in sorted(picks)]
    chosen = sorted(chosen)
    fixings, _ = ecb_fixings()
    fixing_set = set(fixings)
    kinds = {"Saturday": [d for d in chosen if d.day_of_week == 5],
             "Sunday": [d for d in chosen if d.day_of_week == 6],
             "weekday with no fixing (a TARGET closing day)":
                 [d for d in chosen if d.day_of_week < 5 and d not in fixing_set]}
    lacking = [name for name, days in kinds.items() if not days]
    details = [f"    dates: {', '.join(d.strftime('%Y-%m-%d') for d in chosen)}",
               "    among them: " + "; ".join(f"{name} {', '.join(str(d.date()) for d in days)}"
                                             for name, days in kinds.items())]
    if lacking:
        return False, f"the {len(chosen)} dates hold no {', '.join(lacking)}", details

    problems = []
    # Every row takes the latest fixing date on or before it.
    pos = fixings.searchsorted(dates, side="right") - 1
    want = pd.DatetimeIndex(fixings[np.clip(pos, 0, None)])
    got = pd.DatetimeIndex(fxd["fx_day"])
    if (pos < 0).any() or not (pd.DatetimeIndex(fxd["date"]) == dates).all() \
            or not (got == want).all():
        problems.append("fx_daily.csv: fx_day is not the latest fixing date on or before the row")

    refs = {"built/btc_daily_full.csv": (full, list(dict.fromkeys(cols["a"] + cols["b"])), "cm_day"),
            "built/fx_daily.csv": (fxd, FX_COLS, "fx_day"),
            "profiler/c_up_7d.csv": (state["profilers"]["c_up_7d.csv"], cols["c"], None),
            "profiler/d_up_7d.csv": (state["profilers"]["d_up_7d.csv"], cols["d"], None),
            "built/tp_daily.csv": (state["tp"], TP_COLS + F_ONLY_COLS, "fng_day"),
            "profiler/e_top_7d.csv": (state["tp_profilers"]["e_top_7d.csv"], cols["e"], None),
            "profiler/f_top_7d.csv": (state["tp_profilers"]["f_top_7d.csv"], cols["f"], None)}
    refs = {n: (f.set_index(pd.DatetimeIndex(f["date"])), c, t) for n, (f, c, t) in refs.items()}
    SCRATCH.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="pit_", dir=SCRATCH))

    def one(day: pd.Timestamp):
        folder = base / day.strftime("%Y%m%d")
        cut_raw(day, RAW, folder / "raw")
        done = run_build(folder / "raw", folder / "out", k, unchecked=True)
        if done.returncode != 0:
            return day, None, f"build failed: {done.stderr.strip()[-300:]}"
        compared, bad_cells = {}, []
        for name, (ref_all, columns, text_col) in refs.items():
            cut = read_table(folder / "out" / name)
            if not len(cut):
                if name.endswith(("d_up_7d.csv", "f_top_7d.csv")) and day < B_FIRST:
                    continue
                return day, None, f"{name} has no rows"
            cut = cut.set_index(pd.DatetimeIndex(cut["date"]))
            if cut.index.max() != day:
                return day, None, f"{name}: last row {cut.index.max().date()}, not {day.date()}"
            ref = ref_all.loc[cut.index]
            for c in columns:
                ok = numeric_equal(cut[c].to_numpy(dtype=float), ref[c].to_numpy(dtype=float))
                if not ok.all():
                    bad_cells += [(d, f"{name}:{c}") for d in cut.index[~ok]]
            if text_col and (cut[text_col].fillna("") != ref[text_col].fillna("")).any():
                bad_cells.append((None, f"{name}:{text_col}"))
            compared[name] = len(cut)
        info = json.loads((folder / "out" / "built" / "build_info.json").read_text(encoding="utf-8"))
        rule5 = (info.get("k_rule") or {}).get("k")
        on_day = [c for d, c in bad_cells if d == day]
        return day, (compared, len(bad_cells), on_day, rule5), None

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        results = list(pool.map(one, chosen))
    shutil.rmtree(base, ignore_errors=True)
    rows_compared: dict[str, int] = {}
    other_k = 0
    for day, res, err in results:
        if err:
            problems.append(f"{day.date()}: {err}")
            continue
        compared, n_bad, on_day, rule5 = res
        for name, n in compared.items():
            rows_compared[name] = rows_compared.get(name, 0) + n
        other_k += rule5 is not None and rule5 != k
        if on_day:
            problems.append(f"{day.date()}: its own row differs in {', '.join(on_day[:6])}")
        elif n_bad:
            problems.append(f"{day.date()}: {n_bad} cells of earlier rows differ")
    details.append("    rows compared: " + ", ".join(f"{n} {v}" for n, v in rows_compared.items()))
    if problems:
        return False, "; ".join(problems[:6]), details
    n_cols = len(set(cols["c"]) | set(cols["d"]) | set(cols["e"]) | set(cols["f"]))
    return True, (f"{len(chosen)} dates (seed {SEED}; the first rows of tables A to F, the last row "
                  f"with a target, the last row, and {', '.join(RULE_DATES)} among them): each "
                  f"rebuilt from raw data cut at its close, the ECB file cut to fixing dates on or "
                  f"before it and the Fear and Greed file to values dated before it, with k = {k} "
                  f"(--k-unchecked: rule 5 on the cut history gives another k on {other_k} of "
                  f"them); its row and every earlier row agree in all {n_cols} feature columns of "
                  f"tables A to F within {TOL}, and in cm_day, fx_day and fng_day; every row of "
                  f"fx_daily.csv takes the latest fixing date on or before it"), details


def check_turning_files(state: dict) -> tuple[list, str]:
    """Check 3 for the 16 turning-point profiler files and tp_daily.csv."""
    problems = []
    cols = state["columns"]
    expected = {"a": cols["a"], "b": cols["b"], "e": cols["a"] + TP_COLS,
                "f": cols["b"] + TP_COLS + F_ONLY_COLS}
    if cols["e"] != expected["e"] or cols["f"] != expected["f"]:
        problems.append("E is not A's columns followed by the 11, or F not B's followed by the "
                        "11 and the 8")
    dropped = [c for c in TP_DROPPED if c in cols["e"] or c in cols["f"]]
    if dropped:
        problems.append(f"dropped columns are present: {dropped} (ruling 39)")
    full = state["full"].set_index("date")
    for name, target in TP_PROFILER_FILES.items():
        frame = state["tp_profilers"][name]
        header = frame.columns.tolist()
        if header[0] != "date" or header[-1] != target:
            problems.append(f"{name}: not date first and {target} last")
        if sum(h in ALL_TARGETS for h in header) != 1:
            problems.append(f"{name}: not exactly one target")
        for bad in LABEL_NAMES + ("cm_day", "fx_day", "fng_day", "sigma30"):
            if bad in header:
                problems.append(f"{name} holds {bad}")
        if header[1:-1] != expected[name[0]]:
            problems.append(f"{name}: feature columns are not table {name[0].upper()}'s")
        ref = full.reindex(frame["date"])
        labels = {"fwd_ret_7": ref["fwd_ret_7"].to_numpy(dtype=float),
                  "z_7": ref["z_7"].to_numpy(dtype=float),
                  **{x: state["tp"].set_index("date").reindex(frame["date"])[x].to_numpy(dtype=float)
                     for x in TP_TARGETS}}
        for col in header[1:-1]:
            values = frame[col].to_numpy(dtype=float)
            for label, lv in labels.items():
                both = ~np.isnan(values) & ~np.isnan(lv)
                if both.sum() > 10 and numeric_equal(values[both], lv[both]).all():
                    problems.append(f"{name}: {col} equals {label}")
    texts = {name: (PROFILER / name).read_text(encoding="utf-8").splitlines()
             for name in TP_PROFILER_FILES}
    old = {t: (PROFILER / f"{t}_up_7d.csv").read_text(encoding="utf-8").splitlines()
           for t in ("a", "b")}
    for t in TP_TABLES:
        stripped = [[line.rsplit(",", 1)[0] for line in texts[f"{t}_{x}.csv"]] for x in TP_TARGETS]
        if any(s != stripped[0] for s in stripped[1:]):
            problems.append(f"table {t.upper()}'s four target files differ apart from the target")
        if t in old and stripped[0] != [line.rsplit(",", 1)[0] for line in old[t]]:
            problems.append(f"{t}_top_7d.csv does not carry exactly {t}_up_7d.csv's columns and values")
    # E's lines begin with A's features as written, and F's with B's.
    for mine_t, theirs in (("e", "a"), ("f", "b")):
        mine_lines, their_lines = texts[f"{mine_t}_top_7d.csv"], old[theirs]
        if len(mine_lines) != len(their_lines) or any(
                not m.startswith(x.rsplit(",", 1)[0] + ",") for m, x in zip(mine_lines, their_lines)):
            problems.append(f"{mine_t}_top_7d.csv's lines do not begin with {theirs}_up_7d.csv's "
                            f"features, as written")
    e = state["tp_profilers"]["e_top_7d.csv"].set_index("date")
    f = state["tp_profilers"]["f_top_7d.csv"].set_index("date")
    common = f.index.intersection(e.index)
    if len(common) != len(f):
        problems.append("table F has dates that table E lacks")
    for c in TP_COLS:
        if not numeric_equal(e.loc[common, c], f.loc[common, c]).all():
            problems.append(f"{c} differs between tables E and F")
    tp = state["tp"]
    if tp.columns.tolist() != ["date", "fng_day"] + TP_COLS + F_ONLY_COLS + list(TP_TARGETS):
        problems.append("tp_daily.csv is not date, fng_day, the 11, the 8 and the four targets")
    else:
        tpi = tp.set_index("date")
        if tpi.index.tolist() != e.index.tolist():
            problems.append("tp_daily.csv's dates are not table E's")
        else:
            for c in TP_COLS:
                if not numeric_equal(tpi[c], e[c]).all():
                    problems.append(f"{c} differs between tp_daily.csv and table E")
            for c in F_ONLY_COLS:
                if not numeric_equal(tpi.loc[f.index, c], f[c]).all():
                    problems.append(f"{c} differs between tp_daily.csv and table F")
    text = (f"16 turning-point files: date, then {len(cols['a'])} (A), {len(cols['b'])} (B), "
            f"{len(cols['e'])} (E) or {len(cols['f'])} (F) features, then one of the four targets; "
            f"E is A's columns followed by the {len(TP_COLS)}, F is B's followed by the "
            f"{len(TP_COLS)} and the {len(F_ONLY_COLS)}; the A and B files are a_up_7d.csv's and "
            f"b_up_7d.csv's lines with another target; E's lines begin with A's features as "
            f"written and F's with B's; the {len(TP_COLS)} shared columns equal in E and F on "
            f"{len(common)} common dates, and in tp_daily.csv; no feature equals a target, the "
            f"forward return or z; the four exchange-flow columns are absent (ruling 39)")
    return problems, text


def check_one_target(state: dict):
    problems = []
    cols = state["columns"]
    full = state["full"]
    expected = {"a": cols["a"], "b": cols["b"], "c": cols["a"] + FX_COLS, "d": cols["b"] + FX_COLS}
    for name, target in PROFILER_FILES.items():
        frame = state["profilers"][name]
        header = frame.columns.tolist()
        if header[0] != "date":
            problems.append(f"{name}: first column is {header[0]}")
        if header[-1] != target:
            problems.append(f"{name}: last column is {header[-1]}, not {target}")
        if sum(h in ("up_7d", "down_7d") for h in header) != 1:
            problems.append(f"{name}: not exactly one target")
        for bad in LABEL_NAMES + ("cm_day", "fx_day", "sigma30"):
            if bad in header:
                problems.append(f"{name} holds {bad}")
        if header[1:-1] != expected[name[0]]:
            problems.append(f"{name}: feature columns are not table {name[0].upper()}'s "
                            f"(A's, or B's, followed by the 43 FX columns for C and D)")
        ref = full.set_index("date").reindex(frame["date"])
        label_values = {"fwd_ret_7": ref["fwd_ret_7"].to_numpy(dtype=float),
                        "z_7": ref["z_7"].to_numpy(dtype=float),
                        "class_7": ref["class_7"].map({"UP": 1.0, "RANGE": 0.0, "DOWN": -1.0})
                        .to_numpy(dtype=float)}
        for col in header[1:-1]:
            values = frame[col].to_numpy(dtype=float)
            for label, lv in label_values.items():
                both = ~np.isnan(values) & ~np.isnan(lv)
                if both.sum() > 10 and numeric_equal(values[both], lv[both]).all():
                    problems.append(f"{name}: {col} equals {label}")
    texts = {name: (PROFILER / name).read_text(encoding="utf-8").splitlines()
             for name in PROFILER_FILES}
    for t in TABLES:
        strip = [[line.rsplit(",", 1)[0] for line in texts[f"{t}_{x}.csv"]]
                 for x in ("up_7d", "down_7d")]
        if strip[0] != strip[1]:
            problems.append(f"{t}_up_7d.csv and {t}_down_7d.csv differ apart from the target")
    # C's lines begin with A's features as written, and D's with B's.
    for mine_t, theirs in (("c", "a"), ("d", "b")):
        mine_lines, their_lines = texts[f"{mine_t}_up_7d.csv"], texts[f"{theirs}_up_7d.csv"]
        if len(mine_lines) != len(their_lines) or any(
                not m.startswith(t.rsplit(",", 1)[0] + ",") for m, t in zip(mine_lines, their_lines)):
            problems.append(f"{mine_t}_up_7d.csv's lines do not begin with "
                            f"{theirs}_up_7d.csv's features, as written")
    up = {t: state["profilers"][f"{t}_up_7d.csv"].set_index("date") for t in TABLES}
    missing = [c for c in cols["a"] if c not in cols["b"]]
    if missing:
        problems.append(f"table A columns not in table B: {missing[:5]}")
    common = up["b"].index.intersection(up["a"].index)
    if len(common) != len(up["b"]):
        problems.append("table B has dates that table A lacks")
    for c in cols["a"]:
        if c in up["b"].columns and not numeric_equal(up["a"].loc[common, c],
                                                      up["b"].loc[common, c]).all():
            problems.append(f"{c} differs between tables A and B")
    for mine_t, theirs in (("c", "a"), ("d", "b")):
        if up[mine_t].index.tolist() != up[theirs].index.tolist():
            problems.append(f"table {mine_t.upper()}'s dates are not table {theirs.upper()}'s")
            continue
        for c in cols[theirs]:
            if not numeric_equal(up[mine_t][c], up[theirs][c]).all():
                problems.append(f"{c} differs between tables {theirs.upper()} and {mine_t.upper()}")
    cd = up["d"].index.intersection(up["c"].index)
    for c in FX_COLS:
        if not numeric_equal(up["c"].loc[cd, c], up["d"].loc[cd, c]).all():
            problems.append(f"{c} differs between tables C and D")
    fxd = state["fx"]
    if fxd.columns.tolist() != ["date", "fx_day"] + FX_COLS:
        problems.append("fx_daily.csv is not date, fx_day and the 43 FX columns in order")
    else:
        f = fxd.set_index("date")
        if f.index.tolist() != up["c"].index.tolist():
            problems.append("fx_daily.csv's dates are not table C's")
        else:
            for c in FX_COLS:
                if not numeric_equal(f[c], up["c"][c]).all():
                    problems.append(f"{c} differs between fx_daily.csv and table C")
    tp_problems, tp_text = check_turning_files(state)
    problems += tp_problems
    if problems:
        return False, "; ".join(problems[:6]), []
    return True, (f"eight profiler files: date, then {len(cols['a'])} (A), {len(cols['b'])} (B), "
                  f"{len(cols['c'])} (C) or {len(cols['d'])} (D) features, then one target; C is "
                  f"A's columns followed by the {len(FX_COLS)} FX columns, D is B's followed by "
                  f"the same, in the same order in the up and down files; no column holds or "
                  f"equals the forward return, z or the class; up and down files identical apart "
                  f"from the target; A's columns all in B with equal values on {len(common)} "
                  f"common dates; C's lines begin with A's features as written, D's with B's; "
                  f"the FX columns equal in C, D and fx_daily.csv on {len(cd)} common dates"), \
        [f"    {tp_text}"]


def check_rows(state: dict):
    problems = []
    man = manifest()
    last = pd.Timestamp(man["bitstamp"]["last_complete_day"])
    others = {s: e["last_complete_day"] for s, e in man.items()}
    if len(set(others.values())) != 1:
        problems.append(f"sources fetched for different last days: {others}")
    n_files = 0
    for source, entry in man.items():
        for f in entry["files"]:
            n_files += 1
            if sha256((RAW / f["file"]).read_bytes()) != f["sha256"]:
                problems.append(f"{f['file']} does not match its SHA-256 in the manifest")
    fixings, _ = ecb_fixings()
    if len(fixings) and fixings.max() > last:
        problems.append(f"the ECB file holds a fixing for {fixings.max().date()}, after {last.date()}")
    frames = {"btc_daily_full.csv": (state["full"], A_FIRST), "fx_daily.csv": (state["fx"], A_FIRST),
              **{n: (state["profilers"][n], FIRSTS[n[0]]) for n in PROFILER_FILES},
              "tp_daily.csv": (state["tp"], A_FIRST),
              **{n: (state["tp_profilers"][n], FIRSTS[n[0]]) for n in TP_PROFILER_FILES}}
    counts = {}
    for name, (frame, first) in frames.items():
        text = frame["date"].astype(str)
        if not text.map(lambda s: bool(ISO.match(s))).all():
            problems.append(f"{name}: a date is not ISO YYYY-MM-DD text")
        dates = pd.DatetimeIndex(text)
        if len(dates) > 1 and ((dates[1:] - dates[:-1]) != DAY).any():
            problems.append(f"{name}: dates do not rise by exactly one day")
        if dates[0] != first:
            problems.append(f"{name}: first row {dates[0].date()}, not {first.date()}")
        if dates[-1] != last:
            problems.append(f"{name}: last row {dates[-1].date()}, not {last.date()} (manifest)")
        for target in ("up_7d", "down_7d"):
            if target in frame.columns and frame[target].iloc[-7:].notna().any():
                problems.append(f"{name}: {target} not blank on the last seven rows")
        for target, h in TP_H.items():
            if target in frame.columns and frame[target].iloc[-h:].notna().any():
                problems.append(f"{name}: {target} not blank on the last {h} rows")
        counts[name] = len(frame)
    # Ruling 35: the Fear and Greed file stays as received, and the build reads
    # none of its values dated after the last day.
    doc = json.loads((RAW / FNG).read_bytes())
    later = sorted((pd.Timestamp(int(r["timestamp"]), unit="s").strftime("%Y-%m-%d"), int(r["value"]))
                   for r in doc["data"] if pd.Timestamp(int(r["timestamp"]), unit="s") > last)
    fng_info = state["info_ef"]["fng"]
    dropped = sorted((d["date"], d["value"]) for d in fng_info["dropped_after_last_day"])
    listed = sorted((d["date"], d["value"]) for d in man["fng"]["files"][0]["days_after_last_day"])
    if later != dropped or later != listed:
        problems.append(f"Fear and Greed values after {last.date()}: in the file {later}, dropped "
                        f"by the build {dropped}, listed in the manifest {listed}")
    if fng_info["last"] is None or pd.Timestamp(fng_info["last"]) > last:
        problems.append(f"the build read Fear and Greed values up to {fng_info['last']}")
    used = pd.to_datetime(state["tp"]["fng_day"].dropna())
    if len(used) and used.max() >= last:
        problems.append(f"fng_day reaches {used.max().date()}")
    if problems:
        return False, "; ".join(problems[:6]), []
    return True, (f"dates strictly rising by one day, ISO text, no day missing; tables A and C "
                  f"{A_FIRST.date()}..{last.date()} ({counts['a_up_7d.csv']} and "
                  f"{counts['c_up_7d.csv']} rows), tables B and D {B_FIRST.date()}..{last.date()} "
                  f"({counts['b_up_7d.csv']} and {counts['d_up_7d.csv']} rows), fx_daily.csv as "
                  f"table A; last row is the manifest's last completed day, and no ECB fixing is "
                  f"later; targets blank on the last seven rows (and elsewhere exactly as rule 6, "
                  f"check 1); all {n_files} raw files match their SHA-256"), [
        f"    tables E and F as A and B ({counts['e_top_7d.csv']} and {counts['f_top_7d.csv']} "
        f"rows), the 16 turning-point files and tp_daily.csv likewise; the 7-day and 30-day "
        f"targets blank on the last 7 and 30 rows; the Fear and Greed values dated after "
        f"{last.date()} ({', '.join(d for d, _ in later) or 'none'}) are in the file as received, "
        f"listed in the manifest and dropped by the build, which read values up to "
        f"{fng_info['last']} (ruling 35)"]


def lookbacks(a_cols, b_cols) -> dict:
    """Each A or B column: the sources it is built from and how far back it reads."""
    B, S, P, F, CM = "bitstamp", "spot", "perp", "funding", "cm"
    spec: dict[str, tuple] = {}
    for n in (1, 2, 3, 5, 7, 14, 21, 30, 60, 90, 180, 365):
        spec[f"ret_{n}"] = ((B,), n)
    for n in (7, 14, 30):
        spec[f"zret_{n}"] = ((B,), max(n, 30))
    spec["past_z_7"] = spec["past_class_7"] = ((B,), 37)
    for n in (7, 14, 30, 90, 365):
        spec[f"vol_cc_{n}"] = ((B,), n)
    for n in (7, 30):
        for e in ("park", "gk", "rs"):
            spec[f"vol_{e}_{n}"] = ((B,), n - 1)
    spec.update({"vol_yz_30": ((B,), 30), "vol_ratio_7_30": ((B,), 30),
                 "vol_ratio_30_90": ((B,), 90), "vol_ratio_30_365": ((B,), 365),
                 "vol_of_vol_30": ((B,), 36), "vol_z_365": ((B,), 394),
                 "hl_range": ((B,), 0), "hl_range_mean_7": ((B,), 6), "body": ((B,), 0),
                 "clv": ((B,), 0), "upper_wick": ((B,), 0), "lower_wick": ((B,), 0),
                 "body_mean_7": ((B,), 6), "clv_mean_7": ((B,), 6),
                 "sma_50_200": ((B,), 199), "macd": ((B,), 78), "macd_signal": ((B,), 105),
                 "macd_hist": ((B,), 105), "dd_ath": ((B,), 0), "days_since_ath": ((B,), 0),
                 "dist_high_365": ((B,), 364), "dist_low_365": ((B,), 364),
                 "adx_14": ((B,), 85), "aroon_osc_25": ((B,), 25), "rsi_14": ((B,), 43),
                 "rsi_30": ((B,), 91), "stoch_k_14": ((B,), 13), "stoch_d_14_3": ((B,), 15),
                 "bb_pctb_20": ((B,), 19), "bb_width_20": ((B,), 19), "cci_20": ((B,), 19),
                 "lvol_z_30": ((B,), 29), "lvol_z_90": ((B,), 89),
                 "lvol_ratio_7_30": ((B,), 29), "amihud_z_365": ((B,), 394),
                 "obv_slope_30": ((B,), 30), "cmf_20": ((B,), 19),
                 "up_vol_share_30": ((B,), 30), "maxdd_30": ((B,), 29),
                 "dow": ((), 0), "month": ((), 0), "days_since_halving": ((), 0),
                 "halving_phase": ((), 0), "mvrv": ((CM,), 0), "mvrv_z365": ((CM,), 364),
                 "fund_1d": ((F,), 0), "fund_7": ((F,), 6), "fund_30": ((F,), 29),
                 "fund_z_90": ((F,), 89), "basis": ((S, P), 0), "basis_mean_7": ((S, P), 6),
                 "basis_z_90": ((S, P), 89), "usdt_prem": ((S, B), 0),
                 "usdt_prem_z_90": ((S, B), 89), "perp_spot_lvol": ((S, P), 0),
                 "perp_spot_lvol_z_90": ((S, P), 89), "trades_z_90": ((S,), 89),
                 "avg_trade_z_90": ((S,), 89), "bn_lvol_z_30": ((S,), 29)})
    for n in (7, 20, 50, 100, 200):
        spec[f"dist_sma_{n}"] = ((B,), n - 1)
    for n in (30, 90):
        spec[f"trend_t_{n}"] = ((B,), n - 1)
        for e in ("skew", "kurt", "acf1"):
            spec[f"{e}_{n}"] = ((B,), n)
    for n in (14, 30):
        spec[f"up_share_{n}"] = ((B,), n)
    for m in ("adractcnt", "txcnt", "hashrate", "feetotntv"):
        spec.update({f"oc_{m}_g7": ((CM,), 7), f"oc_{m}_g30": ((CM,), 30),
                     f"oc_{m}_z365": ((CM,), 364)})
    for side, source in (("spot", S), ("perp", P)):
        spec.update({f"taker_share_{side}": ((source,), 0),
                     f"taker_share_{side}_mean_7": ((source,), 6),
                     f"taker_share_{side}_z_90": ((source,), 89)})
    # Tables E and F. A streak reads back as far as its run, which never
    # passes 30 days here; puell reads 365 Coin Metrics days ending t-1, and
    # the index is read one day late, so its windows end at t-1.
    G = "fng"
    spec.update({"dd_30_sig": ((B,), 30), "up_30_sig": ((B,), 30),
                 "dd_90_sig": ((B,), 89), "up_90_sig": ((B,), 89),
                 "days_since_high_30": ((B,), 29), "days_since_low_30": ((B,), 29),
                 "down_streak": ((B,), 31), "up_streak": ((B,), 31),
                 "puell": ((B, CM), 365), "hash_ribbon": ((CM,), 60),
                 "hash_ribbon_days": ((CM,), 60),
                 "fund_neg_days_30": ((F,), 29), "fund_neg_streak": ((F,), 31),
                 "fund_neg_sum_14": ((F,), 13), "fng": ((G,), 1), "fng_mean_7": ((G,), 7),
                 "fng_chg_7": ((G,), 8), "fng_z_90": ((G,), 90), "fng_fear_days_30": ((G,), 30)})
    unknown = [c for c in dict.fromkeys(a_cols + b_cols + TP_COLS + F_ONLY_COLS) if c not in spec]
    if unknown:
        raise RuntimeError(f"no lookback for {unknown}")
    return spec


def source_gaps() -> dict:
    """Each source's first day and its missing days, from the raw files."""
    last = pd.Timestamp(manifest()["bitstamp"]["last_complete_day"])
    out = {}
    bs = bitstamp_frame()
    bs = bs[bs.index <= last]
    have = bs.index[bs["volume"] > 0]
    out["bitstamp"] = (bs.index.min(), pd.date_range(bs.index.min(), last).difference(have))
    for side, stem in (("spot", "spot_klines"), ("perp", "perp_klines")):
        days = set()
        for path in (RAW / "binance").glob(f"{stem}_*.json"):
            days |= {pd.Timestamp(r[0], unit="ms") for r in json.loads(path.read_bytes())}
        days = pd.DatetimeIndex(sorted(d for d in days if d <= last))
        out[side] = (days.min(), pd.date_range(days.min(), last).difference(days))
    per_day: dict[pd.Timestamp, list] = {}
    for path in (RAW / "binance").glob("funding_*.json"):
        for r in json.loads(path.read_bytes()):
            hour = pd.Timestamp((r["fundingTime"] // 3_600_000) * 3_600_000, unit="ms")
            per_day.setdefault(hour.normalize(), []).append(hour.hour)
    full = sorted(d for d, h in per_day.items() if sorted(h) == [0, 8, 16] and d <= last)
    out["funding"] = (full[0], pd.date_range(full[0], last).difference(pd.DatetimeIndex(full)))
    out["cm"] = (pd.Timestamp("2009-01-04"), pd.DatetimeIndex([]))
    days = sorted(pd.Timestamp(int(r["timestamp"]), unit="s")
                  for r in json.loads((RAW / FNG).read_bytes())["data"])
    days = pd.DatetimeIndex([d for d in days if d <= last])
    out["fng"] = (days.min(), pd.date_range(days.min(), last).difference(days))
    return out


def check_finite(state: dict):
    problems, details = [], []
    cols = state["columns"]
    spec = lookbacks(cols["a"], cols["b"])
    gaps = source_gaps()
    fixings, partial = ecb_fixings()
    frames = {"btc_daily_full.csv": state["full"], "fx_daily.csv": state["fx"],
              **state["profilers"], "tp_daily.csv": state["tp"], **state["tp_profilers"]}
    for name, frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            problems.append(f"{name} holds an infinite value")

    def fx_allowed(col: str, day: pd.Timestamp) -> bool:
        """A blank FX cell needs a gap of its sources inside its window of fixings."""
        j = int(fixings.searchsorted(day, side="right")) - 1
        reach = FX_REACH[col]
        if j - reach < 0:
            return True                  # the window starts before the first fixing
        start = fixings[j - reach]
        if len(partial) and ((partial >= start) & (partial <= fixings[j])).any():
            return True
        if col == "btc_dxy_corr_60":
            first, missing = gaps["bitstamp"]
            if start < first:
                return True
            if len(missing) and ((missing >= start) & (missing <= day)).any():
                return True
        return False

    def allowed(col: str, day: pd.Timestamp) -> bool:
        if col in FX_REACH:
            return fx_allowed(col, day)
        sources, back = spec[col]
        for s in sources:
            first, missing = gaps[s]
            if day - back * DAY < first:
                return True
            if len(missing) and ((missing >= day - back * DAY) & (missing <= day)).any():
                return True
        return False

    full = state["full"]
    listings = (("table A", state["profilers"]["a_up_7d.csv"], cols["a"], True),
                ("table B", state["profilers"]["b_up_7d.csv"], cols["b"], True),
                ("table C, its FX columns (its A columns are table A's, check 3)",
                 state["profilers"]["c_up_7d.csv"], FX_COLS, True),
                ("table D, its FX columns (its B columns are table B's, check 3)",
                 state["profilers"]["d_up_7d.csv"], FX_COLS, True),
                ("full file, table B columns before table B",
                 full[pd.DatetimeIndex(full["date"]) < B_FIRST],
                 [c for c in cols["b"] if c not in cols["a"]], False),
                ("table E, its 11 new columns (its A columns are table A's, check 3)",
                 state["tp_profilers"]["e_top_7d.csv"], TP_COLS, True),
                ("table F, its 19 new columns (its B columns are table B's, check 3)",
                 state["tp_profilers"]["f_top_7d.csv"], TP_COLS + F_ONLY_COLS, True),
                ("tp_daily.csv, table F's 8 columns before table F",
                 state["tp"][pd.DatetimeIndex(state["tp"]["date"]) < B_FIRST], F_ONLY_COLS, False))
    for label, frame, columns, itemise in listings:
        dates = pd.DatetimeIndex(frame["date"])
        total = 0
        lines = []
        for col in columns:
            blank = dates[frame[col].isna().to_numpy()]
            if not len(blank):
                continue
            total += len(blank)
            bad = [d for d in blank if not allowed(col, d)]
            if bad:
                problems.append(f"{label}: {col} blank on {runs_text(bad)} with no gap "
                                f"of its sources in reach")
            lines.append(f"      {col}: {runs_text(blank)}")
        details.append(f"    {label}: {total} blank cells" + (":" if lines else ""))
        if itemise:
            details.extend(lines)
        else:
            details.append(f"      every one of the {len(columns)} columns is blank only before "
                           f"its window lies inside its sources' history"
                           if not any(p.startswith(label) for p in problems) else "")
    if problems:
        return False, "; ".join(problems[:6]), details
    gap_text = "; ".join(f"{s}: {runs_text(m)}" for s, (f, m) in gaps.items()
                         if len(m) and s != "cm")
    return True, (f"no infinite value in any file; every blank feature cell lies within its "
                  f"column's reach of a missing source day, or before its window lies inside "
                  f"its sources' history; an FX column's reach is counted in fixings, and "
                  f"{len(partial)} fixing dates lack a currency (missing days: {gap_text})"), details


def check_deterministic(state: dict):
    k = state["info"]["k"]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="det_", dir=SCRATCH))
    other_k = round(k + 0.01, 2)
    jobs = {"one": (RAW, base / "one", k, False), "two": (RAW, base / "two", k, False),
            "other_k": (RAW, base / "other_k", other_k, False),
            "refused": (RAW, base / "refused", k, True)}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        runs = dict(zip(jobs, pool.map(lambda job: run_build(*job), jobs.values())))
    problems = [f"build failed: {runs[n].stderr.strip()[-300:]}" for n in ("one", "two")
                if runs[n].returncode]
    names = (["built/btc_daily_full.csv", "built/build_info.json", "built/fx_daily.csv",
              "built/build_info_cd.json", "built/tp_daily.csv", "built/build_info_ef.json"]
             + [f"profiler/{n}" for n in PROFILER_FILES]
             + [f"profiler/{n}" for n in TP_PROFILER_FILES])
    if not problems:
        for n in names:
            one, two = (base / "one" / n).read_bytes(), (base / "two" / n).read_bytes()
            if one != two:
                problems.append(f"{n} differs between the two builds")
            elif (DATA / n).read_bytes() != one:
                problems.append(f"data/{n} is not what the build writes now")
    # Ruling 22: the build stops when rule 5 gives another k than --k, and
    # refuses --k-unchecked on the real raw folder.
    stop = runs["other_k"]
    if stop.returncode == 0 or "rule 5 gives k" not in stop.stderr:
        problems.append(f"a build with --k {other_k} did not stop on rule 5's k")
    refused = runs["refused"]
    if refused.returncode == 0 or "refused" not in refused.stderr or (base / "refused").exists():
        problems.append("the build did not refuse --k-unchecked on data/raw")
    shutil.rmtree(base, ignore_errors=True)
    if problems:
        return False, "; ".join(problems), []
    return True, (f"two builds with --k {k} into two temporary folders wrote byte-identical "
                  f"files ({len(names)} files), identical to those in data/; a build with "
                  f"--k {other_k} stops, since rule 5 gives {k}; --k-unchecked on data/raw is "
                  f"refused and writes nothing (ruling 22)"), []


def check_level_screen(state: dict):
    full, fxd = state["full"], state["fx"]
    cols = state["columns"]
    tp = state["tp"]
    if full["date"].tolist() != fxd["date"].tolist() or full["date"].tolist() != tp["date"].tolist():
        return None, "btc_daily_full.csv, fx_daily.csv and tp_daily.csv have different dates", []
    frame = pd.concat([full.reset_index(drop=True), fxd[FX_COLS].reset_index(drop=True),
                       tp[TP_COLS + F_ONLY_COLS].reset_index(drop=True)], axis=1)
    features = list(dict.fromkeys(cols["a"] + cols["b"] + cols["c"] + cols["d"]
                                  + cols["e"] + cols["f"]))
    n_early = int(math.floor(0.75 * len(frame)))
    early, late = frame.iloc[:n_early], frame.iloc[n_early:]
    rows = []
    for c in features:
        e = early[c].dropna()
        l = late[c].dropna()
        if not len(e) or not len(l):
            rows.append((c, float("nan"), len(l)))
            continue
        out = ((l < e.min()) | (l > e.max())).mean()
        rows.append((c, float(out), len(l)))
    rows.sort(key=lambda r: -1 if math.isnan(r[1]) else -r[1])
    above = [r for r in rows if r[1] > 0.10]
    state["level_screen"] = rows
    details = [f"    over table A's rows; earliest 75%: {frame['date'].iloc[0]}.."
               f"{frame['date'].iloc[n_early - 1]}; latest 25%: {frame['date'].iloc[n_early]}.."
               f"{frame['date'].iloc[-1]}"]
    details += [f"    {c}: {share:.1%} of {n} late values outside the early range"
                for c, share, n in rows if share > 0]
    fx_above = [r for r in above if r[0] in FX_REACH]
    new = set(TP_COLS + F_ONLY_COLS)
    tp_above = [r for r in above if r[0] in new]
    return None, (f"{len(above)} of {len(features)} features above 10% ({len(fx_above)} of the "
                  f"{len(FX_COLS)} FX columns, {len(tp_above)} of the {len(new)} columns of "
                  f"tables E and F): "
                  + (", ".join(f"{c} {s:.1%}" for c, s, _ in above) or "none")), details


def check_unchanged(state: dict):
    problems = []
    for name, want in RECORDED_TP.items():
        path = DATA / name
        if not path.exists():
            problems.append(f"data/{name} is missing")
        elif sha256(path.read_bytes()) != want:
            problems.append(f"data/{name} has changed")
    man = manifest()
    before = {s: e for s, e in man.items() if s != "fng"}
    text = (json.dumps(before, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if sha256(text) != PRE_TP_MANIFEST_SHA256:
        problems.append("the manifest's entries other than fng are not those it had before")
    pre_fx = {s: e for s, e in before.items() if s != "ecb"}
    text = (json.dumps(pre_fx, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if sha256(text) != PRE_FX_MANIFEST_SHA256:
        problems.append("the Bitstamp, Coin Metrics and Binance entries are not those they had "
                        "before the FX session")
    listed = {f["file"]: f["sha256"] for e in before.values() for f in e["files"]}
    on_disk = [p for p in sorted(RAW.rglob("*")) if p.is_file() and p.name != "manifest.json"
               and p.relative_to(RAW).parts[0] != "fng"]
    for path in on_disk:
        rel = path.relative_to(RAW).as_posix()
        if rel not in listed:
            problems.append(f"raw/{rel} is not in the manifest as it was")
        elif sha256(path.read_bytes()) != listed[rel]:
            problems.append(f"raw/{rel} has changed")
    for rel in listed:
        if not (RAW / rel).exists():
            problems.append(f"raw/{rel} is missing")
    if problems:
        return False, "; ".join(problems[:6]), []
    return True, (f"the {len(RECORDED_TP)} files of data/built/ and data/profiler/ recorded in "
                  f"Phase 0 of the turning-point session keep their SHA-256 (the 8 recorded "
                  f"before the FX session among them); the manifest's entries other than fng are "
                  f"those it had then, and its Bitstamp, Coin Metrics and Binance entries those "
                  f"it had before the FX session; the {len(on_disk)} raw files outside "
                  f"data/raw/fng/ are exactly those entries' files, unchanged"), []


# ------------------------------------------------- check 9: the backtest --

def synthetic_root(folder: Path, closes, train_n: int, hold, top_pred, bottom_pred,
                   top_y, bottom_y, h: int = 7, table: str = "e") -> Path:
    """A folder laid out like this one, with two finished runs on made-up days.

    ``top_y`` and ``bottom_y`` are the targets on every row (nan where
    blank); ``hold`` the holdout rows; the predictions are given.
    """
    n = len(closes)
    days = pd.date_range("2001-01-01", periods=n, freq="D")
    (folder / "data" / "raw" / "bitstamp").mkdir(parents=True)
    ohlc = [{"timestamp": str(int(d.timestamp())), "open": repr(float(c)), "high": repr(float(c)),
             "low": repr(float(c)), "close": repr(float(c)), "volume": "1.0"}
            for d, c in zip(days, closes)]
    (folder / "data" / "raw" / "bitstamp" / "ohlc_001.json").write_bytes(
        json.dumps({"data": {"pair": "BTC/USD", "ohlc": ohlc}}).encode("utf-8"))
    (folder / "data" / "profiler").mkdir(parents=True)
    for kind, pred, y in (("top", top_pred, top_y), ("bottom", bottom_pred, bottom_y)):
        target = f"{kind}_{h}d"
        y = np.asarray(y, dtype=float)
        pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "x1": np.arange(n), target: y}).to_csv(
            folder / "data" / "profiler" / f"{table}_{target}.csv", index=False, lineterminator="\n")
        run = folder / "runs" / f"{table}_{target}"
        run.mkdir(parents=True)
        profile = {"input": {"target": target}, "task": {"positive_class": 1.0},
                   "validation": {"train_end": days[train_n - 1].strftime("%Y-%m-%dT00:00:00")}}
        (run / "profile.json").write_bytes(json.dumps(profile).encode("utf-8"))
        pd.DataFrame({"row": hold, "y_true": y[hold], "y_pred": pred}).to_csv(
            run / "predictions.csv", index=False, lineterminator="\n")
    return folder


def run_backtest(root: Path, table: str = "e", h: int = 7) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(BACKTEST), "--table", table,
                           "--horizon", str(h), "--root", str(root)],
                          capture_output=True, text=True, timeout=600)


# The draw is counted in a separate process, which imports backtest_swing.
DRAW_COUNTER = """
import json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, sys.argv[1])
import backtest_swing
out = []
for n, lengths, draws in json.loads(sys.argv[2]):
    plan = backtest_swing.layout(lengths, n)
    rng = np.random.default_rng(backtest_swing.SEED)
    seen = Counter(tuple(backtest_swing.place(lengths, plan, rng)) for _ in range(draws))
    out.append(sorted([list(starts), count] for starts, count in seen.items()))
print(json.dumps(out))
"""


def as_trips(n: int, lengths, starts) -> tuple:
    """The (sale, buy-back) days of trips with these starts, the buy-back cut at the last day."""
    return tuple(sorted((s, min(s + length, n - 1)) for s, length in zip(starts, lengths)))


def valid_arrangements(n: int, lengths) -> set:
    """Every arrangement of the trips on n days that the rules allow, from the rules alone.

    Each trip sells on a day before the last, buys back its length later or
    on the last day if that comes first, and each sale comes after the
    previous buy-back (ruling 44).
    """
    found = set()
    for starts in itertools.product(range(n - 1), repeat=len(lengths)):
        trips = as_trips(n, lengths, starts)
        if all(later[0] > earlier[1] for earlier, later in zip(trips, trips[1:])):
            found.add(trips)
    return found


def check_draw_uniform(done: list) -> list:
    """100,000 draws hit every valid arrangement, each within UNIFORM_TOL of uniform."""
    cases = [[n, list(lengths), UNIFORM_DRAWS] for n, lengths in DRAW_CASES]
    res = subprocess.run([sys.executable, "-B", "-c", DRAW_COUNTER, str(HERE), json.dumps(cases)],
                         capture_output=True, text=True, timeout=600)
    if res.returncode:
        return [f"uniform draws: the draw failed: {res.stderr.strip()[-200:]}"]
    problems, parts = [], []
    for (n, lengths, draws), seen in zip(cases, json.loads(res.stdout)):
        valid = valid_arrangements(n, lengths)
        counts = Counter()
        for starts, count in seen:
            counts[as_trips(n, lengths, starts)] += count
        outside = sum(count for trips, count in counts.items() if trips not in valid)
        missed = len(valid - set(counts))
        worst = max(abs(counts[trips] / draws - 1 / len(valid)) for trips in valid)
        name = " and ".join(str(length) for length in lengths)
        if sum(counts.values()) != draws or outside or missed or worst > UNIFORM_TOL:
            problems.append(f"uniform draws, trips of {name} days on {n} days: {missed} of the "
                            f"{len(valid)} valid arrangements never drawn, {outside} draws "
                            f"outside them, a share {worst:.4f} from uniform at most")
        else:
            parts.append(f"each of the {len(valid)} valid arrangements of trips of {name} days "
                         f"within {worst:.4f} of 1/{len(valid)}")
    if not problems:
        done.append((6, f"{UNIFORM_DRAWS:,} draws on 10 days hit only valid arrangements, "
                    + " and ".join(parts) + f" (the limit is {UNIFORM_TOL})"))
    return problems


def check_backtest_selftest(state: dict):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="bt_", dir=SCRATCH))
    problems, done = [], []
    h = 7
    training = lambda n, train_n: np.r_[np.where(np.arange(train_n) % 4 == 0, 1.0, 0.0),
                                        np.zeros(n - train_n)]   # base rate 0.25

    def results(root: Path) -> list:
        return json.loads((root / "reports" / "backtests" / f"e_{h}d.json").read_text(
            encoding="utf-8"))["results"]

    try:
        # 1. A model that never fires: every final BTC is exactly 1.0.
        n, train_n = 120, 60
        i = np.arange(n)
        closes = 100 * np.exp(0.3 * np.sin(2 * np.pi * i / 20))
        hold = np.arange(train_n, n - h)
        y = training(n, train_n)
        root = synthetic_root(base / "never", closes, train_n, hold, np.zeros(len(hold)),
                              np.zeros(len(hold)), y, y)
        res = run_backtest(root)
        if res.returncode:
            problems.append(f"never fires: the backtest failed: {res.stderr.strip()[-200:]}")
        else:
            finals = {r["final_btc"] for r in results(root)}
            trips = {r["round_trips"] for r in results(root)}
            if finals != {1.0} or trips != {0}:
                problems.append(f"never fires: final BTC {sorted(finals)}, round trips {trips}")
            else:
                done.append((1, "a model that never fires ends with exactly 1.0 BTC (18 cases)"))

        # 2. A top model that fires exactly on the true tops of a swinging path.
        n, train_n = 400, 200
        i = np.arange(n)
        closes = 100 * np.exp(0.3 * np.sin(2 * np.pi * i / 20) + 0.001 * i)
        tops = np.array([float(all(closes[k] > closes[k + 1:k + h + 1])) if k + h < n else np.nan
                         for k in range(n)])
        hold = np.arange(train_n, n - h)
        root = synthetic_root(base / "tops", closes, train_n, hold, tops[hold], np.zeros(len(hold)),
                              tops, np.where(np.isnan(tops), np.nan, training(n, train_n)))
        res = run_backtest(root)
        if res.returncode:
            problems.append(f"true tops: the backtest failed: {res.stderr.strip()[-200:]}")
        else:
            s1 = [r for r in results(root) if r["strategy"] == "S1"]
            low = [r for r in s1 if not r["final_btc"] > 1.0]
            if low or not all(r["round_trips"] > 0 for r in s1):
                problems.append(f"true tops: S1 ends with {[r['final_btc'] for r in low]} BTC")
            else:
                done.append((2, f"a top model firing exactly on the true tops ends with "
                            f"{min(r['final_btc'] for r in s1):.2f} BTC or more under S1 "
                            f"(9 cases)"))

            # 4. Two runs of the random reference with seed 0 agree exactly.
            first = (root / "reports" / "backtests" / f"e_{h}d.json").read_bytes()
            again = run_backtest(root)
            second = (root / "reports" / "backtests" / f"e_{h}d.json").read_bytes()
            given = all(r["random"]["draws"] == 1000 and np.isfinite(r["random"]["median_btc"])
                        and 0 <= r["random"]["percentile"] <= 100 for r in results(root))
            if again.returncode or first != second or not given:
                problems.append("seed 0: two runs of the random reference differ, or it is "
                                "missing")
            else:
                done.append((4, "two runs with seed 0 write byte-identical results, with the "
                            "random reference in every case"))

        # 3. Three trades worked out by hand, with fees. Holdout positions 0..39
        # (rows 20..59). The top model fires on 3, 10, 12 and 36, the bottom one
        # on 2, 6 and 15; every other close is 100.
        #   S1: sell 3 at 120, buy 10 at 100; day 10 is S1's buy-back close, so
        #   it cannot sell there (ruling 44); sell 12 at 110, buy 19 at 125; sell
        #   36 at 90, buy at the last day, 39, at 80 (cut at the last day).
        #   Without fees 120/100 x 110/125 x 90/80 = 1.2 x 0.88 x 1.125 = 1.188.
        #   S2: day 2 is ignored (it holds BTC); sell 3 at 120, buy 6 at 105;
        #   sell 10 at 100, buy 15 at 95; day 12 is ignored (it holds USDT);
        #   sell 36 at 90, buy 39 at 80 (no bottom signal after 36).
        #   Without fees 120/105 x 100/95 x 90/80 = 8/7 x 20/19 x 9/8 = 180/133.
        #   Each trip pays f on its sale and on its purchase: (1 - f)^6 in all.
        n, train_n = 60, 20
        closes = np.full(n, 100.0)
        for pos, c in {3: 120, 10: 100, 12: 110, 19: 125, 36: 90, 39: 80, 6: 105, 15: 95}.items():
            closes[train_n + pos] = float(c)
        top = np.full(40, 0.01)
        top[[3, 10, 12, 36]] = 0.9
        bottom = np.full(40, 0.01)
        bottom[[2, 6, 15]] = 0.9
        hold = np.arange(train_n, n)
        y = training(n, train_n)
        root = synthetic_root(base / "three", closes, train_n, hold, top, bottom, y, y)
        res = run_backtest(root)
        if res.returncode:
            problems.append(f"three trades: the backtest failed: {res.stderr.strip()[-200:]}")
        else:
            want = {"S1": 1.188, "S2": 180 / 133}
            gaining = {"S1": 2, "S2": 3}     # S1's second trip, 110 to 125, loses BTC
            worst = 0.0
            for r in results(root):
                expect = (1 - r["f"]) ** 6 * want[r["strategy"]]
                worst = max(worst, abs(r["final_btc"] - expect))
                if r["round_trips"] != 3 or r["cut_at_last_day"] != 1 \
                        or r["more_btc"] != gaining[r["strategy"]]:
                    problems.append(f"three trades: {r['strategy']} m={r['m']} f={r['f']} made "
                                    f"{r['round_trips']} trips, {r['cut_at_last_day']} cut, "
                                    f"{r['more_btc']} gaining BTC")
            if worst > 1e-12:
                problems.append(f"three trades: final BTC differs from the hand values by {worst:.3g}")
            else:
                done.append((3, f"three trades worked out by hand, with fees, match within {worst:.1e} "
                            f"(S1 and S2, every m and f)"))

        # 5. Two runs whose holdout rows differ stop with an error.
        other = base / "differ"
        shutil.copytree(base / "three", other)
        shutil.rmtree(other / "reports")
        pred = other / "runs" / f"e_bottom_{h}d" / "predictions.csv"
        lines = pred.read_text(encoding="utf-8").splitlines()
        pred.write_bytes(("\n".join(lines[:-1]) + "\n").encode("utf-8"))
        res = run_backtest(other)
        if res.returncode == 0 or "holdout rows differ" not in res.stderr \
                or (other / "reports").exists():
            problems.append("two runs whose holdout rows differ did not stop with an error")
        else:
            done.append((5, "two runs whose holdout rows differ stop with an error and write nothing"))

        # 6. Each draw of the random reference is uniform over the valid
        # arrangements of its trips (ruling 45 as amended).
        problems += check_draw_uniform(done)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if problems:
        return False, "; ".join(problems[:6]), []
    return True, "; ".join(text for _, text in sorted(done)), []


def main() -> int:
    needed = ([BUILT / "btc_daily_full.csv", BUILT / "build_info.json", BUILT / "fx_daily.csv",
               BUILT / "build_info_cd.json", BUILT / "tp_daily.csv", BUILT / "build_info_ef.json"]
              + [PROFILER / n for n in PROFILER_FILES] + [PROFILER / n for n in TP_PROFILER_FILES])
    for path in needed:
        if not path.exists():
            print(f"FAIL setup: {path} is missing; run build_dataset.py --k 0.36 first")
            return 1
    state = {"info": json.loads((BUILT / "build_info.json").read_text(encoding="utf-8")),
             "info_cd": json.loads((BUILT / "build_info_cd.json").read_text(encoding="utf-8")),
             "full": read_table(BUILT / "btc_daily_full.csv"),
             "fx": read_table(BUILT / "fx_daily.csv"),
             "profilers": {n: read_table(PROFILER / n) for n in PROFILER_FILES},
             "info_ef": json.loads((BUILT / "build_info_ef.json").read_text(encoding="utf-8")),
             "tp": read_table(BUILT / "tp_daily.csv"),
             "tp_profilers": {n: read_table(PROFILER / n) for n in TP_PROFILER_FILES},
             "columns": feature_columns()}
    checks = [("1 labels", check_labels), ("2 point_in_time", check_point_in_time),
              ("3 one_target", check_one_target), ("4 rows", check_rows),
              ("5 finite", check_finite), ("6 deterministic", check_deterministic),
              ("7 level_screen", check_level_screen), ("8 unchanged", check_unchanged),
              ("9 backtest_selftest", check_backtest_selftest)]
    passed = True
    for name, fn in checks:
        try:
            ok, reason, details = fn(state)
        except Exception as exc:  # a check that cannot run fails, and says why
            ok, reason, details = False, f"{type(exc).__name__}: {exc}", []
        word = "REPORT" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{word} {name}: {reason}", flush=True)
        for line in details:
            if line:
                print(line)
        if ok is False:
            passed = False
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
