"""Judge a pair of finished profiler runs, a top model and a bottom model, in BTC.

    python backtest_swing.py --table {a,b,e,f} --horizon {7,30} [--root FOLDER]

Reads runs/TABLE_top_Hd and runs/TABLE_bottom_Hd (each its predictions.csv
and profile.json), the profiler files data/profiler/TABLE_top_Hd.csv and
TABLE_bottom_Hd.csv for the dates and the training targets, and the raw
Bitstamp closes. Writes reports/backtests/TABLE_Hd.md and TABLE_Hd.json.
--root replaces the experiment folder, for the checks' synthetic runs.
Paths resolve from this file. Nothing is fitted, and no threshold is chosen
on the holdout: each model fires when its predicted probability is at least
m times the mean of its target over its own training rows.

The rules (03-turning-points.md, rulings 44 and 45, 45 as amended):
- the days are the holdout rows of the two runs, in date order; the run
  stops if the two runs' holdout rows differ;
- S1: holding BTC on day t, if the top model fires, sell everything at C_t
  and buy back at C_{t+h}; the next sale comes no earlier than t+h+1;
- S2: sell as in S1; buy back at the close of the first day u, t < u <= t+h,
  on which the bottom model fires, else at C_{t+h}; the next sale comes no
  earlier than u+1;
- a buy-back day after the last holdout day buys back at the last holdout
  day's close, and such trips are counted; no sale is made on the last
  holdout day, since it would buy back on the same close (ruling 44);
- each sale and each purchase costs a fraction f of its value;
- the random reference: 1,000 draws with seed 0 of the strategy's own
  round trips (S1: every length h; S2: its own lengths), each draw exactly
  uniform over the valid arrangements of those trips: in any order, no two
  sharing a day, with the spacing above, no sale on the last holdout day,
  and only the last trip running past the last day, cut there as the
  strategy's own last trip may be. A draw picks the trip that comes last,
  with a chance in proportion to the arrangements that end with it,
  shuffles the others, and splits the free days into the gaps before,
  between and after the trips as a uniform random composition (stars and
  bars). No draw fails.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MULTIPLES = (1.25, 1.5, 2.0)
FEES = (0.0, 0.001, 0.002)
REPORT_FEE = 0.001
DRAWS = 1000
SEED = 0
HEADING = ("Exploratory: thresholds fixed from training base rates, but these holdout "
           "days have been seen before.")
DAY = pd.Timedelta(days=1)


class BacktestError(RuntimeError):
    """The runs or the files do not fit the rules."""


# ----------------------------------------------------------------- read --

def read_closes(root: Path) -> dict:
    """Bitstamp's close by date; a zero-volume day has none (ruling 10)."""
    closes = {}
    pages = sorted((root / "data" / "raw" / "bitstamp").glob("ohlc_*.json"))
    if not pages:
        raise BacktestError(f"no Bitstamp pages under {root / 'data' / 'raw' / 'bitstamp'}")
    for path in pages:
        for c in json.loads(path.read_bytes())["data"]["ohlc"]:
            day = pd.Timestamp(int(c["timestamp"]), unit="s")
            if float(c["volume"]) > 0:
                closes[day] = float(c["close"])
    return closes


def read_run(root: Path, table: str, kind: str, h: int) -> dict:
    """One run: its holdout dates and probabilities, and its training base rate."""
    target = f"{kind}_{h}d"
    name = f"{table}_{target}"
    folder = root / "runs" / name
    profiler = root / "data" / "profiler" / f"{name}.csv"
    for path in (folder / "profile.json", folder / "predictions.csv", profiler):
        if not path.exists():
            raise BacktestError(f"{path} is missing")
    profile = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    if profile.get("input", {}).get("target") != target:
        raise BacktestError(f"{folder / 'profile.json'}: the target is "
                            f"{profile.get('input', {}).get('target')!r}, not {target}")
    positive = profile.get("task", {}).get("positive_class")
    if positive is not None and float(positive) != 1.0:
        raise BacktestError(f"{name}: the positive class is {positive!r}, not 1")
    train_end = profile.get("validation", {}).get("train_end")
    if not train_end:
        raise BacktestError(f"{folder / 'profile.json'} has no validation.train_end")
    train_end = pd.Timestamp(train_end)
    table_rows = pd.read_csv(profiler, usecols=["date", target], dtype={"date": str},
                             keep_default_na=False, na_values=[""])
    dates = pd.DatetimeIndex(table_rows["date"])
    y = table_rows[target].to_numpy(dtype=float)
    training = (dates <= train_end) & ~np.isnan(y)
    if not training.any():
        raise BacktestError(f"{name}: no row with a target on or before {train_end.date()}")
    base = float(y[training].mean())
    if not base > 0:
        raise BacktestError(f"{name}: the training base rate is {base}, so no threshold exists")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or {"row", "y_true", "y_pred"} - set(rows[0]):
        raise BacktestError(f"{folder / 'predictions.csv'} does not hold row, y_true and y_pred")
    pos = np.array([int(r["row"]) for r in rows])
    prob = np.array([float(r["y_pred"]) for r in rows])
    truth = np.array([float(r["y_true"]) for r in rows])
    if pos.min() < 0 or pos.max() >= len(dates):
        raise BacktestError(f"{name}: a prediction's row lies outside {profiler.name}")
    if not np.isfinite(prob).all():
        raise BacktestError(f"{name}: a predicted probability is not finite")
    if not (truth == y[pos]).all():
        raise BacktestError(f"{name}: y_true in predictions.csv is not the target of "
                            f"{profiler.name} on the same rows")
    order = np.argsort(dates[pos].to_numpy(), kind="stable")
    return {"name": name, "target": target, "train_end": train_end, "base_rate": base,
            "training_rows": int(training.sum()), "dates": dates[pos][order],
            "prob": prob[order]}


# ------------------------------------------------------------- simulate --

def simulate(days: pd.DatetimeIndex, close: np.ndarray, top: np.ndarray, bottom: np.ndarray,
             h: int, strategy: str) -> list[dict]:
    """The round trips of S1 or S2, as positions in ``days`` (consecutive days)."""
    n = len(days)
    last = n - 1
    trips = []
    resume = 0
    for t in range(n):
        if t < resume or t == last or not top[t]:
            continue
        buy = None
        if strategy == "S2":
            for u in range(t + 1, min(t + h, last) + 1):
                if bottom[u]:
                    buy = u
                    break
        truncated = False
        if buy is None:
            buy = t + h
            if buy > last:
                buy, truncated = last, True
        trips.append({"sell": t, "buy": buy, "truncated": truncated})
        resume = buy + 1
    return trips


def final_btc(trips, close: np.ndarray, f: float) -> tuple[float, list[float]]:
    """BTC after the trips, from 1 BTC, and each trip's ratio of BTC after to before."""
    btc = 1.0
    ratios = []
    for trip in trips:
        usdt = btc * close[trip["sell"]] * (1 - f)
        after = usdt * (1 - f) / close[trip["buy"]]
        ratios.append(after / btc)
        btc = after
    return btc, ratios


def layout(lengths: list[int], n: int) -> dict:
    """What a draw of these trips on n holdout days needs: each trip's chance of coming last.

    A valid arrangement puts the trips in some order, each blocking the days
    from its sale to its buy-back; no two blocks share a day, no trip starts
    on the last day, and only the last trip may run past the last day, where
    it is cut. Lay the last trip's L - 1 days past the last day on the line
    too. An arrangement with trip j last is then the k blocks of L + 1 days,
    the others in some order, with F_j = n - 1 + L_j - sum(L + 1) free days
    in the k + 1 gaps before, between and after them: C(F_j + k, k) ways for
    each order of the others. So trip j comes last with a chance in
    proportion to C(F_j + k, k); when every length is the same, as in S1,
    every trip has the same chance.
    """
    k = len(lengths)
    size = sum(lengths) + k
    free = [n - 1 + length - size for length in lengths]
    ways = [math.comb(f + k, k) if f >= 0 else 0 for f in free]
    total = sum(ways)
    if k and not total:
        raise BacktestError(f"{k} round trips holding {size - k} days in all cannot be "
                            f"arranged on {n} holdout days")
    return {"free": free, "cdf": np.cumsum([w / total for w in ways]) if k else np.zeros(0),
            "top": max((j for j in range(k) if ways[j]), default=0)}


def place(lengths: list[int], plan: dict, rng: np.random.Generator) -> list[int]:
    """One draw, uniform over the valid arrangements: each trip's start, in the order of ``lengths``.

    The trip that comes last is drawn by its chance (``layout``), the others
    are shuffled, and its F free days are split into the k + 1 gaps by a
    uniform random composition (stars and bars): the k trips take places
    drawn without replacement among F + k, and the places left are the free
    days.
    """
    k = len(lengths)
    if not k:
        return []
    cdf = plan["cdf"]
    last = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), plan["top"])
    others = [i for i in range(k) if i != last]
    order = [others[i] for i in rng.permutation(k - 1)] + [last]
    places = np.sort(rng.choice(plan["free"][last] + k, size=k, replace=False))
    starts = [0] * k
    laid = 0                    # days blocked by the trips already laid
    for slot, i in enumerate(order):
        starts[i] = int(places[slot]) - slot + laid
        laid += lengths[i] + 1
    return starts


def reference(lengths: list[int], close: np.ndarray) -> dict:
    """1,000 draws with seed 0 of the same trips, each uniform over their valid arrangements."""
    n = len(close)
    last = n - 1
    plan = layout(lengths, n)
    rng = np.random.default_rng(SEED)
    finals = {f: [] for f in FEES}
    for _ in range(DRAWS):
        starts = place(lengths, plan, rng)
        trips = sorted(({"sell": s, "buy": min(s + length, last)}
                        for s, length in zip(starts, lengths)), key=lambda t: t["sell"])
        for f in FEES:
            finals[f].append(final_btc(trips, close, f)[0])
    return {f: np.array(v) for f, v in finals.items()}


def percentile(value: float, draws: np.ndarray) -> float:
    """Share of draws ending with less BTC, plus half the share ending with the same, in %."""
    return float(100.0 * ((draws < value).mean() + 0.5 * (draws == value).mean()))


# ----------------------------------------------------------------- run --

def backtest(root: Path, table: str, h: int) -> dict:
    top_run = read_run(root, table, "top", h)
    bottom_run = read_run(root, table, "bottom", h)
    days = top_run["dates"]
    if len(days) != len(bottom_run["dates"]) or not (days == bottom_run["dates"]).all():
        raise BacktestError(f"the two runs' holdout rows differ: {top_run['name']} has "
                            f"{len(days)}, {bottom_run['name']} {len(bottom_run['dates'])}, "
                            f"and they are not the same rows")
    if len(days) < 2:
        raise BacktestError("the holdout has fewer than two days")
    if days.has_duplicates or ((days[1:] - days[:-1]) != DAY).any():
        raise BacktestError("the holdout days are not consecutive calendar days")
    closes = read_closes(root)
    missing = [d for d in days if d not in closes]
    if missing:
        raise BacktestError(f"no Bitstamp close on holdout day(s) "
                            f"{', '.join(str(d.date()) for d in missing[:5])}")
    close = np.array([closes[d] for d in days])
    first_last = {f: close[0] * (1 - f) * (1 - f) / close[-1] for f in FEES}
    out = {"table": table, "horizon": h, "heading": HEADING,
           "holdout": {"first": str(days[0].date()), "last": str(days[-1].date()),
                       "days": len(days)},
           "models": {}, "sell_first_buy_last": {str(f): first_last[f] for f in FEES},
           "results": []}
    for run in (top_run, bottom_run):
        out["models"][run["target"].split("_")[0]] = {
            "run": run["name"], "train_end": str(run["train_end"].date()),
            "training_rows": run["training_rows"], "base_rate": run["base_rate"],
            "thresholds": {str(m): m * run["base_rate"] for m in MULTIPLES},
            "fire_days": {str(m): int((run["prob"] >= m * run["base_rate"]).sum())
                          for m in MULTIPLES}}
    for m in MULTIPLES:
        top = top_run["prob"] >= m * top_run["base_rate"]
        bottom = bottom_run["prob"] >= m * bottom_run["base_rate"]
        for strategy in ("S1", "S2"):
            trips = simulate(days, close, top, bottom, h, strategy)
            lengths = [h] * len(trips) if strategy == "S1" else [t["buy"] - t["sell"] for t in trips]
            ref = reference(lengths, close)
            for f in FEES:
                btc, ratios = final_btc(trips, close, f)
                row = {"strategy": strategy, "m": m, "f": f, "round_trips": len(trips),
                       "more_btc": int(sum(r > 1 for r in ratios)),
                       "share_more_btc": (sum(r > 1 for r in ratios) / len(trips)) if trips else None,
                       "cut_at_last_day": int(sum(t["truncated"] for t in trips)),
                       "final_btc": btc, "holding_btc": 1.0,
                       "sell_first_buy_last_btc": first_last[f]}
                row["random"] = {"draws": DRAWS, "seed": SEED,
                                 "median_btc": float(np.median(ref[f])),
                                 "percentile": percentile(btc, ref[f])}
                if f == REPORT_FEE:
                    row["trips"] = [{"sell": str(days[t["sell"]].date()),
                                     "buy": str(days[t["buy"]].date()),
                                     "sell_close": close[t["sell"]], "buy_close": close[t["buy"]],
                                     "cut_at_last_day": t["truncated"], "btc_ratio": r}
                                    for t, r in zip(trips, ratios)]
                out["results"].append(row)
    return out

# -------------------------------------------------------------- report --

def fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}"


def markdown(out: dict) -> str:
    t, h = out["table"], out["horizon"]
    lines = [f"# Backtest: table {t.upper()}, {h}-day horizon", "", f"**{out['heading']}**", "",
             f"Holdout: {out['holdout']['first']} to {out['holdout']['last']}, "
             f"{out['holdout']['days']} days. Start: 1 BTC. Holding ends with 1.0 BTC.", "",
             "| Model | Run | Training rows to | Base rate | Fires at m = 1.25 / 1.5 / 2.0 (threshold, days) |",
             "|---|---|---|---|---|"]
    for kind, mdl in out["models"].items():
        fires = "; ".join(f"{float(m):.2f}: {mdl['thresholds'][m]:.4f}, {mdl['fire_days'][m]}"
                          for m in mdl["thresholds"])
        lines.append(f"| {kind} | `{mdl['run']}` | {mdl['train_end']} ({mdl['training_rows']} "
                     f"rows) | {mdl['base_rate']:.4f} | {fires} |")
    lines += ["", "Selling on the first holdout day and buying back on the last ends with: "
              + "; ".join(f"f = {f}: {v:.4f} BTC" for f, v in out["sell_first_buy_last"].items())
              + ".", "",
              "| Strategy | m | f | Round trips | Ended with more BTC | Cut at the last day | "
              "Final BTC | Random median BTC | Percentile among random |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in out["results"]:
        share = "n/a" if r["share_more_btc"] is None else f"{r['more_btc']} ({r['share_more_btc']:.0%})"
        rand = (fmt(r["random"]["median_btc"]), f"{r['random']['percentile']:.1f}")
        lines.append(f"| {r['strategy']} | {r['m']} | {r['f']} | {r['round_trips']} | {share} | "
                     f"{r['cut_at_last_day']} | {fmt(r['final_btc'])} | {rand[0]} | {rand[1]} |")
    lines += ["", "No m is chosen as the result: all three are reported. The random reference "
              f"is {DRAWS} draws with seed {SEED} of each strategy's own round trips, each draw "
              "uniform over the arrangements the rules allow: any order, no two sharing a day, "
              "no sale on the buy-back close or on the last day, and only the last trip cut at "
              "the last day. The percentile is the share of draws ending with less BTC plus "
              "half the share ending with the same.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", required=True, choices=("a", "b", "e", "f"))
    parser.add_argument("--horizon", required=True, type=int, choices=(7, 30))
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="the experiment folder (default); the checks pass synthetic ones")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        out = backtest(root, args.table, args.horizon)
    except BacktestError as exc:
        print(f"BACKTEST FAILED: {exc}", file=sys.stderr)
        return 1
    folder = root / "reports" / "backtests"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{args.table}_{args.horizon}d"
    (folder / f"{stem}.json").write_bytes(
        (json.dumps(out, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    (folder / f"{stem}.md").write_bytes(markdown(out).encode("utf-8"))
    best = [r for r in out["results"] if r["f"] == REPORT_FEE]
    print(f"table {args.table.upper()}, {args.horizon} days: holdout {out['holdout']['first']}.."
          f"{out['holdout']['last']} ({out['holdout']['days']} days); at f = {REPORT_FEE}: "
          + "; ".join(f"{r['strategy']} m={r['m']}: {r['round_trips']} trips, "
                      f"{r['final_btc']:.4f} BTC" for r in best))
    print(f"wrote {folder / (stem + '.md')} and {stem}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
