"""D. A class that is rare: folds, resamples, the interval and `class_missing` (D88 point 3).

Run (from anywhere): python -B d_rare_class.py [--work DIR] [--seeds 30] [--per-seed DIR]

Runs part `d` of `lab11` on the application and on the reference (two processes).
Three classes on 1,000 rows, `west` with exactly m rows (m = 10, 12, 15, 20, 30, 50,
100), north and east 2 to 1; and the same table with three balanced classes. Fast
profile (200 resamples), tool seed 0. Under each scheme prints: runs that stop and
with what (for `class_missing`, the side its message names), folds scored, resamples
used, whether there is an interval, the median width of the skill interval (against
the balanced table under the random scheme), `small_holdout` raised, and runs in which the screen named a column (all are honest).
Schemes: random; time order (one row a day, west's rows on days drawn at random over
the whole span); grouped (entities of five rows, one class each; west's rows in
ceil(m/5) entities). Writes `d_rare_class.tsv`.
"""
import statistics
import sys

import lab11


def side(err):
    msg = err[1].lower()
    if "no fold" in msg:
        return "folds"
    for word in ("holdout", "training"):
        if word in msg:
            return word
    return "?"


def summary(rows):
    stops = {}
    folds, used, widths = [], [], []
    interval = small = honest = 0
    for r in rows:
        if r["err"]:
            key = r["err"][0] + (f"({side(r['err'])})" if r["err"][0] == "class_missing" else "")
            stops[key] = stops.get(key, 0) + 1
            continue
        folds.append(sum(r["folds"]))
        h = r["head"]
        if h["n_resamples_used"] is not None:
            used.append(h["n_resamples_used"])
        if h["skill_low"] is not None and h["skill_high"] is not None:
            interval += 1
            widths.append(h["skill_high"] - h["skill_low"])
        if any(w[0] == "small_holdout" for w in r["warn"]):
            small += 1
        if any(w[0] in ("strong_single_column", "suspected_leak") for w in r["warn"]):
            honest += 1
    ran = len(rows) - sum(stops.values())
    return {"n": len(rows), "ran": ran, "stops": stops, "folds": folds, "used": used,
            "interval": interval, "widths": widths, "small": small, "honest": honest}


def rng_text(values):
    return "-" if not values else (f"{min(values)}" if min(values) == max(values)
                                   else f"{min(values)} to {max(values)}")


def main(argv):
    args = lab11.parse_args(argv, __doc__)
    runs = lab11.run_part("d", args.work, args.seeds, args.fresh)
    say = lab11.Tee()
    say("D. A rare class: 3 classes on 1,000 rows, west with m rows (fast profile, 200 "
        "resamples, tool seed 0)")
    say("ran = runs that finished; stops = named errors (class_missing with what its "
        "message names: holdout, training or folds); folds = folds scored of 5 (range); used = resamples used of 200 "
        "(range); int = runs with a skill interval; width = median width of the skill "
        "interval; small = small_holdout raised; named = runs where the leak screen warned "
        "about or excluded a column (every column here is honest or noise).")
    tables = {pkg: lab11.by_table(recs) for pkg, recs in runs.items()}
    for scheme in ("random", "time", "grouped"):
        say()
        say(f"== {scheme} ==")
        for pkg in ("app", "ref"):
            say(f"-- {'application' if pkg == 'app' else 'reference'}")
            say(f"   {'m':>5s} {'ran':>6s} {'stops':28s} {'folds':8s} {'used':12s} "
                f"{'int':>6s} {'width':>7s} {'small':>6s} {'named':>6s}")
            keys = [("bal", "d_bal_random")] if scheme == "random" else []
            keys += [(str(m), f"d_{m:03d}_{scheme}") for m in lab11.RARE_ROWS]
            for label, table in keys:
                s = summary(tables[pkg][table])
                stops = ", ".join(f"{k} {v}" for k, v in sorted(s["stops"].items())) or "-"
                width = f"{statistics.median(s['widths']):.3f}" if s["widths"] else "-"
                say(f"   {label:>5s} {s['ran']:2d}/{s['n']:<3d} {stops:28s} "
                    f"{rng_text(s['folds']):8s} {rng_text(s['used']):12s} "
                    f"{s['interval']:2d}/{s['ran']:<3d} {width:>7s} {s['small']:2d}/{s['ran']}"
                    f" {s['honest']:2d}/{s['ran']}")
    out = []
    for r in sorted(runs["app"] + runs["ref"], key=lambda r: (r["pkg"], r["table"], r["k"])):
        h = r.get("head") or {}
        out.append([r["pkg"], r["table"], r["k"], r["seed"], r["meta"]["west_rows"],
                    r["err"][0] if r["err"] else "", side(r["err"]) if r["err"] else "",
                    "" if r["err"] else sum(r["folds"]), h.get("n_resamples_used"),
                    h.get("skill"), h.get("skill_low"), h.get("skill_high"),
                    "" if r["err"] else int(any(w[0] == "small_holdout" for w in r["warn"])),
                    "" if r["err"] else ";".join(f"{c['class']}={c['n_holdout']}"
                                                 for c in r["class_scores"] or [])])
    lab11.write_tsv(args.per_seed / "d_rare_class.tsv",
                    ["pkg", "table", "k", "data_seed", "west_rows", "error", "error_side",
                     "folds_scored", "resamples_used", "skill", "skill_low", "skill_high",
                     "small_holdout", "holdout_rows_by_class"], out)
    say()
    say(f"per-seed table: {args.per_seed / 'd_rare_class.tsv'} ({len(out)} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
