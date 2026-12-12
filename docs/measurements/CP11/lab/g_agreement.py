"""G. The application against the reference on every table of A to E.

Run (from anywhere): python -B g_agreement.py [--work DIR]
(after a_excluded.py, b_class_flags.py, c_honest.py, d_rare_class.py, e_headline.py,
which leave `<part>_app.jsonl` and `<part>_ref.jsonl` in the work folder).

For each table and seed run on both packages, compares: the outcome (finished, or the
named error), the task, the row counts, each column's role and leak rule, and the
warnings as (code, column) pairs. Under the random and grouped schemes the two may
split different rows (spec 11 leaves it open), so a column near a threshold can come
out differently: each such difference is listed with both outcomes and both macro
skills. Under time order every number must agree as well: the headline score and
skill, the chosen model, the class scores, the folds scored and each column's macro
skill as the screen read it; the interval and its resamples are compared and listed
apart (how the seed becomes the resamples' stream is open, spec 11).
"""
import sys
from collections import Counter
from pathlib import Path

import lab11

TOL = 1e-9
# Warnings that follow from the interval alone (how many resamples could be scored).
INTERVAL_WARNINGS = {"no_interval", "interval_approximate"}


def outcome_key(r):
    return ("error", r["err"][0]) if r["err"] else ("ran",)


def warn_pairs(r):
    return Counter((w[0], w[1]) for w in r.get("warn") or [])


def close(a, b):
    if a is None or b is None:
        return a is b
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def compare(a, b):
    """(structural differences, numeric differences, interval differences)."""
    struct, numeric, interval = [], [], []
    if outcome_key(a) != outcome_key(b):
        struct.append(("outcome", None, outcome_key(a), outcome_key(b)))
        return struct, numeric, interval
    if a["err"]:
        return struct, numeric, interval
    if a["task"] != b["task"]:
        struct.append(("task", None, a["task"], b["task"]))
    if a["rows"] != b["rows"]:
        struct.append(("rows", None, a["rows"], b["rows"]))
    for col in sorted(set(a["cols"]) | set(b["cols"])):
        ra, rb = a["cols"].get(col), b["cols"].get(col)
        if ra is None or rb is None or ra[0] != rb[0] or ra[2] != rb[2]:
            struct.append(("column", col, ra, rb))
    wa, wb = warn_pairs(a), warn_pairs(b)
    if wa != wb:
        for key in sorted(set(wa) | set(wb), key=str):
            if wa[key] != wb[key]:
                struct.append(("warning", key[1], (key[0], wa[key]), (key[0], wb[key])))
    ha, hb = a["head"], b["head"]
    for key in ("score", "skill", "p_value"):
        if not close(ha[key], hb[key]):
            numeric.append((key, None, ha[key], hb[key]))
    if ha["model"] != hb["model"]:
        numeric.append(("model", None, ha["model"], hb["model"]))
    if a["folds"] != b["folds"]:
        numeric.append(("folds", None, a["folds"], b["folds"]))
    ca, cb = a["class_scores"] or [], b["class_scores"] or []
    if len(ca) != len(cb) or any(x["n_holdout"] != y["n_holdout"] or not close(x["score"], y["score"])
                                 for x, y in zip(ca, cb)):
        numeric.append(("class_scores", None, ca, cb))
    for col in sorted(set(a["screen"]) | set(b["screen"])):
        sa, sb = a["screen"].get(col), b["screen"].get(col)
        if sa is None or sb is None or not close(sa[0], sb[0]):
            numeric.append(("screen_skill", col, sa and sa[0], sb and sb[0]))
    for key in ("skill_low", "skill_high", "n_resamples_used", "interval_method"):
        va, vb = ha[key], hb[key]
        same = close(va, vb) if isinstance(va, float) or isinstance(vb, float) else va == vb
        if not same:
            interval.append((key, None, va, vb))
    return struct, numeric, interval


def skill_of(r, col):
    s = (r.get("screen") or {}).get(col)
    return None if not s or s[0] is None else round(s[0], 4)


def main(argv):
    args = lab11.parse_args(argv, __doc__)
    work = Path(args.work)
    say = lab11.Tee()
    say("G. The application against the reference on the tables of A to E "
        "(fast profile, tool seed 0)")
    total = {"pairs": 0}
    listed = []
    time_findings = []
    interval_notes = Counter()
    by_scheme = Counter()
    diff_pairs = Counter()
    interval_runs = set()
    for part in "abcde":
        paths = [work / f"{part}_{pkg}.jsonl" for pkg in ("app", "ref")]
        if not all(p.is_file() for p in paths):
            say(f"part {part}: not run")
            continue
        app = {(r["table"], r["k"]): r for r in lab11.load(paths[0])}
        ref = {(r["table"], r["k"]): r for r in lab11.load(paths[1])}
        missing = set(app) ^ set(ref)
        if missing:
            say(f"part {part}: runs on one side only: {sorted(missing)[:5]}")
        for key in sorted(set(app) & set(ref)):
            a, b = app[key], ref[key]
            scheme = a.get("scheme") or b.get("scheme") or (
                "time_ordered" if key[0].endswith("_time") else
                "grouped" if key[0].endswith("_grouped") else "random")
            total["pairs"] += 1
            by_scheme[scheme] += 1
            struct, numeric, interval = compare(a, b)
            if struct:
                diff_pairs[scheme] += 1
            if scheme == "time_ordered":
                for d in struct + numeric:
                    if d[0] == "warning" and d[2][0] in INTERVAL_WARNINGS:
                        interval_notes[f"warning {d[2][0]}"] += 1
                        interval_runs.add(key)
                    else:
                        time_findings.append((key, d))
                for d in interval:
                    interval_notes[d[0]] += 1
                    interval_runs.add(key)
            else:
                for kind, col, va, vb in struct:
                    listed.append((key, kind, col, va, vb,
                                   skill_of(a, col) if col else None,
                                   skill_of(b, col) if col else None))
    say(f"pairs of runs compared: {total['pairs']} "
        + "(" + ", ".join(f"{s} {n}" for s, n in sorted(by_scheme.items())) + ")")
    say("runs with a structural difference (outcome, task, rows, a column's role or leak "
        "rule, the warnings): " + ", ".join(f"{s} {diff_pairs[s]} of {n}"
                                            for s, n in sorted(by_scheme.items())))
    say()
    say("== random and grouped schemes: each difference ==")
    say("table | k | what | column | application | reference | app macro skill | ref macro skill")
    for key, kind, col, va, vb, sa, sb in listed:
        say(f"{key[0]} | {key[1]} | {kind} | {col} | {va} | {vb} | {sa} | {sb}")
    say(f"({len(listed)} differences)")
    say()
    say("== the same, counted by table and column (runs in which the two packages differ "
        "on that column's role, leak rule or warnings) ==")
    per = Counter()
    for key, kind, col, *_ in listed:
        per[(key[0], col)] = per[(key[0], col)]
    runs_per = {}
    for key, kind, col, *_ in listed:
        runs_per.setdefault((key[0], col), set()).add(key[1])
    for (table, col), ks in sorted(runs_per.items()):
        say(f"   {table:16s} {col:18s} {len(ks):2d} of 30 seeds")
    say()
    say("== time order: every number must agree ==")
    if not time_findings:
        say("no difference in outcome, task, rows, roles, leak rules, warnings, headline "
            "score and skill, model, folds scored, class scores or any column's macro skill")
    for key, d in time_findings:
        say(f"FINDING {key[0]} k={key[1]}: {d[0]} {d[1] or ''}: application {d[2]} | "
            f"reference {d[3]}")
    say("interval keys that differ under time order (open: the resamples' stream, spec 11): "
        + (", ".join(f"{k} on {v} runs" for k, v in sorted(interval_notes.items())) or "none")
        + f"; {len(interval_runs)} runs in all")


if __name__ == "__main__":
    main(sys.argv[1:])
