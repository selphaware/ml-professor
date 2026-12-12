"""C. What must stay untouched, and what the class reading costs on honest columns.

Run (from anywhere): python -B c_honest.py [--work DIR] [--seeds 30] [--per-seed DIR]

Runs part `c` of `lab11` on the application and on the reference (two processes),
random scheme, fast profile, and prints:
(1) the honest and noise columns of signal tables (3 classes east 30%, north 60%,
    west 10%, and 4 balanced classes; 1,000 rows): each column excluded or warned on
    how many of the seeds;
(2) an honest column in which one class is N(d, 1) and every other class N(0, 1), for
    d = 2.5, 3, 4, 5, 6, 8 and for the rarest (west 10%), the middle (east 30%) and
    the commonest (north 60%) class: warned (by the class reading or rule 3), excluded,
    the class named, and the ranges of the class skill and the macro skill;
(3) 300 noise columns with four balanced classes on 1,500 rows (as the gate's
    `noise_multi`): the tables on which any column is excluded or warned.
Writes `c_honest.tsv` (every column of (1) and (2), and every flagged column of (3)).
"""
import sys

import lab11

SIGNAL_COLUMNS = ["f1", "f2", "seg", "n1", "n2", "n3", "area", "n4", "n5", "n6",
                  "int_noise", "code_noise"]


def main(argv):
    args = lab11.parse_args(argv, __doc__)
    runs = lab11.run_part("c", args.work, args.seeds, args.fresh)
    say = lab11.Tee()
    tables = {pkg: lab11.by_table(recs) for pkg, recs in runs.items()}
    say("C. Honest and noise columns beside a target of three or more classes "
        "(random scheme, fast profile, tool seed 0)")
    say()
    say("(1) Signal tables, 1,000 rows: f1, f2 honest (they set the classes apart); "
        "the rest noise. Cell: excluded / warned out of n; macro skill range.")
    for setup in ("3c", "4c"):
        for pkg in ("app", "ref"):
            rows = tables[pkg][f"c_signal_{setup}"]
            say(f"-- {setup}, {'application' if pkg == 'app' else 'reference'} "
                f"({len(rows)} runs; errors {sum(1 for r in rows if r['err'])})")
            flagged_tables = 0
            for r in rows:
                if any(lab11.outcome(r, c) != "kept" for c in SIGNAL_COLUMNS):
                    flagged_tables += 1
            for column in SIGNAL_COLUMNS:
                s = lab11.column_summary(rows, column)
                say(f"   {column:11s} exc {s['excluded']:2d}/{s['n']}  warn {s['warned']:2d}/{s['n']}"
                    f"  macro {lab11.span(s['macro'])}  best class skill {lab11.span(s['top'])}")
            say(f"   tables with any of these columns excluded or warned: {flagged_tables} of {len(rows)}")
    say()
    say("(2) One class at N(d, 1), the others at N(0, 1), in one honest column "
        "(3 classes; 1,000 rows).")
    say("    warn = warned (class = by the class reading); class skill = of the "
        "best-told class.")
    for pkg in ("app", "ref"):
        rows = tables[pkg]["c_distance"]
        say(f"-- {'application' if pkg == 'app' else 'reference'} ({len(rows)} runs)")
        say(f"   {'class':6s} {'d':>4s}  {'exc':>5s} {'warn':>6s} {'named':14s} "
            f"{'class skill':18s} macro skill")
        for cls in ("west", "east", "north"):
            for d in lab11.DISTANCES:
                col = lab11.dist_name(cls, d)
                s = lab11.column_summary(rows, col)
                named = ",".join(f"{c} {v}" for c, v in sorted(s["named"].items())) or "-"
                kinds = ",".join(f"{o.split(':', 1)[1]} {v}" for o, v in s["counts"].items()
                                 if o.startswith("warned"))
                say(f"   {cls:6s} {d:4g}  {s['excluded']:2d}/{s['n']} {s['warned']:2d}/{s['n']}"
                    f" {named:14s} {lab11.span(s['top']):18s} {lab11.span(s['macro'])}"
                    f"{'  [' + kinds + ']' if kinds else ''}")
    say()
    say("(3) 300 noise columns, four balanced classes, 1,500 rows (as noise_multi).")
    noise_flagged = []
    for pkg in ("app", "ref"):
        rows = tables[pkg]["c_noise"]
        hit_tables, hits, top_macro, top_class = 0, [], [], []
        for r in rows:
            if r["err"]:
                hits.append((r["k"], "error", r["err"][0]))
                continue
            flagged = [(c, lab11.outcome(r, c)) for c in r["cols"]
                       if c.startswith("n") and lab11.outcome(r, c) != "kept"]
            if flagged:
                hit_tables += 1
                hits.extend((r["k"], c, o) for c, o in flagged)
                noise_flagged.extend((pkg, r, c) for c, _ in flagged)
            screen = [v for c, v in r["screen"].items() if c.startswith("n")]
            top_macro.append(max(v[0] for v in screen))
            top_class.append(max(v[2] for v in screen))
        say(f"-- {'application' if pkg == 'app' else 'reference'}: tables with a column "
            f"excluded or warned: {hit_tables} of {len(rows)}; columns: {len(hits)}"
            f"{' ' + str(hits) if hits else ''}")
        say(f"   largest macro skill of any of the 300 columns, per table: "
            f"{lab11.span(top_macro)}; largest class skill: {lab11.span(top_class)}")
    rows = lab11.per_seed_rows(
        [r for r in runs["app"] + runs["ref"] if r["table"] != "c_noise"],
        lambda r: (SIGNAL_COLUMNS if r["table"].startswith("c_signal")
                   else [lab11.dist_name(c, d) for c in ("west", "east", "north")
                         for d in lab11.DISTANCES]))
    rows += [row for pkg, r, c in noise_flagged
             for row in lab11.per_seed_rows([r], lambda _r, c=c: [c])]
    lab11.write_tsv(args.per_seed / "c_honest.tsv", lab11.PER_SEED_HEADER, rows)
    say()
    say(f"per-seed table: {args.per_seed / 'c_honest.tsv'} ({len(rows)} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
