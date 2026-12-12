"""A. The leak screen, what must be excluded, three or more classes (D88 point 4).

Run (from anywhere): python -B a_excluded.py [--work DIR] [--seeds 30] [--per-seed DIR]

Runs part `a` of `lab11` on the application and on the reference (two processes),
then prints, for each planted column, under 3 classes (east 30%, north 60%, west 10%)
and 4 balanced classes, random scheme, fast profile: on how many of the seeds it is
excluded and by which rule, warned about, kept, and the range of its macro skill as
the screen read it (none for a column rule 1 removes before any reader). Writes
`a_excluded.tsv` (one line per package, table, seed and planted column).
"""
import sys

import lab11

COLUMNS = [
    ("a_main", "a_copy", "(1) exact copy, codes 0..k-1 in class order"),
    ("a_main", "a_code", "(2) exact copy, codes unrelated to class order"),
    ("a_main", "a_text", "(3) exact copy as text labels"),
    ("a_levels40", "a_levels_40", "(4) text code, 40 levels on 400 rows"),
    ("a_levels150", "a_levels_150", "(4) text code, 150 levels on 1,200 rows"),
    ("a_main", "a_changed_01", "(5) copy (2), 1% of cells changed"),
    ("a_main", "a_changed_02", "(5) copy (2), 2% of cells changed"),
    ("a_main", "a_changed_05", "(5) copy (2), 5% of cells changed"),
]
for o in lab11.ORDINAL:
    COLUMNS.append(("a_main", f"a_only_{o}", f"(6) filled for the {o} class only"))
for o in lab11.ORDINAL:
    for inside, outside in ((96, 4), (90, 10), (80, 20)):
        COLUMNS.append(("a_main", f"a_mostly_{o}_{inside}",
                        f"(7) {o} class {inside}%, others {outside}%"))


def main(argv):
    args = lab11.parse_args(argv, __doc__)
    runs = lab11.run_part("a", args.work, args.seeds, args.fresh)
    say = lab11.Tee()
    say("A. What the leak screen must exclude (random scheme, fast profile, tool seed 0)")
    say(f"seeds: {args.seeds} data seeds, 1115 + 100k; 3c = east 30%, north 60%, west 10% "
        "(class order east, north, west); 4c = east, north, south, west, 25% each.")
    say("1st/2nd/last = first, second, last class in class order "
        "(3c: east, north, west; 4c: east, north, west).")
    say("Cell: excluded/warned out of n, the rule(s), and the macro skill range "
        "('-' where rule 1 removed the column before any reader).")
    for setup in ("3c", "4c"):
        say()
        say(f"== {setup} ==")
        say(f"{'column':16s} {'what':44s} | {'application':44s} | reference")
        tables = {pkg: lab11.by_table(recs) for pkg, recs in runs.items()}
        for table, column, what in COLUMNS:
            cells = []
            for pkg in ("app", "ref"):
                rows = tables[pkg][f"{table}_{setup}"]
                s = lab11.column_summary(rows, column)
                rules = ",".join(f"{o.split(':', 1)[1]} {v}" for o, v in sorted(s["counts"].items())
                                 if o.startswith("excluded"))
                other = ",".join(f"{o} {v}" for o, v in sorted(s["counts"].items())
                                 if not o.startswith("excluded"))
                cells.append(f"exc {s['excluded']:2d}/{s['n']} warn {s['warned']:2d}"
                             f" [{rules}{'; ' + other if other else ''}]"
                             f" skill {lab11.span(s['macro'])}")
            say(f"{column:16s} {what:44s} | {cells[0]:44s} | {cells[1]}")
    rows = lab11.per_seed_rows(
        runs["app"] + runs["ref"],
        lambda r: [c for t, c, _ in COLUMNS if r["table"].startswith(t + "_")])
    lab11.write_tsv(args.per_seed / "a_excluded.tsv", lab11.PER_SEED_HEADER, rows)
    say()
    say(f"per-seed table: {args.per_seed / 'a_excluded.tsv'} ({len(rows)} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
