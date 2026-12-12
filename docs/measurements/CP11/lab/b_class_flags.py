"""B. The class reading, what must be warned about and not excluded (D88 point 4).

Run (from anywhere): python -B b_class_flags.py [--work DIR] [--seeds 30] [--per-seed DIR]

Runs part `b` of `lab11` on the application and on the reference (two processes).
Tables of 1,000 rows, 3 classes (east 30%, north 60%, west 10%), fast profile: an
exact 0/1 flag of each class (west the rarest, east the middle, north the commonest)
and each flag with 1%, 2% and 5% of its cells flipped; once under the random scheme
and once under time order (one row a day, every class drawn the same way throughout,
`time_col="date"`). Prints, for each flag: excluded, warned (and by which reading),
the class the class reading named, and the ranges of the best-told class's skill and
of the macro skill. Writes `b_class_flags.tsv`.
"""
import sys

import lab11

ROLE = {"west": "rarest", "east": "middle", "north": "commonest"}


def columns():
    out = []
    for cls in ("west", "east", "north"):
        out.append((f"b_flag_{cls}", f"(1) exact flag of {cls} ({ROLE[cls]})"))
        for pct in (1, 2, 5):
            out.append((f"b_flip{pct}_{cls}", f"(2) flag of {cls}, {pct}% flipped"))
    return out


def main(argv):
    args = lab11.parse_args(argv, __doc__)
    runs = lab11.run_part("b", args.work, args.seeds, args.fresh)
    say = lab11.Tee()
    say("B. The class reading: one-class flags (3 classes east 30%, north 60%, west 10%; "
        "1,000 rows; fast profile, tool seed 0)")
    say("Cell: exc = excluded, warn = warned (class = by the class reading), the class "
        "named, class skill range of the best-told class, macro skill range.")
    tables = {pkg: lab11.by_table(recs) for pkg, recs in runs.items()}
    for table, title in (("b_flags_random", "random scheme"),
                         ("b_flags_time", "(3) time order, every class present throughout")):
        say()
        say(f"== {title} ==")
        for pkg in ("app", "ref"):
            rows = tables[pkg][table]
            errs = [r["err"][0] for r in rows if r["err"]]
            say(f"-- {'application' if pkg == 'app' else 'reference'}"
                f" ({len(rows)} runs{', errors ' + str(errs) if errs else ''})")
            say(f"{'column':16s} {'what':34s} {'exc':>4s} {'warn':>5s} {'named':18s} "
                f"{'class skill':18s} macro skill")
            for column, what in columns():
                s = lab11.column_summary(rows, column)
                named = ",".join(f"{c} {v}" for c, v in sorted(s["named"].items())) or "-"
                kinds = ",".join(f"{o.split(':', 1)[1]} {v}" for o, v in s["counts"].items()
                                 if o.startswith("warned"))
                say(f"{column:16s} {what:34s} {s['excluded']:2d}/{s['n']} {s['warned']:2d}/{s['n']}"
                    f" {named:18s} {lab11.span(s['top']):18s} {lab11.span(s['macro'])}"
                    f"{'  [' + kinds + ']' if kinds else ''}")
    names = [c for c, _ in columns()]
    rows = lab11.per_seed_rows(runs["app"] + runs["ref"], lambda r: names)
    lab11.write_tsv(args.per_seed / "b_class_flags.tsv", lab11.PER_SEED_HEADER, rows)
    say()
    say(f"per-seed table: {args.per_seed / 'b_class_flags.tsv'} ({len(rows)} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
