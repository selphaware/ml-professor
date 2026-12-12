"""E. The headline's behaviour (D85 points 1 and 2).

Run (from anywhere): python -B e_headline.py [--work DIR] [--seeds 30] [--per-seed DIR]
                     [--gate-tsv DIR]

Runs part `e` of `lab11` on the application and on the reference (two processes) and
reads the noise runs of part `c` (run `c_honest.py` first). Prints:
(1) four classes and 300 noise columns (1,500 rows): mean and spread of the headline
    skill, and the share of p-values under 0.05, over the seeds; and the same from the
    gate's own 30 band runs of `noise_multi` (`per_seed/bands/` of this folder, or
    `--gate-tsv`), a second sample of 30 tables;
(2) three classes (east 30%, north 60%, west 10%) where `e1` sets one class 3 standard
    deviations apart and the other two cannot be told apart (the easy class the rarest,
    west, or the commonest, north): the headline skill, each class's skill, and the skill
    of the share-weighted mean of the class values, computed from `predictions` with the
    package's own `stages.class_roc_auc`;
    and, on the rows of the two classes that cannot be told apart, the skill of the
    first one's probability column at telling them apart (2 x AUC - 1);
(3) two classes: `stages.roc_auc_ovr` on `[1 - y_pred, y_pred]` against `headline.score`.
Writes `e_headline.tsv`.
"""
import csv
import statistics
import sys
from pathlib import Path

import lab11

GATE_TSV = Path(__file__).resolve().parent.parent / "per_seed" / "bands"


def stats_line(skills, pvalues):
    under = sum(p < 0.05 for p in pvalues)
    return (f"n {len(skills)}; skill mean {statistics.mean(skills):+.4f}, sd "
            f"{statistics.stdev(skills):.4f}, {min(skills):+.3f} to {max(skills):+.3f}; "
            f"p < 0.05 on {under} of {len(pvalues)} ({under / len(pvalues):.3f}); "
            f"p <= 0.10 on {sum(p <= 0.10 for p in pvalues)}; "
            f"smallest p {min(pvalues):.4f}")


def main(argv):
    gate_tsv = GATE_TSV
    if "--gate-tsv" in argv:
        i = argv.index("--gate-tsv")
        gate_tsv = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    args = lab11.parse_args(argv, __doc__)
    runs = lab11.run_part("e", args.work, args.seeds, args.fresh)
    noise = {pkg: [r for r in lab11.load(Path(args.work) / f"c_{pkg}.jsonl")
                   if r["table"] == "c_noise"] for pkg in ("app", "ref")}
    say = lab11.Tee()
    tables = {pkg: lab11.by_table(recs) for pkg, recs in runs.items()}
    say("E. The headline (random scheme, fast profile: 200 permutations, tool seed 0)")
    say()
    say("(1) Four balanced classes, 300 noise columns, 1,500 rows")
    for pkg in ("app", "ref"):
        rows = [r for r in noise[pkg] if not r["err"]]
        say(f"   {'application' if pkg == 'app' else 'reference':11s} (lab tables): "
            + stats_line([r["head"]["skill"] for r in rows], [r["head"]["p_value"] for r in rows]))
    for name, label in (("app", "application"), ("good", "reference")):
        path = gate_tsv / f"noise_multi__{name}.tsv"
        if path.is_file():
            with open(path) as fh:
                rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["rc"] == "0"]
            say(f"   {label:11s} (gate's noise_multi, {path.name}): "
                + stats_line([float(r["skill"]) for r in rows], [float(r["p_value"]) for r in rows]))
    say()
    say("(2) One easy class (e1 at N(3, 1) for it, N(0, 1) for the other two), 1,000 rows")
    say("    skill of each mean = 2 x mean - 1; weighted = classes weighted by their "
        "holdout rows (F36's reading); macro = plain mean, recomputed (= headline).")
    out = []
    for easy in ("west", "north"):
        for pkg in ("app", "ref"):
            rows = [r for r in tables[pkg][f"e_easy_{easy}"] if not r["err"]]
            head = [r["head"]["skill"] for r in rows]
            macro = [2 * r["extra"]["macro"] - 1 for r in rows]
            weighted = [2 * r["extra"]["weighted"] - 1 for r in rows]
            agree = max(abs(r["extra"]["macro"] - r["head"]["score"]) for r in rows)
            classes = rows[0]["task"][3]
            per = {c: [2 * r["extra"]["class_values"][i] - 1 for r in rows]
                   for i, c in enumerate(classes)}
            gap = [m - w for m, w in zip(macro, weighted)]
            hard = [c for c in classes if c != easy]
            pair_key = f"{hard[0]}|{hard[1]}"
            pair = [2 * r["extra"]["pairs"][pair_key] - 1 for r in rows]
            say(f"-- easy class {easy}, {'application' if pkg == 'app' else 'reference'} "
                f"({len(rows)} runs)")
            say(f"   headline skill {lab11.span(head)} (mean {statistics.mean(head):+.3f}); "
                f"recomputed macro differs from headline.score by at most {agree:.1e}")
            say("   class skills: " + "; ".join(
                f"{c} {lab11.span(v)} (mean {statistics.mean(v):+.3f})" for c, v in per.items()))
            say(f"   share-weighted skill {lab11.span(weighted)} (mean "
                f"{statistics.mean(weighted):+.3f}); macro minus weighted {lab11.span(gap)}")
            say(f"   {hard[0]} against {hard[1]} alone (their rows, by p_{classes.index(hard[0])}), "
                f"as a skill: {lab11.span(pair)} (mean {statistics.mean(pair):+.3f})")
            for r in rows:
                out.append([pkg, r["table"], r["k"], r["seed"], r["head"]["skill"],
                            2 * r["extra"]["weighted"] - 1,
                            ";".join(f"{c}={2 * v - 1:.4f}" for c, v in
                                     zip(classes, r["extra"]["class_values"])), "", ""])
    say()
    say("(3) Two classes (yes 30%), 1,000 rows: roc_auc_ovr on [1 - y_pred, y_pred] "
        "against headline.score")
    for pkg in ("app", "ref"):
        rows = [r for r in tables[pkg]["e_binary"] if not r["err"]]
        diffs = [abs(r["extra"]["ovr"] - r["head"]["score"]) for r in rows]
        diffs_bin = [abs(r["extra"]["binary_auc"] - r["head"]["score"]) for r in rows]
        sym = [abs(r["extra"]["class_values"][0] - r["extra"]["class_values"][1]) for r in rows]
        metric = sorted({r["head"]["metric"] for r in rows})
        say(f"   {'application' if pkg == 'app' else 'reference':11s}: {len(rows)} runs, "
            f"metric {metric}; largest |roc_auc_ovr - score| {max(diffs):.2e}; "
            f"largest |roc_auc - score| {max(diffs_bin):.2e}; the two class values differ "
            f"by at most {max(sym):.2e}; class_scores null on "
            f"{sum(r['class_scores'] is None for r in rows)}")
        for r in rows:
            out.append([pkg, r["table"], r["k"], r["seed"], r["head"]["skill"], "", "",
                        r["head"]["score"], r["extra"]["ovr"]])
    for pkg in ("app", "ref"):
        for r in noise[pkg]:
            if not r["err"]:
                out.append([pkg, "c_noise", r["k"], r["seed"], r["head"]["skill"], "",
                            f"p_value={r['head']['p_value']}", "", ""])
    lab11.write_tsv(args.per_seed / "e_headline.tsv",
                    ["pkg", "table", "k", "data_seed", "skill", "weighted_skill",
                     "class_skills_or_p", "headline_score", "ovr_of_binary"], out)
    say()
    say(f"per-seed table: {args.per_seed / 'e_headline.tsv'} ({len(out)} lines)")


if __name__ == "__main__":
    main(sys.argv[1:])
