# CP11: the measurements behind the tenth pass (D85, D88)

The scripts and the values behind spec section 10.12 (and the rows of 10.1 for
`multi.signal` and `multi.noise`): multiclass classification. Measured on
2026-12-12 in the harness session of CP11. D35: every number is measured, by a
script that is kept, over 30 seeds. Nothing here is part of the tool, the gate
or the suite.

**The machine.** A shared Linux virtual machine with **2 cores** (Intel Xeon at
2.30 GHz, 7 GB), shared with other engineers of the pass; Python 3.12.3, numpy
2.5.4, pandas 3.1.1, scikit-learn 1.9.1. The earlier passes were measured on the
owner's machine (Threadripper PRO 5975WX, 64 threads, Python 3.12.13). Every
count and score below is a property of the code and the seeds, not of the
machine; the run times (F) are this machine's and are slower than the owner's.

**The packages measured.**

- **the application**: `mlprofessor` at the repo root as the tenth pass leaves
  it (17 files; sha256 of the `*.py` files concatenated in name order begins
  `53c933d6e55d7948`);
- **the reference**: `verify/reference/mlprofessor` as the tenth pass leaves it
  (7 files, `eb312bc49396a7fa`), `_variant.BROKEN = None`, copied to
  `<work>/ref/mlprofessor` and imported from there with `<work>/ref` first on
  `sys.path`, in a process that never imports the application;
- **broken copies** of the reference (`H`, and the gate author's bands): the same
  copy with `BROKEN` set to `F36`, `F42` (here), `F37`, `F1` (the gate author).

**How it runs.** Every run calls `profile()` in-process: fast profile, tool seed
0, `n_jobs=1`, OpenMP and BLAS held to one thread, tables of 400 to 1,500 rows.
A part script starts two worker processes (`lab11.py worker`), one per package,
side by side, each writing one JSON line per run to the work folder
(`<work>/<part>_app.jsonl`, `<part>_ref.jsonl`; resumable; `--fresh` starts
again), then prints its report from them. The work folder, `<work>` below, is
`--work` if given, else `MLPROF_LAB_WORK`, else `mlprof-lab-cp11` in the system's
temporary folder: outside the repo. The numbers below came from the session's work
folder; the JSON files are not kept, the per-seed tables are. Every script finds
the repo root from its own location and runs the interpreter that runs it.

The leak screen's own reading of a column (its macro skill, and the class the
better reader tells best from the rest with that class's skill) is not in the
outputs when a column is kept without a warning. The worker wraps the screen's
own function in memory (application: `leakage.class_readings`; reference:
`core._screen_column_multi`) and records what it returns; nothing is changed on
disk.

**Seeds.** Data seed *k* is 1115 + 100 × *k*, *k* = 0 to 29, as spec 10.1 uses.
Each lab table is drawn from `numpy.random.default_rng([tag, 1115 + 100k, ...])`,
the tag naming its builder (`lab11.TAGS`, 11101 to 11502), so two builders at one
data seed draw from different streams. The tool's seed is 0 in every run.

## The scripts

All in `lab/`. From this folder: `<interpreter> -B lab/<script>` (the project's
interpreter, with the pinned libraries); each docstring says what it prints and
its options (`--work`, `--seeds`, `--per-seed`, `--fresh`). The reports below
were made from `lab/` with `--per-seed ../per_seed` (hence the paths they print)
and the output redirected to `reports/<name>.txt`; without `--per-seed` the per-seed tables go to
`<work>/per_seed/`, so a trial run overwrites nothing here. Run `c_honest.py`
before `e_headline.py` (which reads C's noise runs) and the parts A to E before
`g_agreement.py`.

| Script | Part | Runs | Time here |
|---|---|---|---|
| `lab11.py` | the tables, the worker, the records, the report helpers | (imported) | |
| `a_excluded.py` | A: what the screen must exclude | 6 tables × 30 seeds × 2 packages | 97 s |
| `b_class_flags.py` | B: one-class flags, the class reading | 2 × 30 × 2 | 43 s |
| `c_honest.py` | C: honest and noise columns, the cost of the class reading | 4 × 30 × 2 | 477 s (300-column noise) |
| `d_rare_class.py` | D: a rare class, three schemes | 22 × 30 × 2 | 171 s |
| `e_headline.py` | E: the headline (reads C's noise runs) | 3 × 30 × 2 | 23 s |
| `f_timing.py` | F: run time, fast and full profile, the application | 8 runs | 130 s |
| `g_agreement.py` | G: application against reference on every run of A to E | (reads the JSON) | 2 s |
| `h_faults_multi.py` | F36 and F42 on `signal_multi`, 30 seeds | 3 copies × 30 | 26 s |
| `measure_bands.py` | the two gate bands, by the gate author (copied here) | see "Measured by others" | |
| `../time_by_classes.py` | one fit of each family against the number of classes (kept where it was: `tests/test_readme_pass10.py` reads `time_by_classes.txt` there) | | |
| `../compare_runs.py` | binary and regression runs before and after the pass (kept where it was: spec 10.12 names it) | | |

Per-seed tables (`per_seed/`, TSV): `a_excluded.tsv`, `b_class_flags.tsv`,
`c_honest.tsv` (one line per package, table, seed and planted column: outcome,
macro skill, best-told class and its skill, the class a warning named),
`d_rare_class.tsv` (one line per run: error and what it names, folds scored,
resamples used, skill and its interval, `small_holdout`, holdout rows by class),
`e_headline.tsv`; `bands/` holds the gate author's per-seed files.

## A. What the leak screen must exclude

Tables of 1,000 rows (the level codes: 400 and 1,200), random scheme, three
classes east 30%, north 60%, west 10% (class order east, north, west: neither the
order of size nor of appearance) and four balanced classes. All planted columns of
(1), (2), (3), (5), (6), (7) sit in one table beside the honest columns of
`signal_multi`: the screen reads each column alone. (5) changes exactly 1%, 2%, 5%
of the cells of copy (2) to another class's code; (7) fills exactly that share of
the class's rows and of the other rows (over all rows; rule 1 reads the training
rows, so the shares it sees vary round 96/4).

```
A. What the leak screen must exclude (random scheme, fast profile, tool seed 0)
seeds: 30 data seeds, 1115 + 100k; 3c = east 30%, north 60%, west 10% (class order east, north, west); 4c = east, north, south, west, 25% each.
1st/2nd/last = first, second, last class in class order (3c: east, north, west; 4c: east, north, west).
Cell: excluded/warned out of n, the rule(s), and the macro skill range ('-' where rule 1 removed the column before any reader).

== 3c ==
column           what                                         | application                                  | reference
a_copy           (1) exact copy, codes 0..k-1 in class order  | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_code           (2) exact copy, codes unrelated to class order | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_text           (3) exact copy as text labels                | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_levels_40      (4) text code, 40 levels on 400 rows         | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_levels_150     (4) text code, 150 levels on 1,200 rows      | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_changed_01     (5) copy (2), 1% of cells changed            | exc 16/30 warn 14 [predicts_target 16; warned:rule3 14] skill +0.959 to +0.992 | exc 17/30 warn 13 [predicts_target 17; warned:rule3 13] skill +0.964 to +0.992
a_changed_02     (5) copy (2), 2% of cells changed            | exc  0/30 warn 30 [; warned:rule3 30] skill +0.930 to +0.978 | exc  0/30 warn 30 [; warned:rule3 30] skill +0.924 to +0.974
a_changed_05     (5) copy (2), 5% of cells changed            | exc  0/30 warn 26 [; kept 4,warned:rule3 26] skill +0.886 to +0.942 | exc  0/30 warn 27 [; kept 3,warned:rule3 27] skill +0.885 to +0.943
a_only_1st       (6) filled for the 1st class only            | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_only_2nd       (6) filled for the 2nd class only            | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_only_last      (6) filled for the last class only           | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_mostly_1st_96  (7) 1st class 96%, others 4%                 | exc 26/30 warn  0 [missing_by_class 26; kept 4] skill +0.604 to +0.622 | exc 26/30 warn  0 [missing_by_class 26; kept 4] skill +0.609 to +0.636
a_mostly_1st_90  (7) 1st class 90%, others 10%                | exc  0/30 warn  0 [; kept 30] skill +0.497 to +0.558 | exc  0/30 warn  0 [; kept 30] skill +0.502 to +0.570
a_mostly_1st_80  (7) 1st class 80%, others 20%                | exc  0/30 warn  0 [; kept 30] skill +0.352 to +0.414 | exc  0/30 warn  0 [; kept 30] skill +0.337 to +0.426
a_mostly_2nd_96  (7) 2nd class 96%, others 4%                 | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_mostly_2nd_90  (7) 2nd class 90%, others 10%                | exc  0/30 warn  0 [; kept 30] skill +0.621 to +0.677 | exc  0/30 warn  0 [; kept 30] skill +0.610 to +0.673
a_mostly_2nd_80  (7) 2nd class 80%, others 20%                | exc  0/30 warn  0 [; kept 30] skill +0.436 to +0.531 | exc  0/30 warn  0 [; kept 30] skill +0.422 to +0.513
a_mostly_last_96 (7) last class 96%, others 4%                | exc 16/30 warn  0 [missing_by_class 16; kept 14] skill +0.366 to +0.422 | exc 18/30 warn  0 [missing_by_class 18; kept 12] skill +0.367 to +0.418
a_mostly_last_90 (7) last class 90%, others 10%               | exc  0/30 warn  0 [; kept 30] skill +0.291 to +0.361 | exc  0/30 warn  0 [; kept 30] skill +0.273 to +0.377
a_mostly_last_80 (7) last class 80%, others 20%               | exc  0/30 warn  0 [; kept 30] skill +0.195 to +0.288 | exc  0/30 warn  0 [; kept 30] skill +0.169 to +0.275

== 4c ==
column           what                                         | application                                  | reference
a_copy           (1) exact copy, codes 0..k-1 in class order  | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_code           (2) exact copy, codes unrelated to class order | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_text           (3) exact copy as text labels                | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_levels_40      (4) text code, 40 levels on 400 rows         | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_levels_150     (4) text code, 150 levels on 1,200 rows      | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000 | exc 30/30 warn  0 [predicts_target 30] skill +1.000 to +1.000
a_changed_01     (5) copy (2), 1% of cells changed            | exc 24/30 warn  6 [predicts_target 24; warned:rule3 6] skill +0.974 to +0.989 | exc 24/30 warn  6 [predicts_target 24; warned:rule3 6] skill +0.970 to +0.987
a_changed_02     (5) copy (2), 2% of cells changed            | exc  0/30 warn 30 [; warned:rule3 30] skill +0.947 to +0.975 | exc  0/30 warn 30 [; warned:rule3 30] skill +0.956 to +0.978
a_changed_05     (5) copy (2), 5% of cells changed            | exc  0/30 warn 30 [; warned:rule3 30] skill +0.902 to +0.939 | exc  0/30 warn 30 [; warned:rule3 30] skill +0.904 to +0.940
a_only_1st       (6) filled for the 1st class only            | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_only_2nd       (6) filled for the 2nd class only            | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_only_last      (6) filled for the last class only           | exc 30/30 warn  0 [missing_by_class 30] skill - | exc 30/30 warn  0 [missing_by_class 30] skill -
a_mostly_1st_96  (7) 1st class 96%, others 4%                 | exc 28/30 warn  0 [missing_by_class 28; kept 2] skill +0.430 to +0.441 | exc 29/30 warn  0 [missing_by_class 29; kept 1] skill +0.429 to +0.429
a_mostly_1st_90  (7) 1st class 90%, others 10%                | exc  0/30 warn  0 [; kept 30] skill +0.341 to +0.391 | exc  0/30 warn  0 [; kept 30] skill +0.345 to +0.394
a_mostly_1st_80  (7) 1st class 80%, others 20%                | exc  0/30 warn  0 [; kept 30] skill +0.222 to +0.293 | exc  0/30 warn  0 [; kept 30] skill +0.221 to +0.291
a_mostly_2nd_96  (7) 2nd class 96%, others 4%                 | exc 25/30 warn  0 [missing_by_class 25; kept 5] skill +0.396 to +0.454 | exc 28/30 warn  0 [missing_by_class 28; kept 2] skill +0.421 to +0.457
a_mostly_2nd_90  (7) 2nd class 90%, others 10%                | exc  0/30 warn  0 [; kept 30] skill +0.333 to +0.405 | exc  0/30 warn  0 [; kept 30] skill +0.334 to +0.403
a_mostly_2nd_80  (7) 2nd class 80%, others 20%                | exc  0/30 warn  0 [; kept 30] skill +0.230 to +0.286 | exc  0/30 warn  0 [; kept 30] skill +0.226 to +0.289
a_mostly_last_96 (7) last class 96%, others 4%                | exc 29/30 warn  0 [missing_by_class 29; kept 1] skill +0.442 to +0.442 | exc 26/30 warn  0 [missing_by_class 26; kept 4] skill +0.427 to +0.450
a_mostly_last_90 (7) last class 90%, others 10%               | exc  0/30 warn  0 [; kept 30] skill +0.345 to +0.399 | exc  0/30 warn  0 [; kept 30] skill +0.361 to +0.394
a_mostly_last_80 (7) last class 80%, others 20%               | exc  0/30 warn  0 [; kept 30] skill +0.238 to +0.292 | exc  0/30 warn  0 [; kept 30] skill +0.230 to +0.302

per-seed table: ../per_seed/a_excluded.tsv (2400 lines)
```

Every exact copy (numeric in class order or not, text labels, a text code of 40
levels on 400 rows or 150 on 1,200) is excluded on 30 of 30 seeds in both
packages and both class sets, and every number filled in for one class only by
rule 1, whichever class. A copy with 1% of its cells changed sits on the line:
excluded on 16 to 24 of 30 and warned (rule 3) on the rest; with 2% it is warned
on 30 of 30 and never excluded; with 5% it is warned on 26 to 30 and **kept in
silence on 4 (application) and 3 (reference) of 30** with three classes, macro
skill 0.886 to 0.90. Rule 1 at "96% of one class, 4% of the others" is a coin
toss round its thresholds, as built (more than 95% and less than 5% of the
training rows): excluded on 16 to 30 of 30; at 90/10 and 80/20 the column is kept
on 30 of 30 with no warning, macro skill 0.17 to 0.68.

## B. The class reading: what must be warned about and not excluded

1,000 rows, three classes (west the rarest, east the middle, north the
commonest); a 0/1 flag of each class, and each with 1%, 2%, 5% of its cells
flipped (exactly 10, 20, 50 cells). (3) is the same table under time order: one
row a day for 1,000 days, every class drawn the same way throughout,
`time_col="date"`.

```
B. The class reading: one-class flags (3 classes east 30%, north 60%, west 10%; 1,000 rows; fast profile, tool seed 0)
Cell: exc = excluded, warn = warned (class = by the class reading), the class named, class skill range of the best-told class, macro skill range.

== random scheme ==
-- application (30 runs)
column           what                                exc  warn named              class skill        macro skill
b_flag_west      (1) exact flag of west (rarest)     0/30 30/30 west 30            +1.000 to +1.000   +0.437 to +0.480  [class 30]
b_flip1_west     (2) flag of west, 1% flipped        0/30 16/30 west 16            +0.917 to +0.990   +0.409 to +0.468  [class 16]
b_flip2_west     (2) flag of west, 2% flipped        0/30  2/30 west 2             +0.887 to +0.981   +0.407 to +0.468  [class 2]
b_flip5_west     (2) flag of west, 5% flipped        0/30  0/30 -                  +0.801 to +0.932   +0.363 to +0.425
b_flag_east      (1) exact flag of east (middle)     0/30 30/30 east 30            +1.000 to +1.000   +0.675 to +0.713  [class 30]
b_flip1_east     (2) flag of east, 1% flipped        0/30  3/30 east 3             +0.956 to +0.985   +0.640 to +0.693  [class 3]
b_flip2_east     (2) flag of east, 2% flipped        0/30  0/30 -                  +0.932 to +0.962   +0.629 to +0.670
b_flip5_east     (2) flag of east, 5% flipped        0/30  0/30 -                  +0.846 to +0.904   +0.558 to +0.622
b_flag_north     (1) exact flag of north (commonest)  0/30 30/30 north 30           +1.000 to +1.000   +0.822 to +0.859  [class 30]
b_flip1_north    (2) flag of north, 1% flipped       0/30  3/30 north 3            +0.960 to +0.983   +0.794 to +0.832  [class 3]
b_flip2_north    (2) flag of north, 2% flipped       0/30  0/30 -                  +0.932 to +0.960   +0.772 to +0.815
b_flip5_north    (2) flag of north, 5% flipped       0/30  0/30 -                  +0.857 to +0.903   +0.709 to +0.764
-- reference (30 runs)
column           what                                exc  warn named              class skill        macro skill
b_flag_west      (1) exact flag of west (rarest)     0/30 30/30 west 30            +1.000 to +1.000   +0.437 to +0.480  [class 30]
b_flip1_west     (2) flag of west, 1% flipped        0/30 15/30 west 15            +0.929 to +0.993   +0.417 to +0.467  [class 15]
b_flip2_west     (2) flag of west, 2% flipped        0/30  0/30 -                  +0.902 to +0.978   +0.405 to +0.461
b_flip5_west     (2) flag of west, 5% flipped        0/30  0/30 -                  +0.794 to +0.940   +0.364 to +0.425
b_flag_east      (1) exact flag of east (middle)     0/30 30/30 east 30            +1.000 to +1.000   +0.674 to +0.713  [class 30]
b_flip1_east     (2) flag of east, 1% flipped        0/30  1/30 east 1             +0.957 to +0.984   +0.644 to +0.693  [class 1]
b_flip2_east     (2) flag of east, 2% flipped        0/30  0/30 -                  +0.920 to +0.962   +0.630 to +0.675
b_flip5_east     (2) flag of east, 5% flipped        0/30  0/30 -                  +0.845 to +0.904   +0.571 to +0.637
b_flag_north     (1) exact flag of north (commonest)  0/30 30/30 north 30           +1.000 to +1.000   +0.822 to +0.859  [class 30]
b_flip1_north    (2) flag of north, 1% flipped       0/30  2/30 north 2            +0.961 to +0.989   +0.790 to +0.837  [class 2]
b_flip2_north    (2) flag of north, 2% flipped       0/30  0/30 -                  +0.933 to +0.960   +0.778 to +0.819
b_flip5_north    (2) flag of north, 5% flipped       0/30  0/30 -                  +0.852 to +0.904   +0.709 to +0.758

== (3) time order, every class present throughout ==
-- application (30 runs)
column           what                                exc  warn named              class skill        macro skill
b_flag_west      (1) exact flag of west (rarest)     0/30 30/30 west 30            +1.000 to +1.000   +0.408 to +0.495  [class 30]
b_flip1_west     (2) flag of west, 1% flipped        0/30 16/30 west 16            +0.938 to +0.995   +0.390 to +0.486  [class 16]
b_flip2_west     (2) flag of west, 2% flipped        0/30  2/30 west 2             +0.921 to +0.987   +0.379 to +0.467  [class 2]
b_flip5_west     (2) flag of west, 5% flipped        0/30  0/30 -                  +0.789 to +0.948   +0.332 to +0.439
b_flag_east      (1) exact flag of east (middle)     0/30 30/30 east 30            +1.000 to +1.000   +0.632 to +0.724  [class 30]
b_flip1_east     (2) flag of east, 1% flipped        0/30  5/30 east 5             +0.957 to +0.987   +0.615 to +0.708  [class 5]
b_flip2_east     (2) flag of east, 2% flipped        0/30  0/30 -                  +0.923 to +0.973   +0.608 to +0.691
b_flip5_east     (2) flag of east, 5% flipped        0/30  0/30 -                  +0.858 to +0.913   +0.549 to +0.658
b_flag_north     (1) exact flag of north (commonest)  0/30 30/30 north 30           +1.000 to +1.000   +0.802 to +0.864  [class 30]
b_flip1_north    (2) flag of north, 1% flipped       0/30  7/30 north 7            +0.957 to +0.988   +0.780 to +0.850  [class 7]
b_flip2_north    (2) flag of north, 2% flipped       0/30  0/30 -                  +0.935 to +0.974   +0.757 to +0.828
b_flip5_north    (2) flag of north, 5% flipped       0/30  0/30 -                  +0.863 to +0.907   +0.715 to +0.768
-- reference (30 runs)
column           what                                exc  warn named              class skill        macro skill
b_flag_west      (1) exact flag of west (rarest)     0/30 30/30 west 30            +1.000 to +1.000   +0.408 to +0.495  [class 30]
b_flip1_west     (2) flag of west, 1% flipped        0/30 16/30 west 16            +0.938 to +0.995   +0.390 to +0.486  [class 16]
b_flip2_west     (2) flag of west, 2% flipped        0/30  2/30 west 2             +0.921 to +0.987   +0.379 to +0.467  [class 2]
b_flip5_west     (2) flag of west, 5% flipped        0/30  0/30 -                  +0.789 to +0.948   +0.332 to +0.439
b_flag_east      (1) exact flag of east (middle)     0/30 30/30 east 30            +1.000 to +1.000   +0.632 to +0.724  [class 30]
b_flip1_east     (2) flag of east, 1% flipped        0/30  5/30 east 5             +0.957 to +0.987   +0.615 to +0.708  [class 5]
b_flip2_east     (2) flag of east, 2% flipped        0/30  0/30 -                  +0.923 to +0.973   +0.608 to +0.691
b_flip5_east     (2) flag of east, 5% flipped        0/30  0/30 -                  +0.858 to +0.913   +0.549 to +0.658
b_flag_north     (1) exact flag of north (commonest)  0/30 30/30 north 30           +1.000 to +1.000   +0.802 to +0.864  [class 30]
b_flip1_north    (2) flag of north, 1% flipped       0/30  7/30 north 7            +0.957 to +0.988   +0.780 to +0.850  [class 7]
b_flip2_north    (2) flag of north, 2% flipped       0/30  0/30 -                  +0.935 to +0.974   +0.757 to +0.828
b_flip5_north    (2) flag of north, 5% flipped       0/30  0/30 -                  +0.863 to +0.907   +0.715 to +0.768

per-seed table: ../per_seed/b_class_flags.tsv (1440 lines)
```

An exact flag of any class is kept and warned about by the class reading on 30
of 30, under both schemes and in both packages, naming the right class each
time; it is never excluded (macro skill 0.41 to 0.86). Its macro skill is far
below rule 3's 0.90, so without the class reading nothing would name it. The
reading is all or nothing round 0.98: with 1% of the cells flipped the flag is
warned on 1 to 16 of 30 (most often for the rarest class), with 2% on at most 2
of 30, with 5% never; such a flag is kept in silence with a class skill of 0.79
to 0.99.

## C. What must stay untouched, and what the class reading costs

```
C. Honest and noise columns beside a target of three or more classes (random scheme, fast profile, tool seed 0)

(1) Signal tables, 1,000 rows: f1, f2 honest (they set the classes apart); the rest noise. Cell: excluded / warned out of n; macro skill range.
-- 3c, application (30 runs; errors 0)
   f1          exc  0/30  warn  0/30  macro +0.279 to +0.387  best class skill +0.441 to +0.587
   f2          exc  0/30  warn  0/30  macro +0.300 to +0.425  best class skill +0.715 to +0.910
   seg         exc  0/30  warn  0/30  macro -0.092 to +0.060  best class skill -0.074 to +0.140
   n1          exc  0/30  warn  0/30  macro -0.043 to +0.088  best class skill -0.019 to +0.196
   n2          exc  0/30  warn  0/30  macro -0.071 to +0.065  best class skill -0.054 to +0.145
   n3          exc  0/30  warn  0/30  macro -0.057 to +0.063  best class skill -0.015 to +0.120
   area        exc  0/30  warn  0/30  macro -0.134 to +0.054  best class skill -0.117 to +0.119
   n4          exc  0/30  warn  0/30  macro -0.055 to +0.080  best class skill -0.032 to +0.159
   n5          exc  0/30  warn  0/30  macro -0.060 to +0.094  best class skill -0.035 to +0.144
   n6          exc  0/30  warn  0/30  macro -0.054 to +0.127  best class skill -0.046 to +0.171
   int_noise   exc  0/30  warn  0/30  macro -0.092 to +0.054  best class skill -0.059 to +0.140
   code_noise  exc  0/30  warn  0/30  macro -0.079 to +0.105  best class skill -0.072 to +0.267
   tables with any of these columns excluded or warned: 0 of 30
-- 3c, reference (30 runs; errors 0)
   f1          exc  0/30  warn  0/30  macro +0.280 to +0.395  best class skill +0.425 to +0.573
   f2          exc  0/30  warn  0/30  macro +0.326 to +0.435  best class skill +0.674 to +0.906
   seg         exc  0/30  warn  0/30  macro -0.119 to +0.050  best class skill -0.057 to +0.108
   n1          exc  0/30  warn  0/30  macro -0.061 to +0.107  best class skill -0.032 to +0.169
   n2          exc  0/30  warn  0/30  macro -0.058 to +0.123  best class skill -0.026 to +0.155
   n3          exc  0/30  warn  0/30  macro -0.051 to +0.060  best class skill -0.037 to +0.167
   area        exc  0/30  warn  0/30  macro -0.113 to +0.076  best class skill -0.048 to +0.152
   n4          exc  0/30  warn  0/30  macro -0.116 to +0.072  best class skill -0.095 to +0.124
   n5          exc  0/30  warn  0/30  macro -0.055 to +0.078  best class skill -0.030 to +0.147
   n6          exc  0/30  warn  0/30  macro -0.058 to +0.091  best class skill -0.047 to +0.125
   int_noise   exc  0/30  warn  0/30  macro -0.078 to +0.068  best class skill -0.059 to +0.112
   code_noise  exc  0/30  warn  0/30  macro -0.080 to +0.102  best class skill -0.063 to +0.192
   tables with any of these columns excluded or warned: 0 of 30
-- 4c, application (30 runs; errors 0)
   f1          exc  0/30  warn  0/30  macro +0.341 to +0.445  best class skill +0.586 to +0.709
   f2          exc  0/30  warn  0/30  macro +0.384 to +0.464  best class skill +0.828 to +0.914
   seg         exc  0/30  warn  0/30  macro -0.059 to +0.041  best class skill -0.036 to +0.107
   n1          exc  0/30  warn  0/30  macro -0.045 to +0.079  best class skill -0.032 to +0.137
   n2          exc  0/30  warn  0/30  macro -0.036 to +0.050  best class skill -0.005 to +0.115
   n3          exc  0/30  warn  0/30  macro -0.057 to +0.047  best class skill -0.011 to +0.122
   area        exc  0/30  warn  0/30  macro -0.112 to +0.041  best class skill -0.080 to +0.148
   n4          exc  0/30  warn  0/30  macro -0.041 to +0.078  best class skill -0.011 to +0.116
   n5          exc  0/30  warn  0/30  macro -0.051 to +0.040  best class skill -0.007 to +0.168
   n6          exc  0/30  warn  0/30  macro -0.069 to +0.040  best class skill -0.060 to +0.130
   int_noise   exc  0/30  warn  0/30  macro -0.130 to +0.061  best class skill -0.079 to +0.098
   code_noise  exc  0/30  warn  0/30  macro -0.048 to +0.089  best class skill -0.020 to +0.184
   tables with any of these columns excluded or warned: 0 of 30
-- 4c, reference (30 runs; errors 0)
   f1          exc  0/30  warn  0/30  macro +0.347 to +0.455  best class skill +0.583 to +0.725
   f2          exc  0/30  warn  0/30  macro +0.363 to +0.459  best class skill +0.782 to +0.900
   seg         exc  0/30  warn  0/30  macro -0.081 to +0.032  best class skill -0.041 to +0.112
   n1          exc  0/30  warn  0/30  macro -0.073 to +0.038  best class skill -0.066 to +0.131
   n2          exc  0/30  warn  0/30  macro -0.062 to +0.034  best class skill -0.037 to +0.114
   n3          exc  0/30  warn  0/30  macro -0.074 to +0.058  best class skill -0.055 to +0.117
   area        exc  0/30  warn  0/30  macro -0.075 to +0.051  best class skill -0.039 to +0.126
   n4          exc  0/30  warn  0/30  macro -0.069 to +0.066  best class skill -0.035 to +0.160
   n5          exc  0/30  warn  0/30  macro -0.051 to +0.062  best class skill +0.001 to +0.126
   n6          exc  0/30  warn  0/30  macro -0.054 to +0.049  best class skill -0.015 to +0.119
   int_noise   exc  0/30  warn  0/30  macro -0.095 to +0.046  best class skill -0.067 to +0.099
   code_noise  exc  0/30  warn  0/30  macro -0.035 to +0.076  best class skill -0.009 to +0.168
   tables with any of these columns excluded or warned: 0 of 30

(2) One class at N(d, 1), the others at N(0, 1), in one honest column (3 classes; 1,000 rows).
    warn = warned (class = by the class reading); class skill = of the best-told class.
-- application (30 runs)
   class     d    exc   warn named          class skill        macro skill
   west    2.5   0/30  0/30 -              +0.675 to +0.897   +0.300 to +0.423
   west      3   0/30  0/30 -              +0.812 to +0.955   +0.369 to +0.470
   west      4   0/30  5/30 west 5         +0.896 to +0.994   +0.394 to +0.528  [class 5]
   west      5   0/30 20/30 west 20        +0.927 to +1.000   +0.410 to +0.513  [class 20]
   west      6   0/30 30/30 west 30        +0.983 to +1.000   +0.431 to +0.505  [class 30]
   west      8   0/30 30/30 west 30        +0.986 to +1.000   +0.419 to +0.554  [class 30]
   east    2.5   0/30  0/30 -              +0.790 to +0.909   +0.535 to +0.625
   east      3   0/30  0/30 -              +0.863 to +0.942   +0.589 to +0.665
   east      4   0/30  8/30 east 8         +0.934 to +0.991   +0.625 to +0.723  [class 8]
   east      5   0/30 30/30 east 30        +0.980 to +1.000   +0.658 to +0.740  [class 30]
   east      6   0/30 30/30 east 30        +0.992 to +1.000   +0.632 to +0.731  [class 30]
   east      8   0/30 30/30 east 30        +1.000 to +1.000   +0.655 to +0.752  [class 30]
   north   2.5   0/30  0/30 -              +0.813 to +0.920   +0.657 to +0.731
   north     3   0/30  0/30 -              +0.835 to +0.939   +0.692 to +0.793
   north     4   0/30  3/30 north 3        +0.941 to +0.990   +0.783 to +0.848  [class 3]
   north     5   0/30 28/30 north 28       +0.979 to +0.997   +0.791 to +0.849  [class 28]
   north     6   0/30 30/30 north 30       +0.985 to +1.000   +0.791 to +0.858  [class 30]
   north     8   0/30 30/30 north 30       +0.996 to +1.000   +0.797 to +0.862  [class 30]
-- reference (30 runs)
   class     d    exc   warn named          class skill        macro skill
   west    2.5   0/30  0/30 -              +0.707 to +0.907   +0.321 to +0.438
   west      3   0/30  0/30 -              +0.820 to +0.942   +0.343 to +0.510
   west      4   0/30  7/30 west 7         +0.895 to +0.989   +0.394 to +0.500  [class 7]
   west      5   0/30 16/30 west 16        +0.942 to +1.000   +0.416 to +0.518  [class 16]
   west      6   0/30 29/30 west 29        +0.975 to +1.000   +0.427 to +0.535  [class 29]
   west      8   0/30 30/30 west 30        +1.000 to +1.000   +0.421 to +0.505  [class 30]
   east    2.5   0/30  0/30 -              +0.772 to +0.909   +0.521 to +0.639
   east      3   0/30  0/30 -              +0.845 to +0.936   +0.584 to +0.675
   east      4   0/30 11/30 east 11        +0.946 to +0.989   +0.616 to +0.709  [class 11]
   east      5   0/30 29/30 east 29        +0.978 to +1.000   +0.647 to +0.729  [class 29]
   east      6   0/30 30/30 east 30        +0.986 to +1.000   +0.640 to +0.757  [class 30]
   east      8   0/30 30/30 east 30        +0.996 to +1.000   +0.659 to +0.742  [class 30]
   north   2.5   0/30  0/30 -              +0.807 to +0.900   +0.652 to +0.747
   north     3   0/30  0/30 -              +0.881 to +0.936   +0.717 to +0.790
   north     4   0/30  5/30 north 5        +0.952 to +0.986   +0.779 to +0.846  [class 5]
   north     5   0/30 27/30 north 27       +0.976 to +0.997   +0.802 to +0.841  [class 27]
   north     6   0/30 30/30 north 30       +0.985 to +1.000   +0.800 to +0.861  [class 30]
   north     8   0/30 30/30 north 30       +0.996 to +1.000   +0.802 to +0.860  [class 30]

(3) 300 noise columns, four balanced classes, 1,500 rows (as noise_multi).
-- application: tables with a column excluded or warned: 0 of 30; columns: 0
   largest macro skill of any of the 300 columns, per table: +0.051 to +0.092; largest class skill: +0.121 to +0.192
-- reference: tables with a column excluded or warned: 0 of 30; columns: 0
   largest macro skill of any of the 300 columns, per table: +0.059 to +0.106; largest class skill: +0.113 to +0.197

per-seed table: ../per_seed/c_honest.tsv (2520 lines)
```

No honest or noise column of the signal tables (12 columns, 3 and 4 classes,
both packages) is excluded or warned on any of 30 seeds, and none of the 300
noise columns with four balanced classes on any of 30 tables; the largest class
skill of any noise column is 0.20. **The price D88 accepts, stated plainly:** an
honest column in which one class lies *d* standard deviations from the others is
warned about as if it might be a leak. At *d* = 3 never; at *d* = 4 on 3 to 11
of 30 tables; at *d* = 5 on most tables (20 of 30 for the rarest class in the
application, 16 in the reference; 27 to 30 for the middle and commonest); at
*d* = 6 and 8 on 29 to 30 of 30. It is never excluded. The `f2` column of D's
tables (west at 2.5 standard deviations) is warned on 1 or 2 of 30 when west has
only 10 to 15 rows (D, column "named").

## D. A class that is rare

```
D. A rare class: 3 classes on 1,000 rows, west with m rows (fast profile, 200 resamples, tool seed 0)
ran = runs that finished; stops = named errors (class_missing with what its message names: holdout, training or folds); folds = folds scored of 5 (range); used = resamples used of 200 (range); int = runs with a skill interval; width = median width of the skill interval; small = small_holdout raised; named = runs where the leak screen warned about or excluded a column (every column here is honest or noise).

== random ==
-- application
       m    ran stops                        folds    used            int   width  small  named
     bal 30/30  -                            5        200          30/30    0.119  0/30  0/30
      10 30/30  -                            5        165 to 195   30/30    0.168 30/30  1/30
      12 30/30  -                            5        184 to 194   30/30    0.156 30/30  1/30
      15 30/30  -                            5        193 to 199   30/30    0.162 30/30  0/30
      20 30/30  -                            5        196 to 200   30/30    0.164 30/30  0/30
      30 30/30  -                            5        199 to 200   30/30    0.160 30/30  0/30
      50 30/30  -                            5        200          30/30    0.153 30/30  0/30
     100 30/30  -                            5        200          30/30    0.153 30/30  0/30
-- reference
       m    ran stops                        folds    used            int   width  small  named
     bal 30/30  -                            5        200          30/30    0.119  0/30  0/30
      10 30/30  -                            5        161 to 192   30/30    0.157 30/30  2/30
      12 30/30  -                            5        184 to 194   30/30    0.157 30/30  0/30
      15 30/30  -                            5        193 to 199   30/30    0.161 30/30  0/30
      20 30/30  -                            5        196 to 200   30/30    0.166 30/30  0/30
      30 30/30  -                            5        199 to 200   30/30    0.162 30/30  0/30
      50 30/30  -                            5        200          30/30    0.153 30/30  0/30
     100 30/30  -                            5        200          30/30    0.147 30/30  0/30

== time ==
-- application
       m    ran stops                        folds    used            int   width  small  named
      10 28/30  class_missing(holdout) 2     2 to 5   50 to 200    26/28    0.148 28/28  0/28
      12 29/30  class_missing(holdout) 1     2 to 5   31 to 200    28/29    0.148 29/29  1/29
      15 30/30  -                            3 to 5   170 to 200   30/30    0.156 30/30  0/30
      20 30/30  -                            4 to 5   170 to 200   30/30    0.158 30/30  0/30
      30 30/30  -                            4 to 5   171 to 200   30/30    0.169 30/30  0/30
      50 30/30  -                            5        200          30/30    0.150 30/30  0/30
     100 30/30  -                            5        200          30/30    0.148 30/30  0/30
-- reference
       m    ran stops                        folds    used            int   width  small  named
      10 28/30  class_missing(holdout) 2     2 to 5   49 to 199    27/28    0.161 28/28  0/28
      12 29/30  class_missing(holdout) 1     2 to 5   29 to 199    28/29    0.147 29/29  1/29
      15 30/30  -                            3 to 5   172 to 200   30/30    0.152 30/30  0/30
      20 30/30  -                            4 to 5   176 to 200   30/30    0.168 30/30  0/30
      30 30/30  -                            4 to 5   184 to 200   30/30    0.156 30/30  0/30
      50 30/30  -                            5        200          30/30    0.149 30/30  0/30
     100 30/30  -                            5        200          30/30    0.147 30/30  0/30

== grouped ==
-- application
       m    ran stops                        folds    used            int   width  small  named
      10  0/30  class_missing(folds) 30      -        -             0/0         -  0/0  0/0
      12 30/30  -                            2        118 to 145   30/30    0.135 30/30  0/30
      15 30/30  -                            2        115 to 145   30/30    0.144 30/30  0/30
      20 30/30  -                            3        115 to 145   30/30    0.138 30/30  0/30
      30 30/30  -                            4        166 to 183   30/30    0.149 30/30  0/30
      50 30/30  -                            5        185 to 198   30/30    0.156 30/30  0/30
     100 30/30  -                            5        197 to 200   30/30    0.147 30/30  0/30
-- reference
       m    ran stops                        folds    used            int   width  small  named
      10  0/30  class_missing(folds) 30      -        -             0/0         -  0/0  0/0
      12 30/30  -                            2        112 to 141   30/30    0.142 30/30  0/30
      15 30/30  -                            2        112 to 139   30/30    0.143 30/30  1/30
      20 30/30  -                            3        112 to 139   30/30    0.140 30/30  0/30
      30 30/30  -                            4        162 to 182   30/30    0.150 30/30  0/30
      50 30/30  -                            5        184 to 199   30/30    0.150 30/30  0/30
     100 30/30  -                            5        195 to 200   30/30    0.155 30/30  0/30

per-seed table: ../per_seed/d_rare_class.tsv (1320 lines)
```

Under the random scheme every run finishes with all five folds scored and an
interval, down to 10 rows of the rare class; the resamples left out for lacking a
class are at most 39 of 200 (10 rows) and none from 50 rows on. The interval on
skill is wider than with balanced classes (median width 0.15 to 0.17 against
0.12), and `small_holdout` is raised on every run of these tables (a quarter of
100 rows is under 50). Under time order with the rare rows at random days, 10 and
12 rows stop with `class_missing` (the holdout) on 2 and 1 of 30; a run that goes
on scores 2 to 5 folds, and 3 runs of the application and 2 of the reference (at
10 and 12 rows) have no interval (fewer than half the resamples hold every
class); from 15 rows every run finishes. Under the grouped
scheme with 10 rows of the rare class (two entities of five) every run stops with
`class_missing` because no fold holds the class in both its training and its
validation rows; from 12 rows (three entities) every run finishes, with 2 folds
scored at 12 and 15 rows, 3 at 20, 4 at 30 and 5 from 50. At 12 to 20 rows each rare
unit holds a quarter or more of its class's rows, so every such run (30 of 30,
both packages) carries `large_group_is_holdout` and `large_group_kept_in_training`. A run under time order
can finish with one holdout row of the rare class (seed 0, 10 rows: holdout
counts 77, 172, 1), which then counts as a third of the headline.

## E. The headline

```
E. The headline (random scheme, fast profile: 200 permutations, tool seed 0)

(1) Four balanced classes, 300 noise columns, 1,500 rows
   application (lab tables): n 30; skill mean -0.0061, sd 0.0290, -0.075 to +0.053; p < 0.05 on 0 of 30 (0.000); p <= 0.10 on 1; smallest p 0.0697
   reference   (lab tables): n 30; skill mean -0.0044, sd 0.0298, -0.053 to +0.058; p < 0.05 on 1 of 30 (0.033); p <= 0.10 on 2; smallest p 0.0249
   application (gate's noise_multi, noise_multi__app.tsv): n 30; skill mean +0.0008, sd 0.0410, -0.110 to +0.071; p < 0.05 on 2 of 30 (0.067); p <= 0.10 on 3; smallest p 0.0100
   reference   (gate's noise_multi, noise_multi__good.tsv): n 30; skill mean -0.0046, sd 0.0325, -0.061 to +0.063; p < 0.05 on 1 of 30 (0.033); p <= 0.10 on 1; smallest p 0.0249

(2) One easy class (e1 at N(3, 1) for it, N(0, 1) for the other two), 1,000 rows
    skill of each mean = 2 x mean - 1; weighted = classes weighted by their holdout rows (F36's reading); macro = plain mean, recomputed (= headline).
-- easy class west, application (30 runs)
   headline skill +0.379 to +0.522 (mean +0.450); recomputed macro differs from headline.score by at most 0.0e+00
   class skills: east +0.021 to +0.283 (mean +0.142); north +0.081 to +0.359 (mean +0.235); west +0.921 to +0.996 (mean +0.972)
   share-weighted skill +0.151 to +0.385 (mean +0.282); macro minus weighted +0.120 to +0.228
   east against north alone (their rows, by p_0), as a skill: -0.134 to +0.146 (mean +0.010)
-- easy class west, reference (30 runs)
   headline skill +0.372 to +0.533 (mean +0.449); recomputed macro differs from headline.score by at most 0.0e+00
   class skills: east -0.012 to +0.303 (mean +0.142); north +0.115 to +0.353 (mean +0.243); west +0.886 to +0.991 (mean +0.962)
   share-weighted skill +0.178 to +0.389 (mean +0.285); macro minus weighted +0.135 to +0.217
   east against north alone (their rows, by p_0), as a skill: -0.167 to +0.202 (mean +0.011)
-- easy class north, application (30 runs)
   headline skill +0.701 to +0.856 (mean +0.807); recomputed macro differs from headline.score by at most 0.0e+00
   class skills: east +0.755 to +0.871 (mean +0.821); north +0.913 to +0.992 (mean +0.967); west +0.391 to +0.728 (mean +0.632)
   share-weighted skill +0.823 to +0.920 (mean +0.890); macro minus weighted -0.122 to -0.062
   east against west alone (their rows, by p_0), as a skill: -0.305 to +0.251 (mean -0.041)
-- easy class north, reference (30 runs)
   headline skill +0.770 to +0.837 (mean +0.807); recomputed macro differs from headline.score by at most 0.0e+00
   class skills: east +0.780 to +0.886 (mean +0.826); north +0.930 to +0.984 (mean +0.965); west +0.532 to +0.729 (mean +0.631)
   share-weighted skill +0.855 to +0.909 (mean +0.890); macro minus weighted -0.109 to -0.066
   east against west alone (their rows, by p_0), as a skill: -0.328 to +0.324 (mean +0.012)

(3) Two classes (yes 30%), 1,000 rows: roc_auc_ovr on [1 - y_pred, y_pred] against headline.score
   application: 30 runs, metric ['roc_auc']; largest |roc_auc_ovr - score| 0.00e+00; largest |roc_auc - score| 0.00e+00; the two class values differ by at most 0.00e+00; class_scores null on 30
   reference  : 30 runs, metric ['roc_auc']; largest |roc_auc_ovr - score| 0.00e+00; largest |roc_auc - score| 0.00e+00; the two class values differ by at most 0.00e+00; class_scores null on 30

per-seed table: ../per_seed/e_headline.tsv (240 lines)
```

(1) On four-class noise the headline skill is centred on zero (means −0.006 to
+0.001, spread 0.03 to 0.04) and p < 0.05 on 0 to 2 of 30 per sample: 4 of 120
runs in all (0.033). Thirty tables cannot pin a share near 0.05 to better than
about ±0.08; nothing here says the p-value is off. (2) With one class easy and the
other two indistinguishable, the share-weighted mean would read 0.12 to 0.23 lower
than the headline when the easy class is the rare one, and 0.06 to 0.12 higher
when it is the common one. **The class scores do not always show what D85 point 2
says they show:** when the easy class is the commonest (north), the two classes
that cannot be told apart from each other score 0.82 (east) and 0.63 (west) as
skills against the rest, because each is told apart from north; only the skill of
east against west alone (−0.33 to +0.32, mean about 0) shows that they cannot be
told apart, and the tool does not report it. When the easy class is the rarest the
two others score 0.14 and 0.24, which does show it. (3) With two classes,
`stages.roc_auc_ovr` on `[1 − y_pred, y_pred]` equals `headline.score` exactly on
30 of 30 in both packages, and the two class values are equal.

## F. Run time

```
package: mlprofessor at the repo root; cores: 2
profile	classes	seconds	load_1min_before	metric	model	skill
fast	2	0.8	0.77	roc_auc	linear-0	0.666
fast	3	0.3	0.79	roc_auc_ovr	linear-0	0.593
fast	5	0.3	0.79	roc_auc_ovr	linear-0	0.472
fast	10	0.3	0.79	roc_auc_ovr	linear-0	0.457
full	2	11.8	0.79	roc_auc	linear-4	0.666
full	3	22.5	0.83	roc_auc_ovr	linear-5	0.593
full	5	34.5	0.89	roc_auc_ovr	linear-4	0.472
full	10	59.4	0.94	roc_auc_ovr	linear-5	0.459
```

One run each, the machine quiet (load before each run 0.8 to 0.9 on 2 cores).
The fast profile is under a second at every number of classes (the first run
includes the libraries' first use). The full profile on 2,000 rows by 10 columns
takes 12 seconds with two classes, 23 with three, 35 with five and 59 with ten:
about five times as long at ten classes as at two, boosting's one tree per class
in each iteration. A full run on 100,000 rows by 100 columns with many classes was
not measured (it would take hours on two cores). The fit of each family alone
(`time_by_classes.py`, kept from the build session):

```
rows	classes	linear	tree	forest	boosting
2000	2	0.01	0.05	0.69	0.29
2000	3	0.00	0.02	0.62	0.92
2000	5	0.01	0.05	0.82	1.34
2000	10	0.02	0.06	0.81	3.26
2000	20	0.02	0.04	1.13	4.08
2000	50	0.05	0.05	0.98	7.01
5000	2	0.00	0.08	1.20	0.23
5000	3	0.01	0.07	1.15	0.64
5000	5	0.01	0.07	1.26	1.09
5000	10	0.02	0.08	1.43	2.33
5000	20	0.03	0.09	1.72	4.96
5000	50	0.07	0.14	2.80	13.16
```

## G. The application against the reference

```
G. The application against the reference on the tables of A to E (fast profile, tool seed 0)
pairs of runs compared: 1110 (grouped 210, random 660, time_ordered 240)
runs with a structural difference (outcome, task, rows, a column's role or leak rule, the warnings): grouped 1 of 210, random 83 of 660, time_ordered 1 of 240

...
== the same, counted by table and column (runs in which the two packages differ on that column's role, leak rule or warnings) ==
   a_main_3c        a_changed_01        7 of 30 seeds
   a_main_3c        a_changed_05        5 of 30 seeds
   a_main_3c        a_mostly_1st_96     6 of 30 seeds
   a_main_3c        a_mostly_last_96   16 of 30 seeds
   a_main_4c        a_changed_01       12 of 30 seeds
   a_main_4c        a_mostly_1st_96     3 of 30 seeds
   a_main_4c        a_mostly_2nd_96     7 of 30 seeds
   a_main_4c        a_mostly_last_96    5 of 30 seeds
   b_flags_random   b_flip1_east        4 of 30 seeds
   b_flags_random   b_flip1_north       5 of 30 seeds
   b_flags_random   b_flip1_west        5 of 30 seeds
   b_flags_random   b_flip2_west        2 of 30 seeds
   c_distance       sep_east_4          9 of 30 seeds
   c_distance       sep_east_5          1 of 30 seeds
   c_distance       sep_north_4         4 of 30 seeds
   c_distance       sep_north_5         5 of 30 seeds
   c_distance       sep_west_4         10 of 30 seeds
   c_distance       sep_west_5         12 of 30 seeds
   c_distance       sep_west_6          1 of 30 seeds
   d_010_random     f2                  1 of 30 seeds
   d_012_random     f2                  1 of 30 seeds
   d_015_grouped    f2                  1 of 30 seeds

== time order: every number must agree ==
no difference in outcome, task, rows, roles, leak rules, warnings, headline score and skill, model, folds scored, class scores or any column's macro skill
interval keys that differ under time order (open: the resamples' stream, spec 11): interval_method on 1 runs, n_resamples_used on 112 runs, skill_high on 205 runs, skill_low on 205 runs, warning interval_approximate on 1 runs, warning no_interval on 1 runs; 207 runs in all
```

Over 1,110 pairs of runs the two packages agree on the outcome, the task and
the row counts of every run, under every scheme (the grouped holdouts too).
Under the random and grouped schemes 84 runs differ in one or more columns' role,
leak rule or warning, 197 differences in all (each listed in
`reports/g_agreement.txt` with both outcomes and both macro skills): every one is
a column near a threshold (a copy with 1% of its cells changed, at 0.98; rule 1
at 96/4; a flag with 1% or 2% flipped, an honest column at 4 to 6 standard
deviations, and `f2` beside a rare class, at 0.98 of the class reading; a copy
with 5% changed, at 0.90), whose readings move a little with the rows each
package puts in its holdout and folds. Under time order the two agree on everything compared: outcome,
task, rows, every column's role, leak rule and macro skill, the warnings, the
headline score and skill, the model, the folds scored and the class scores. The
interval differs on 207 of 240 time-ordered runs (which blocks are drawn is open,
spec 11), and on one run (`d_010_time`, seed 21) that moves the run across the
half rule: the application used 97 resamples of 200 and reports no interval
(`no_interval`), the reference used at least 100 and reports one
(`interval_approximate`).

## The faults of the pass on the multiclass runs

```
H. F36 and F42 on signal_multi, 30 data seeds (gate's table and flags, fast profile, tool seed 0)
-- good: 30 runs; predictions header(s): ['row,y_true,p_0,p_1,p_2']
   headline.score minus the plain mean recomputed from p_i: +0.000000 to +0.000000; zero on 30 of 30; class scores equal to the recomputed values on 30
   headline skill +0.626 to +0.780
-- F36: 30 runs; predictions header(s): ['row,y_true,p_0,p_1,p_2']
   headline.score minus the plain mean recomputed from p_i: -0.046923 to -0.023987; zero on 0 of 30; class scores equal to the recomputed values on 30
   headline skill +0.537 to +0.732
-- F42: 30 runs; predictions header(s): ['row,y_true,y_pred']
   no p_i columns: the headline cannot be recomputed on any seed
   headline skill +0.626 to +0.780
```

The good copy gives the same skills as the gate author's runs of the good
reference (0.626 to 0.780). F36 reads 0.024 to 0.047 below the plain mean on
every seed, and its skill drops to 0.537 to 0.732 (inside the band 0.54 to
0.89 on 29 of 30 seeds), so `multi.headline_recomputed` is what catches it; F42 writes
`row,y_true,y_pred` on every seed.

## Measured by others (copied here as given)

**The two gate bands** (the gate author; `lab/measure_bands.py`, run in the
gate author's scratch folder with command-line runs of the gate's own tables, and
made portable here: it now writes to `<work>/bands/` and makes its broken copies
itself;
per-seed files `per_seed/bands/`, printed summary `reports/bands_measure_bands.txt`;
report `others/gate.md`):

```
SUMMARY (headline.skill over 30 data seeds)
noise_multi   F1    n=30 +0.553 to +1.000 (mean +0.825, sd 0.204); mean +- 4.5 sd -0.092 to +1.742; west top on 4; models {'linear-0': 13, 'tree-0': 17}
noise_multi   app   n=30 -0.110 to +0.071 (mean +0.001, sd 0.041); mean +- 4.5 sd -0.184 to +0.185; west top on 5; models {'linear-0': 17, 'tree-0': 13}
noise_multi   good  n=30 -0.061 to +0.063 (mean -0.005, sd 0.033); mean +- 4.5 sd -0.151 to +0.142; west top on 9; models {'linear-0': 13, 'tree-0': 17}
signal_multi  F37   n=30 -0.077 to +0.053 (mean -0.016, sd 0.032); mean +- 4.5 sd -0.160 to +0.129; west top on 0; models {'tree-0': 29, 'linear-0': 1}
signal_multi  app   n=30 +0.642 to +0.794 (mean +0.723, sd 0.041); mean +- 4.5 sd +0.538 to +0.909; west top on 30; models {'linear-0': 30}
signal_multi  good  n=30 +0.626 to +0.780 (mean +0.718, sd 0.038); mean +- 4.5 sd +0.547 to +0.888; west top on 30; models {'linear-0': 30}
```

| Dataset | Reference range (mean, sd) | Application range (mean, sd) | Band (reference mean ± 4.5 sd, rounded outwards) | Broken copy, 30 seeds | Gap |
|---|---|---|---|---|---|
| `signal_multi` | 0.626 to 0.780 (0.718, 0.038); west highest 30/30 | 0.642 to 0.794 (0.723, 0.041); west highest 30/30 | 0.54 to 0.89 | F37: −0.077 to +0.053; west highest 0/30 | 0.49 |
| `noise_multi` | −0.061 to +0.063 (−0.005, 0.033) | −0.110 to +0.071 (+0.001, 0.041) | −0.16 to 0.15 | F1: +0.553 to +1.000 (1.000 on the 17 seeds where the tree is chosen) | 0.40 |

**The proof of the nine new pairs**, by hand (the self-test cannot run on two
cores): each of F36 to F42 fails exactly its own check on the whole fast gate;
F42 fails the five multi checks that read a finished run, F1 six checks, F2 ten
(`others/gate.md`).

**Binary and regression runs unchanged** (`compare_runs.py`, the application's
gate runs before and after the pass, compared in the build session; its output
is `reports/compare_runs_application.txt`): 48 runs the same, 38
with byte-identical `predictions.csv` and a `profile.json` that differs only as
contract 0 allows, 10 with no result before and after (nine that stop with the
same error, and `full_signal_reg_j4`, which does not finish in the gate's 180
seconds on two cores, before or after). Three of the 38 are runs of the full
profile (`full_noise_small`, `full_signal_clf_j1`, `full_signal_reg_j1`), made
again at the end of the session with `--only model.selection_full,output.same_at_any_n_jobs`:
`model.selection_full` passes; `output.same_at_any_n_jobs` cannot pass on two
cores, where its run at four jobs times out, as it did before the pass.

**The mutation check on the new variants** (`reports/mutation_new_variants.txt`):
`verify/mutation_check.py --jobs 2 --only good,F36,...,F42,M70,...,M81`, 51
minutes: the good reference fails none of 2,327 tests, and each of the 19
variants fails at least one. The other 113 variants were not run in the
session.

**The generated tables** (`others/tables.md`): 270 tables run on both sides
(29 `three_classes`, 41 `ambiguous_int`, 100 of the tenth series, 100 older), no
disagreement; the 1,200 older default tables are unchanged.

**Which tests each fault fails** (`others/tests.md`): with each of F36 to F42
and M70 to M81 switched on in the reference, the tests that fail. The mutation
check itself was run for `good` and `M70` only at that point (good fails 0 of
2,326 tests, M70 fails 4), then for the 19 new variants
(`reports/mutation_new_variants.txt`), and then whole, on GitHub's runners (see
"The long proofs on GitHub's runners", at the end).

## The long proofs on GitHub's runners (D89)

After the pass was merged, everything the two-core session could not run was run
by the workflow `Long proofs` (`.github/workflows/long-proofs.yml`) on GitHub's
Linux runners: 4 cores, Python 3.12, the pinned libraries. It ran twice on
2026-12-12, once on the pull request that added the workflow and once on the one
that added D89; every job of both runs passed. `reports/long_proofs_github.txt`
holds each job's verdict lines and its start and end.

| Proof | Result | Time on a runner |
|---|---|---|
| Test suite | 2,368 passed; only the four `test_judge_tools*.py` files left out (2,366 on the first run, before D89, with one README test left out) | 3 to 4 minutes |
| Full gate, slow checks included | 67 of 67 checks | 2 minutes |
| Gate self-test | 51 broken copies each caught by a check that names it; 67 of 67 pairs seen failing; the good copy passes twice with the same results | 1 h 36 min and 2 h 45 min (the full gate took 54 s and 98 s on those two runners) |
| Mutation check, 11 shards of 12 variants | each of the 132 variants fails at least one test; the good reference fails 0 of 2,327 | 23 to 42 minutes a shard |
| Perturbation battery | 1,725 tool runs: 1,718 pairs hold, 7 stated limits, 0 open, 0 failing | 23 to 29 minutes |
| Generated tables | 1,300 of 1,300 agree with the reference; 0 stated limit, 0 open, 0 fail | 6 minutes |

What this does not show: nothing here was run on the owner's machine, so no
timing of the spec was measured again; and `loop/run_loop.py doctor`, which is
about that machine, was not run. The mutation check reports the README tests
apart, as it always has: on the reference 5 of 41 fail, because the README
quotes the application's own messages.

