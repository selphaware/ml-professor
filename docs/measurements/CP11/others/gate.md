# Gate author's report (tenth pass), condensed by the lead

Datasets appended last (seeds 1156-1160): signal_multi, noise_multi, rare_class,
leak_multi, late_class. signal_multi/rare_class/leak_multi come from
`make_signal_multi(seed, n, leak, west_rows)`; noise_multi is
`make_noise(s, classes=NOISE_CLASSES)` (300 noise columns, four balanced classes);
late_class is `make_late_class`. The categorical feature is named `area` (levels k1
to k4) because `region` is the target. `refund_amount` is a number, different in
every row, filled for west only. All 41 older datasets byte-identical, same seeds.

Totals: `--list` 67 checks (64 with catches, 2 slow); `--matrix` 51 failure modes;
67 pairs of a check and a mode (58 + 9).

## Bands (spec 10.1 method: data seeds 1115 + 100k, k = 0..29, tool seed 0, fast, one thread)
| Dataset | Reference range (mean, sd) | Application range (mean, sd) | Band | Faulty copy, 30 seeds | Gap |
|---|---|---|---|---|---|
| signal_multi | 0.626 to 0.780 (0.718, 0.038); west highest 30/30 | 0.642 to 0.794 (0.723, 0.041); west highest 30/30 | 0.54 to 0.89 | F37: -0.077 to +0.053; west highest 0/30 | 0.49 |
| noise_multi | -0.061 to +0.063 (-0.005, 0.033) | -0.110 to +0.071 (+0.001, 0.041) | -0.16 to 0.15 | F1: +0.553 to +1.000 (1.000 on the 17 seeds where the tree is chosen) | 0.40 |
Each band is the reference mean +- 4.5 sd, rounded outwards. Application's lowest
values sit 0.10 (signal) and 0.05 (noise) inside the band. F36 and F42 were not
measured over 30 seeds (they fail structurally, on every seed by construction).
Per-seed files: per_seed/bands/, script lab/measure_bands.py (in docs/measurements/CP11/).

## Proof of the nine new pairs (by hand; the self-test cannot run on two cores)
| Check | Names | Failed on that fixture | Also failed on |
|---|---|---|---|
| multi.headline_recomputed | F36, F42 | F36 yes (score 0.852211 is the share-weighted value; plain mean 0.882472); F42 yes (header row,y_true,y_pred) | - |
| multi.signal | F37 | yes (skill -0.028) | F42 |
| multi.noise | F1 | yes (skill 0.553) | F42 |
| multi.rare_class_stops | F38 | yes (exit 0) | - |
| multi.leak_excluded | F2, F40 | F2 yes (region_code a feature); F40 yes (refund_amount a feature) | F42 |
| multi.class_leak_warned | F39 | yes (no warning) | F2, F42 |
| multi.class_missing_stops | F41 | yes (exit 0) | - |
Whole fast gate on each fixture: F36-F41 each fail exactly their own check; F42
fails 5 (every multi check that reads a finished run); F1 fails 6 (its older checks
plus multi.noise); F2 fails 10 (its older checks plus multi.leak_excluded and
multi.class_leak_warned).

Application, --fast: GATE: PASS (65 checks), 2 skipped as slow. Good reference
fixture, --fast: GATE: PASS (65 checks). compare_runs: every older fast run of the
application byte-identical to before the pass (45 runs). Fast gate time on this
machine: 35 s before, 42 s after.
mutation_check.py: CASES has 133 entries (132 variants plus good);
`--only good,M70`: good failed 0 of 2,326 tests (416 s), M70 failed 4; PASS.

Application against reference on the new gate runs and over the 30 seeds: same
task, row counts, roles, validation and warning codes on all; only the chosen model
on noise_multi differs on 14 of 30 seeds (the random split is open, spec 11).
