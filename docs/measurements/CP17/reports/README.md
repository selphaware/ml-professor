# What proved the fifteenth pass

Run in the session of 2026-12-30 on a two-core Linux machine with the pinned libraries. The
long proofs were run on GitHub's runners as well (`.github/workflows/long-proofs.yml`).

| File | What it is | What it says |
|---|---|---|
| `pairs.txt` | each new check of the two judges on the broken copy of the fault it names: F58 to F67, P33 to P41 | every one is seen failing |
| `mini_mutation.txt` | the twenty-seven new variants of the reference (F58 to F67, M114 to M130) and the good one against the pass's own test files, 333 tests | the good one fails none, each variant at least one |
| `generated_tables.txt` | the pass's own series of tables, 1,500 from seed 71 and 700 from the usual seed | 2,200 agree |
| `differential.txt` | 750 calls with a `params` and a `folds` drawn at random, under time order, on both builds | none disagrees |
| `every_param.txt` | every parameter of the catalogue at values it says it takes, handed to scikit-learn | each is taken and reaches the estimator. "raised" is a combination of values that no fit of those rows can have; "moves nothing here" a parameter that changed no prediction on those rows |
| `unchanged.txt` | the runs before this pass and after it, with neither argument passed | the same, number for number |

**What proving it found.** Two broken copies of the gate were not what they said. F59 passed its
own check: a tree left to grow gives two predictions as well, 0 and 1, so "two distinct values"
could not tell it from the tree of one question that was asked for; the check now asks that both
lie between 0 and 1. F62 ended in an error of its own before any check could see a holdout that
moved. P38 passed every test: on the one table of its test the setting closest before the holdout
was the closest on it too; the test now has two tables on which they differ, and says so.
