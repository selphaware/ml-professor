# Sine target: results (2026-11-28)

Provisional until phase 1 closes (D86). Method and rerun steps: `../README.md`.

## Verdict

The profiler found the planted signal and got within 0.010 to 0.022 of the
best skill any model could get on each holdout, on all five tables. It named
`x` as the only column the headline rests on and gave the noise columns no
weight. Every number recomputes from the source and `predictions.csv`. Nothing
contradicts the known answer.

## Headline, five tables, full profile

| Table seed | Chosen | Skill | 95% interval on skill | Oracle sin(x), same rows | Gap |
|---|---|---|---|---|---|
| 0 | boosting-2 | 0.8374 | 0.8185 to 0.8540 | 0.8590 | 0.0216 |
| 1 | boosting-3 | 0.8481 | 0.8306 to 0.8638 | 0.8630 | 0.0149 |
| 2 | boosting-3 | 0.8183 | 0.7970 to 0.8366 | 0.8309 | 0.0127 |
| 3 | boosting-2 | 0.8379 | 0.8204 to 0.8547 | 0.8483 | 0.0103 |
| 4 | boosting-3 | 0.8329 | 0.8142 to 0.8501 | 0.8466 | 0.0137 |

The ceiling in expectation is 0.8475. The oracle on each holdout moves around
it (0.831 to 0.863) because 750 rows carry their own luck with the noise. The
headline sits below the oracle on every table, as it must. The p-value is
0.000999 on every table, the smallest that 1,000 shuffles can give. No warnings.

Seed 0 in detail: 3,000 rows loaded, none dropped, 2,250 training and 750
holdout; regression decided by the rule (3,000 distinct values); holdout MSE
0.1009 against 0.6207 for the training mean. `rests_on` is `x` alone, with a
skill fall of 1.586: shuffling `x` takes skill to −0.75. Every noise column's
fall is within ±0.002.

## By family (seed 0, cross-validation inside the training rows)

Approximate skill, 1 − CV MSE ÷ training variance of `y`, best configuration
of each family:

| Family | CV skill | Known answer |
|---|---|---|
| linear (ridge) | 0.020 | about 0.03: a line cannot follow four periods |
| random forest | 0.644 | should reach about 0.84 (see finding below) |
| gradient boosting | 0.829 | ceiling 0.8475 |

Seeds 1 to 4 agree: linear 0.020 to 0.041, forest 0.604 to 0.637, boosting
0.828 to 0.837.

## Fast profile (seed 0)

Skill 0.674 (0.639 to 0.714) with the single unlimited-depth tree, against an
oracle of 0.849 on its 500 holdout rows; linear 0.027. A tree grown to one row
per leaf predicts each point from roughly one neighbour's noisy value, so its
error is about twice the noise variance, and skill about 1 − 0.18 ÷ 0.59 = 0.69.
That is the fast profile doing what it is for: a quick look that understates.

## Reproducibility

`full_seed0` (2 threads) and `full_seed0_njobs1` (1 thread) give the same
`profile.json` apart from `meta.timing` and `meta.n_jobs`, and the same
`predictions.csv`, byte for byte. A full run took 20 seconds on 2 cores.

## Finding for the owner: the forest is handicapped on a sparse-signal table

The forest's six configurations all consider one third of the columns, or the
square root of their number, at each split (D16). Here one column in six (one
in nine after encoding) carries the signal, so most splits cannot use it, and
the forest stops near 0.62 to 0.64 where it should reach about 0.84. Checked
outside the tool with scikit-learn's forest, `min_samples_leaf=20`, 5 folds on
the seed-0 table:

| Columns | `max_features` | CV skill |
|---|---|---|
| all 9 (one-hot) | 1/3 | 0.455 |
| all 9 (one-hot) | 1.0 | 0.840 |
| `x` only | 1/3 | 0.843 |
| `x` only | 1.0 | 0.843 |

This did not cost the headline here, because boosting was also tried and was
chosen, which is why several families are tried. On a table where boosting
struggles and the signal is in a few columns among many, the forest would
understate, and so might the headline. A forest grid with `max_features=1.0`
(the scikit-learn default for regression) as well would close it, within D8's
limit of 8 configurations per family. This is a methodology question for the
owner, not a defect against the spec.
