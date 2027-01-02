# Sine target: a known answer for Predictable Professor

A synthetic table whose target is a sine of one feature, profiled by
`mlprofessor` as it stands in this repo. The answer is known by construction,
so the run can be checked against it rather than taken on trust.

## The table

`scripts/make_sine.py --seed N` writes `data/sine_seedN.csv`, 3,000 rows:

| Column | How it is drawn | Carries |
|---|---|---|
| `x` | Uniform on 0 to 8π (four whole periods) | the signal |
| `noise_1` to `noise_4` | Normal(0, 1), independent | nothing |
| `noise_cat` | one of `a`, `b`, `c`, `d`, independent | nothing |
| `y` (target) | sin(x) + Normal(0, 0.3) | |

What is known before any model runs:

- **Ceiling.** Over whole periods Var(sin x) = 0.5 and the noise variance is
  0.09, so no model can beat skill 0.5 / 0.59 = **0.8475** against the
  training-mean baseline, in expectation. On a given holdout the exact ceiling
  is the skill of the true curve sin(x) on those rows; `check_run.py` computes it.
- **A linear model is close to useless.** cov(x, sin x) = −1 and Var(x) = 52.6,
  so the best straight line has R² of about 1 / (52.6 × 0.59) = 0.03.
- **Only `x` matters.** Shuffling any other column must leave the skill where it is.

`data/build_info_seedN.json` records the parameters, the ceiling and the
file's SHA-256. The file is written with `\n` line endings, so the hash is the
same on Windows and Linux. `data/` is not committed (D86); the script rebuilds it.

## The runs

Every run says `--no-time-order --no-entities`: the rows are independent draws,
so the random scheme is the right one (D6, D62).

| Folder | Table | Profile | Seed |
|---|---|---|---|
| `runs/full_seed0` | seed 0 | full | 0 |
| `runs/full_seed0_njobs1` | seed 0 | full, `--n-jobs 1` | 0 |
| `runs/fast_seed0` | seed 0 | fast | 0 |
| `runs/full_seed1` to `runs/full_seed4` | seeds 1 to 4 | full | 0 |

These runs were made on 2026-11-28 in a Linux workspace, with the package
copied from this repo and the pinned versions from `requirements.txt` (pandas
3.1.1, numpy 2.5.4, scikit-learn 1.9.1, threadpoolctl 3.8.0, with scipy 1.18.1
and joblib 1.6.0), on Python 3.13.18 rather than the venv's 3.12, with 2 cores.

`scripts/check_run.py --data CSV --run FOLDER` reads only the source and the
run's two files and recomputes: the row accounting, each `y_true` against the
source, every column accounted for once, the headline score, baseline and
skill from `predictions.csv`, that the headline is not the best CV score, and
the oracle skill of sin(x) on the same holdout rows. Under the fast profile the
row cap drops rows the output does not name, so there the baseline is taken as
reported and only the score and skill are recomputed.

## Rerun on eagle1

From `E:\CODE\ml-professor`, in PowerShell:

```powershell
cd E:\CODE\ml-professor
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe experiments\sine\scripts\make_sine.py --seed 0 --out experiments\sine\data
Get-FileHash experiments\sine\data\sine_seed0.csv -Algorithm SHA256
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe -m mlprofessor profile --data experiments\sine\data\sine_seed0.csv --target y --no-time-order --no-entities --profile full --seed 0 --out experiments\sine\runs\eagle1_full_seed0
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe experiments\sine\scripts\check_run.py --data experiments\sine\data\sine_seed0.csv --run experiments\sine\runs\eagle1_full_seed0
```

The hash should be `5BD60258CDC1342646D289B3546CFAEE269E05A0591E81E3B18849169A28D8DB`.
The headline should be skill 0.837389826 with `boosting-2`, and the check
should end with `"reconciled": true`. `profile.json` will not match byte for
byte: `input.source`, `meta.versions.python`, `meta.n_jobs` and `meta.timing`
differ by machine.

Results: `reports/results.md`.
