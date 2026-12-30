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
| `long_proofs_github.txt` | the long proofs on GitHub's runners, of the pass as merged | every job passed |
| `unchanged.txt` | the runs before this pass and after it, with neither argument passed | the same, number for number |
| `odd_values.txt` | every parameter given 172 values nobody should give it, on both builds | each is refused by name or taken, and both builds read them the same |
| `extremes.txt` | every parameter at the ends of what it says it takes, through a whole run: 1,159 | a result or a named error; nothing crashed and nothing failed to end |

**What proving it found.** Two broken copies of the gate were not what they said. F59 passed its
own check: a tree left to grow gives two predictions as well, 0 and 1, so "two distinct values"
could not tell it from the tree of one question that was asked for; the check now asks that both
lie between 0 and 1. F62 ended in an error of its own before any check could see a holdout that
moved. P38 passed every test: on the one table of its test the setting closest before the holdout
was the closest on it too; the test now has two tables on which they differ, and says so.

**What the last reading found,** the lead's own, of the finished code before the release:

- 29 of the 172 odd values ended in an error of Python's own, or in no memory: a whole number
  beyond any float, a fraction in a range, an array of one number, a tuple in a tuple.
- The values of a range followed the caller's own precision for Python's `decimal`: at two digits
  0.1234 to 0.1236 by 0.0001 ran as 0.12 alone, in silence.
- A product of whole numbers was rounded to twelve digits as any other product is.
- **The svm had no limit on its steps.** With the linear kernel they grow with `C`, so an honest
  grid could run for hours in silence, and a tolerance below the reach of arithmetic for ever. It
  has libsvm's own now, ten million, and a fit that reaches it is named.
- The message of a gap too large, or of too few timestamps, did not say that fewer folds help.
- The reference rounded a product through a float, so that a half could go the other way.
