# Independent review of pass 11 (CP12, D90): a caller's override of column roles

Session of 2026-12-15. A reviewer that had built none of the pass read the
contract, the application, the reference, the gate and the tests, and ran
its own tables on both implementations. Read-only. This file records its
findings as reported and what became of each; the fixes are D91 and section
11 of `docs/change-prompts/CP12-role-override.md`.

The pass as reviewed passed everything it was judged by: the per-edit gate
(71 checks) on both sides, the suite (2,600 tests), each of the 18 broken
copies failing the tests named for it, 500 generated tables and 336 battery
pairs.

## Verdict: FIX FIRST

The build conformed to the contract everywhere probed, and the invariant
held. The verdict rested on a consequence of the contract that D90 had not
ruled on.

## Findings

### 1. High. Methodology: an identifier or date-number column forced in switched off the copies rule, in silence

Table: 600 rows of pure noise (three float features, a random binary
target), each written twice and shuffled, plus `rid` (distinct whole
numbers) and `day` (distinct `YYYYMMDD` numbers). Full profile, seed 0,
`time_col=False`, `group_col=False`. On the application:

| Call | Result |
|---|---|
| no `roles` | stops, `holdout_copies_in_training` (230 of 300 holdout rows) |
| `duplicates="keep"` | skill 0.892, with `holdout_copies_kept` |
| `duplicates="group"` | skill −0.065, with `same_features_grouped` |
| `roles={"rid": "feature"}` | finishes: skill 0.637 (interval 0.53 to 0.73, p = 0.001), `n_holdout_copies` 0 |
| `roles={"day": "feature"}` | finishes: skill 0.689 |
| `duplicates="group"` and `roles={"rid": "feature"}` | scheme `random`, `n_rows_same_features` 0, skill 0.637, no `same_features_grouped` |
| the same table without the repeats, `rid` forced in | skill −0.104 |

The only related warning was `role_overridden`, which said nothing of
copies; `headline.rests_on` did not list `rid`. The reference agreed (skill
0.569 and 0.618); seed 7 gave 0.556. D60's stated limit covers a copy that
differs in an added column, but rules 8b and 2a were what kept an
identifier out of that comparison, and the override undid exactly that.

**What became of it:** put to the owner, who ruled (D91 point 1). The lead
first built the stricter reading, in which the copies rule leaves such a
column out and the run still stops. The owner chose the other: every
feature is compared, the run goes ahead, and one `copies_rule_bypassed`
warning says how many holdout rows have a copy once the forced-in columns
are left out. It is a stated limit of spec 11. Gate check
`roles.copies_bypass_named` with the broken copy F49 (the warning is never
raised); small faults M94, M95 and M98; the battery change
`identifier_forced_in`; generated tables with rows written twice beside a
forced-in column.

### 2. Medium. Methodology, and a contradiction in the spec: a date-number column forced in silenced `date_column_undeclared`

A random walk of 900 daily rows with `day` as `YYYYMMDD` and one noise
column, full profile. `time_col=False`, no `roles`: skill −0.002, with
`date_column_undeclared`. `time_col=False`, `roles={"day": "feature"}`:
skill 0.986, p = 0.001, with `role_overridden`, `leak_screen_overridden`
and `near_perfect_headline`, each of which asks whether the column is known
before the outcome. For a date it is, so they reassure; the cause, a random
split of rows ordered in time, was no longer stated by any warning. The
spec said in bold that an override never silences what the tool says about
the caller's own statement, and then silenced it for `"feature"`.

**What became of it:** built, D91 point 2. The column keeps its
`date_column_undeclared` warning and is still named by the message of
`time_order_undeclared`. Small fault M96.

### 3. Low. Spec: a stale sentence
Section 11 still said the override "is built after the hardening passes".
**Corrected.**

### 4. Low. Spec and README: "only three exclusions can be overruled"
Wrong twice: rule 6a can never in effect be overruled (rule 6b refuses), and
the leak screen's exclusion is a fourth that can. And the README said that
`headline.rests_on` and the near-perfect warning "will name" a kept leak;
with six noisy copies kept, one was not listed. **Reworded in both; the
README test asserts that the section does not say a text column can be
forced in.**

### 5. Low. Spec: the `infinite_values` row of 2.5 said "one per numeric feature"
Step 5 gives it to a caller-excluded numeric column too. **Amended.**

### 6. Low. Reference, from before this pass
With no `roles`, a float identifier holding one infinite and one too-large
cell: the application raises no `infinite_values` warning, the reference
raised one. The spec says features only. **Fixed in the reference; the
generated tables' eleventh series now draws such a column.**

### 7. Low. Application: `input.roles` was not plain text for a `str` subclass
`roles={"f2": Role.X}` with a `str` Enum left the Enum in
`to_dict()["input"]["roles"]`; the file was right. **Built, D91 point 3;
small fault M97.**

### 8. Low. Thin tests
Every new test but one ran the random scheme under the fast profile;
nothing tested the sets of `duplicates="group"` leaving out a
caller-excluded column. The reviewer ran those paths by hand and found both
sides right. **Cases added for the grouped scheme, time order with
entities, the full profile and the fast cap with entities; small fault M94.
A fuller matrix is in `docs/BACKLOG.md`.**

### 9. Low. Documents
An ambiguous sentence in `CLAUDE.md`; the README tests counted and not
named in the test plan; `--role -x=excluded` exits 2 and needs
`--role=-x=excluded`. **All three corrected or stated.**

## Verified and found sound, as reported

- The invariant, on nine tables of the reviewer's own (the full profile,
  time order with entities, `duplicates="group"`, multiclass, the fast cap
  with and without entities, integer column names, a messy table, time
  order with a gap), against the build before the pass: every document and
  `predictions.csv` identical but for `input.roles`.
- A column forced out equals the table without it under the random and
  grouped schemes, the fast cap, time order with entities and multiclass.
- Forced in: 25 cases and a matrix of 162, no raw exception, both sides
  agreeing on every outcome.
- A kept leak under every scheme: the other columns screened identically.
- Each of the 18 broken copies identical to the good reference with no
  `roles`.
- The reference and the application differ in structure, helper names and
  every message text.

## Not checked by the review

The suite, the gate, the self-test, the whole mutation check, the battery
and the generated tables were not run again; nothing was run on Windows.
No second review was run after D91 was built, in either of its two forms: the fixes were judged by the
gate, the tests, the broken copies and the judge's two other tools, as the
record of the pass sets out.
