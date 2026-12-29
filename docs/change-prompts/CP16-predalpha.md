# CP16 — pass 15: the `predalpha` family, and how far the next row moves

**What this file is.** Like CP11 to CP15, a record of a pass built in one session,
not a prompt that started a loop. The contract is spec 13.10; the rulings are D103
to D106.

**The owner's request (2026-12-28):** add the `predalpha` library (his own, on PyPI
at 0.3.0) to ML Professor as a model, starting with the code, then the API, the site
and the MCP, preselected on the site.

**Measured before anything was built.** PredAlpha forecasts the next change of a
price. On eight made price series with calm spells and storms, as a plain model of
the next value it gave the last value to four decimals (skill −0.0001 against it),
and its own range scored 15% better than a range of one fixed width. So as one more
candidate for the value it would add nothing a reader could see.

**The owner's rulings,** put to him with those numbers:

| Question | Ruling | Decision |
|---|---|---|
| How is it added? | A model of `forecast()` that also brings its own result, "how far" | D103 |
| More than one step asked for? | It still runs; how far is of the next row only | D103 |
| Preselected? | No: it predicts one row, the other families many. A model to name | D103 |

**Settled by the lead, and agreed by the owner on 2026-12-28 (D107):** what PredAlpha
is handed and how it stands among the other models (D104); what is measured of the
size (D105); the judge (D106).

**What was built.**

- `mlprofessor/moves.py`: one walk of PredAlpha through a series, its value further
  ahead, the five simple guesses of size, and the record and lines of how far.
- `forecast()` takes `predalpha` in `models`; `profile()` refuses it. Each series'
  record holds `how_far`; `how_far.csv` is written where it was measured;
  `ForecastResult.how_far`; two lines of the console summary.
- The judge: four made series, four runs, five checks, nine broken copies (P25 to
  P33), fifteen smaller faults (Q36 to Q50), four bands over 30 seeds
  (`docs/measurements/CP16/bands.txt`).
- `tests/test_forecast_moves.py` and `tests/test_readme_pass14.py`; one older test
  loosened (D59): the keys of a series' record.
- `examples/share_price.csv`, a made-up price, and the README's section on it.
- The package is 0.1.0a6 and depends on `predalpha>=0.3.0,<0.4`.

**Proven in the session,** on a two-core Linux machine with the pinned libraries:
the judge passes (22 checks); each of the nine new pairs fails on the broken copy of
its mode (`docs/measurements/CP16/reports/pairs.txt`); the tests of the pass fail
none on the package and at least one on each of the twenty-four new faults
(`docs/measurements/CP16/reports/mini_mutation.txt`); every forecast test passes.
**On GitHub's runners (2026-12-29, D107):** every long proof passed on the commit
as merged, the judge's whole self-test and all 83 faults of
`verify/forecast_mutations.py` among them
(`docs/measurements/CP16/reports/long_proofs_github.txt`).

**Not done here:** the API, the site and the MCP, which install the package from
PyPI and so follow its release.
