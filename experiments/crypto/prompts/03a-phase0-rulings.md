# Turning-points Phase 0 rulings, 2026-11-28

These answer `experiments\crypto\reports\tp_sources.md`. Record them in
`README.md` as rulings 35 to 47, with the reason given for each, and record
the rules of `03-turning-points.md` itself as rulings 48 onwards. Then carry
out Phase 1 of `03-turning-points.md` with these rulings.

35. **The Fear and Greed file stays as received.** The build reads only
    values dated on or before 2026-11-27, the manifest's last day. The value
    dated 2026-11-28 is never read, and `build_info_ef.json` records that it
    was dropped.
36. **The Extreme Fear band is the source's own: 25 or below.** The source
    labels every value of 25 "Extreme Fear", so "24 or below" in the prompt
    was wrong. `fng_fear_days_30` counts values of 25 or below.
37. **The missing Fear and Greed day, 2024-10-26, is an isolated gap.** Its
    blank cells are allowed. `fng_fear_days_30` counts the values in the 30
    calendar days ending t−1 and needs 27 of them. It does not reach back
    past the gap.
38. **The 2015 Bitstamp gap's blank cells in E's new columns are kept**, as
    rulings 11 and 23 kept them.
39. **The four exchange-flow columns are not built:** `exnet_7`,
    `exnet_30`, `exsply_g30` and `exsply_z365`.
    - Every flow value dated before 2026-04-10 was computed in April 2026.
      Taken strictly under the as-of rule, with each value known only from
      its own stamp, those columns would not exist before April 2026.
    - Built from today's file, they would carry what Coin Metrics knew in
      2026. That includes exchange addresses identified after the fact,
      which no row could have known.
    - So they fail the point-in-time rule, and no check could detect it.
      Name them in the catalogue as considered and dropped, with this
      reason.
    - Table E has A's 99 columns plus 11, making 110. Table F has B's 119
      plus the 11 plus the 8, making 138. Check 3 compares the 11 shared
      columns.
    - If HashRate, IssTotNtv or any other Coin Metrics metric used here
      shows the same pattern of late stamps, report it and stop.
40. **The new Coin Metrics columns count Coin Metrics days.** Each window
    ends with the as-of day, as section 7 point 6 recommends. The existing
    columns of ruling 15 do not change.
41. **`puell` is built from IssTotNtv × Bitstamp's close**, not from
    IssTotUSD. It is ln(IssTotNtv × C on the as-of day / the mean of
    IssTotNtv × C over the 365 Coin Metrics days ending that day), with C
    the Bitstamp close of each Coin Metrics day. That keeps Bitstamp as the
    price of record (rule 1) and Coin Metrics' price out of the new
    features. `mvrv` stays as built, because realised cap is not free and it
    cannot be rebuilt.
42. **The readings in section 7 point 7 are accepted as written.** They
    cover streaks across a missing day, `days_since_high_30` and
    `days_since_low_30`, `hash_ribbon_days`, the `dd` and `up` columns, and
    zero values.
43. **`tp_daily.csv` takes the layout in section 7 point 8**, without the
    four dropped columns: `date`, `fng_day`, the 11 columns, the 8 columns,
    then `top_7d`, `bottom_7d`, `top_30d` and `bottom_30d`.
    `build_info_ef.json` is as proposed.
44. **The backtest never sells on the close at which it buys back.** In S1,
    the next sale can come no earlier than day t+h+1; in S2, no earlier than
    the day after the buy-back. The random reference uses the same spacing.
45. **The random reference keeps the strategy's own trip lengths.**
    - Each draw places the strategy's actual round trips, with the same
      number and the same holding lengths, at start days drawn at random
      among the holdout days, without overlap and with the spacing of
      ruling 44.
    - For S1 every length is h. For S2 they are S2's own lengths, so S2
      always has a reference: its own trips fitted once already.
    - Draw by rejection. If a draw cannot be placed in 1,000 attempts, say
      so and give the reference as not drawn.
    - The percentile is the share of draws ending with less BTC, plus half
      the share ending with the same, as proposed.
46. **The Fear and Greed lag stays at one day,** as the publication times
    support. Note in the catalogue that a single fetch cannot show whether
    past values are ever revised.
47. **Numbering.** These rulings are 35 to 47. The rules of
    `03-turning-points.md` follow as 48 onwards.

Everything else in `03-turning-points.md` stands. When Phase 1 is done,
stop. Do not run ML Professor, and do not run the backtest on real runs.
