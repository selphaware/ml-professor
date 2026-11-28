# Phase 0: turning points, Fear and Greed (tables E and F)

Fear and Greed fetched on 2026-11-28 at 13:30:45 UTC. Every number below was
measured on `data/raw/` as it stands after that fetch (section 8 says how),
unless it says otherwise. ML Professor was not run.

## Decisions I need from you

Each is explained in the section named.

1. **The Fear and Greed response holds one value after 2026-11-27**
   (section 3). The API has no parameter that ends the history at a date:
   its answer always runs to its newest value, which at fetch time was
   dated 2026-11-28 (value 10). So "save the response as received" and
   "through 2026-11-27 and no later" cannot both hold.
   - **What I did:** I saved the response as received, since no request
     could avoid that value, and listed it in the manifest entry
     (`days_after_last_day`). Nothing has read it. This keeps a value the
     prompt says not to fetch, so it is your call.
   - **Recommended:** keep the file as received, and have the build read
     only values dated on or before the manifest's last day, 2026-11-27.
     Under the lag rule the last row, 2026-11-27, uses the value of
     2026-11-26 anyway.
   - Otherwise the file can be deleted. A later fetch would hold later days
     still.
2. **alternative.me's Extreme Fear band is 0 to 25, not "24 or below"**
   (section 4.3). The source labels every one of its 61 values of 25
   "Extreme Fear", in every year from 2018 to 2026, and every value of 26
   "Fear". `fng_fear_days_30` is defined as "24 or below, which is
   alternative.me's Extreme Fear band", so one of the two halves is wrong.
   Which is meant? The two counts differ on 789 of table F's 2,546 rows, by
   up to 7.
3. **The index has no value for 2024-10-26**, an isolated missing day
   inside table F's rows (section 4.2).
   - Under the missing-data rules, table F would have 11 blank cells on 8
     rows, 2024-10-27 to 2024-11-03, where table B has none. That is
     allowed for an isolated gap and needs no stop, but please confirm.
   - Also: should `fng_fear_days_30` count "the last 30 values", reaching
     back past the missing day, or the values in the 30 days ending t−1?
     I propose the second (section 7, point 4).
4. **The 2015 Bitstamp gap blanks 136 cells of E's new columns on 30 rows**,
   2015-01-06 to 2015-02-04 (section 6.2). It is a longer gap after table
   E's first row, so the rules say to stop for you. Every one of these rows
   already has blank cells in table A. I recommend keeping them, as rulings
   11 and 23 did.
5. **Coin Metrics recomputed the whole exchange-flow history in April 2026**
   (section 2.2). That is stronger than "values may have been revised":
   - every value of FlowInExNtv, FlowOutExNtv and SplyExNtv dated up to
     2026-04-09 carries a stamp between 2026-04-01 and 2026-04-20, and all
     5,697 of each are marked `flash`;
   - only from 2026-04-10 does each day's value carry a stamp from the next
     day.

   So on 1,043 of table E's 1,274 latest-25% rows, and 406 of table F's
   637, the four flow columns hold values computed in April 2026, not values
   known on the day. The feature set is fixed, so I would build them as
   specified and say this in the catalogue. Please confirm, or rule
   otherwise.
6. **How the new Coin Metrics windows are taken** (section 7, point 6).
   - Ruling 15 computes the existing columns on the as-of series of rows,
     while `puell` is defined over "the 365 days ending with the as-of day",
     which are Coin Metrics days.
   - The two readings differ only on windows that hold one of the eight
     rows whose as-of day is not t−1. There, a 7-day sum over as-of rows
     counts one Coin Metrics day twice and leaves another out, and
     `exnet_7` moves by up to 0.69 of its standard deviation.
   - I recommend the Coin Metrics days, ending with the as-of day, for all
     seven new Coin Metrics columns.
7. **`puell` is built on Coin Metrics' price** (section 2.1).
   - IssTotUSD equals IssTotNtv × PriceUSD to within 2.2e-5 on every day,
     and the rules say PriceUSD is "used for the cross-check only, never as
     a feature".
   - `mvrv` (ruling 14) already set the precedent of a price-based Coin
     Metrics metric.
   - I would build `puell` as specified, one day late like every Coin
     Metrics value, and say so in the catalogue.
8. **Readings for Phase 1** (section 7, points 7 to 10): streaks and day
   counts across a missing day, the layout of `tp_daily.csv` and where the
   four targets go, three readings of the backtest, and ruling numbers.

The first rows are the expected ones: **table E starts on 2012-12-17 and
table F on 2019-12-09** (section 6). Every file recorded in step 1 is
unchanged, and every raw file outside `data/raw/fng/` still matches its
manifest entry (section 1).
## 1. Files as found (SHA-256, recorded 2026-11-28 13:24:25 UTC)

Recorded before any script was written or changed. This table went into
this report then, before anything else, and is as recorded.

| File | Bytes | Last written (UTC) | SHA-256 |
|---|---|---|---|
| `data/built/btc_daily_full.csv` | 11,147,236 | 2026-11-28 13:04:14 | `c2f44ab747f6e403c0a802c44ac677bb23a5080bbc62be604b0741e3b1abc72e` |
| `data/built/build_info.json` | 7,855 | 2026-11-28 13:04:17 | `fecb623d730ffabf641212ad57984e70cce4835b3e1be3edce632f6bdfd4d72a` |
| `data/built/build_info_cd.json` | 6,489 | 2026-11-28 13:04:17 | `3773cb7efd21661a4be3aa8deb72126b70d45104a8b856afc84d5bc9cd14e7da` |
| `data/built/fx_daily.csv` | 4,737,721 | 2026-11-28 13:04:14 | `95fca2cada1bc828daca45dd5bcb148e1300de9ea92f336e18d78d037a9b7b28` |
| `data/profiler/a_down_7d.csv` | 9,679,477 | 2026-11-28 13:04:15 | `f962cdfc2063d1e1a12ee45b5c44a8cfe9f32a9390722e1e61b885e6a0483383` |
| `data/profiler/a_short_down_7d.csv` | 4,862,585 | 2026-11-28 11:50:56 | `7d8d34e00a2f8db4b8a1122e71756c04d27e8017a8e2af39a5fd5ab4b00bfa60` |
| `data/profiler/a_short_up_7d.csv` | 4,862,583 | 2026-11-28 11:50:55 | `d067c2285c422f291a6b34a7b59b4474b914c89b12662c79c1a972c26dee7aae` |
| `data/profiler/a_up_7d.csv` | 9,679,475 | 2026-11-28 13:04:15 | `64b652325c3c50c75223d53b89f2863b03db3e892c74e1f8f2d5dc9c6875903a` |
| `data/profiler/b_down_7d.csv` | 5,853,303 | 2026-11-28 13:04:15 | `b3016a45489c765f96d0202c91a97c70c84364b5ffa3dd225d797edfe424a555` |
| `data/profiler/b_up_7d.csv` | 5,853,301 | 2026-11-28 13:04:15 | `8c76019717bcd3ba9e585d203ed4b5056610548673bfbabb5d6e289e1c5f9d21` |
| `data/profiler/c_down_7d.csv` | 14,305,118 | 2026-11-28 13:04:16 | `4e2552a51b44277797a7e3de0824d0764f4dfcd547d3f5d09f27d80502159aa0` |
| `data/profiler/c_up_7d.csv` | 14,305,116 | 2026-11-28 13:04:16 | `3730bad52f2cca0a04b93644d6ec34f208b7e0dcb8e5def7a62234038e1b0ef2` |
| `data/profiler/d_down_7d.csv` | 8,165,587 | 2026-11-28 13:04:17 | `29974a3b2056163988855299ed6baf98edf95cadfb8f16f9d63b814a4d42c7fb` |
| `data/profiler/d_up_7d.csv` | 8,165,585 | 2026-11-28 13:04:17 | `840cdc27e16c9d1c89c0ad2e6fd47b1cfc07befc91591fa96afc6948f1bb80e8` |

`data/raw/manifest.json` as found: 115,190 bytes, SHA-256
`9835f046397bcc1540451d3447dc932be5c46752d1fdb2c04596c8ab49a500b7`. It
re-serialises to its own bytes as `json.dumps(indent=2, sort_keys=True)`
plus a newline.
Measured afterwards:
- **After the fetch and every measurement**, these are still the only 14
  files in `data/built/` and `data/profiler/`, and every hash is unchanged.
- The A and B hashes are those recorded in `reports/fx_sources.md`,
  section 1.
- **The other raw files are untouched.** Before the fetch, all 202 file
  entries of the manifest (Bitstamp, Coin Metrics, Binance, ECB) matched
  their files, with no file unlisted. After it, they still do.
## 2. The six Coin Metrics metrics

### 2.1 In the raw files

All six are in the two series files fetched on 2026-11-28. Each is one page
of 6,538 days, 2009-01-03 to 2026-11-27. None is missing, so there is no
stop.

| Metric | File | First date | Days with a value | Missing days inside its history | Zero or less |
|---|---|---|---|---|---|
| IssTotUSD | `series_g01_p01.json` | 2010-07-18 | 5,977 | 0 | 0 |
| HashRate | `series_g01_p01.json` | 2009-01-09 | 6,532 | 0 | 0 |
| FlowInExNtv | `series_g01_p01.json` | 2011-04-24 | 5,697 | 0 | 13, 2011-04-25..05-07 |
| FlowOutExNtv | `series_g01_p01.json` | 2011-04-24 | 5,697 | 0 | 18, 2011-04-24..05-12 |
| SplyExNtv | `series_g02_p01.json` | 2011-04-24 | 5,697 | 0 | 0 |
| AssetEODCompletionTime | `series_g01_p01.json` | 2009-01-03 | 6,538 | 0 | none |

- **Zero flows.** The flows of zero all fall in April and May 2011, outside
  every window of tables E and F. "A Coin Metrics value of zero or less is
  a missing day" (`README.md`, "Decided during Phase 1") was written for
  metrics whose logarithm is taken, and a flow of zero is a real value. I
  propose that the rule applies to SplyExNtv, IssTotUSD and HashRate, and
  not to the flows. Either way, no row of the tables is touched.
- **IssTotUSD is issuance valued at Coin Metrics' price.** IssTotUSD /
  (IssTotNtv × PriceUSD) lies between 0.999978 and 1.000018 on every day
  with a value (decision 7).

### 2.2 The exchange flows: status and stamps

Each of FlowInExNtv, FlowOutExNtv and SplyExNtv comes with a `-status` and a
`-status-time` field. IssTotUSD and HashRate have neither.

- **Status.** All 5,697 values of each are `flash`, in every year from 2011
  to 2026. No value is marked otherwise. The prompt calls these
  provisional, and the source gives no other status.
- **Stamps up to 2026-04-09.** Every value dated 2011-04-24 to 2026-04-09
  carries a status time between 2026-04-01 and 2026-04-20. The busiest days
  are 2026-04-02 (993 values of each metric) and 2026-04-03 (711), and the
  rest are spread across the following days. The stamp is 2,560 to 131,000
  hours after the end of the day it describes.
- **Stamps from 2026-04-10.** On those 232 days, each value is stamped 1.1
  to 23.6 hours after the end of its day (median 2.2 hours).
  - 231 were stamped before that day's AssetEODCompletionTime (median 0.9
    hours before).
  - The other, 2026-04-10, was stamped at 21:46 UTC on 2026-04-11, 18.5
    hours after its completion time (03:16 UTC). That is still before the
    close of row 2026-04-11 (00:00 UTC on 2026-04-12), the first row that
    uses it under ruling 15.
  - So no value stamped day by day is used before its stamp.
- **What this means.** The stamp is the time of the value's last status,
  not of its first release. A value released on the day and recomputed in
  April 2026 looks the same as one first released in April.
  - As I understand it, which the source does not state, exchange flows
    depend on which addresses Coin Metrics attributes to exchanges, and
    that list grows with hindsight. A history recomputed in April 2026 can
    carry that hindsight into every earlier row.
  - Check 2 cannot see this, as it cannot see Coin Metrics' other
    revisions (ruling 15).
- **Exposure.** These rows use flow values from the April 2026 recomputation
  (their as-of day is before 2026-04-10):
  - 1,043 of table E's latest 25% of rows (2023-06-03..2026-11-27, 1,274
    rows);
  - 406 of table F's latest 25% (2025-03-01..2026-11-27, 637 rows).

## 3. Fetching and storage

`scripts/fetch_fng.py` is the only new code that touches the network. It
makes one request, with no key:

| Request | URL with every parameter | File | Records | Bytes | Fetched (UTC) | SHA-256 |
|---|---|---|---|---|---|---|
| full history | `https://api.alternative.me/fng/?limit=0&format=json` | `fng/fng_all.json` | 3,219 | 303,672 | 2026-11-28 13:30:45 | `f40a47ca7fb9e366499c6d28e2d01e6d26cd2e1065eededfc14e5eb08394d30e` |

- **The starting point answers as described.** It answered HTTP 200 with
  `{"name": "Fear and Greed Index", "data": [...], "metadata": {"error":
  null}}`.
  - `limit=0` gave the whole history, newest first.
  - Each record holds `value` (a whole number, as text),
    `value_classification` and `timestamp` (Unix seconds, as text). The
    newest also holds `time_until_update`.
- **Storage.** The response body is saved byte for byte, in one file.
- **Headers.** The answer carried only `Date` (Sat, 28 Nov 2026 13:30:46
  GMT), `Content-Type` and `Content-Length`. It had no `Last-Modified`,
  `ETag` or caching header.
- **The manifest.**
  - The new `fng` entry follows the others: `script`, `run_started_utc`,
    `last_complete_day` (2026-11-27, taken from the Bitstamp entry) and
    `storage`.
  - Its file record holds `file`, `url`, `fetched_utc`, `http_status`,
    `bytes`, `rows`, `sha256`, `first` and `last`. It also holds
    `days_after_last_day` (the one value dated 2026-11-28),
    `newest_record` and `response_headers`.
  - The other four entries are unchanged: without the new entry, the
    manifest re-serialises byte for byte to the file as found (115,190
    bytes, the SHA-256 of section 1). It is now 116,480 bytes.
- **What the script refuses.**
  - It stops if the last day has not ended, or if a record is malformed or
    dated in the future, and then it writes nothing.
  - It does not refuse values dated after the last day, since no request
    can avoid them; it lists them instead (decision 1).

## 4. The Fear and Greed index, measured

### 4.1 Dates and values

| | |
|---|---|
| First date | 2018-02-01 (value 30, Fear) |
| Last date | 2026-11-28 (value 10, Extreme Fear), the value after the last day |
| Last date within the tables | 2026-11-27 (value 12, Extreme Fear) |
| Values | 3,219; 3,218 through 2026-11-27 |
| Dates with two values | none: 3,219 distinct dates |
| Values by year | 2018: 331; 2019: 365; 2020: 366; 2021 to 2023: 365 each; 2024: 365 of 366 days; 2025: 365; 2026: 332 through 11-28 |
| Range | 5 to 95 |

### 4.2 Missing calendar days

From 2018-02-01 to 2026-11-27 there are 3,222 days, and 3,218 have a value.
**Four are missing:**

- **2018-04-14, 2018-04-15 and 2018-04-16**: three in a row, a longer gap.
  It lies before every window of table F's rows. The longest window,
  `fng_z_90` with its one-day lag, reaches back only to 2019-09-09.
- **2024-10-26**, a Saturday: isolated. Under the lag rule, row 2024-10-27
  would use it. In the model of section 6, these cells are blank:
  - `fng`: 2024-10-27;
  - `fng_z_90`: 2024-10-27, which lacks its own value;
  - `fng_chg_7`: 2024-10-27 and 2024-11-03, where one end of the change is
    missing;
  - `fng_mean_7`: 2024-10-27..11-02, since it needs 7 of 7;
  - `fng_fear_days_30` keeps its value, since 29 of 30 meets the 90% rule.

  That is 11 cells on 8 rows (decision 3).

### 4.3 Timestamps and classifications

- **Every timestamp is 00:00:00 UTC**, 3,219 of 3,219. A value's date is its
  timestamp's UTC date.
- **The bands, as the source labels them.** In every year each value falls
  in exactly one band, and no two bands overlap:

  | Label | Values | Count |
  |---|---|---|
  | Extreme Fear | 5 to 25 | 756 |
  | Fear | 26 to 46 | 921 |
  | Neutral | 47 to 54 | 411 |
  | Greed | 55 to 75 | 849 |
  | Extreme Greed | 76 to 95 | 282 |

- All 72 values of 24 and all 61 values of 25 (2018 to 2026) are Extreme
  Fear, and all 63 values of 26 are Fear. **So the Extreme Fear band is 0 to
  25** (decision 2).
### 4.4 When a value is published, and whether it can change

What the source shows:
- **The update time.** Only the newest record carries `time_until_update`.
  - At 13:30:46 UTC (the response's `Date`) it was 37,754 seconds, which
    ends at 00:00:00 UTC on 2026-11-29. That record's own timestamp is
    00:00:00 UTC on 2026-11-28.
  - So the index is updated once a day at 00:00 UTC, and a value stamped D
    is the newest from that update until 00:00 UTC on D+1.
- **Availability.** The value stamped 2026-11-28 was served at 13:30 UTC
  that day, 13.5 hours after its timestamp. That is the only direct
  observation: the source keeps no publication time for earlier values.
- **What a value describes.** The API does not say which interval a value
  describes. Since it appears at 00:00 UTC on D, it can only reflect data
  up to then, that is, day D−1 and before.
- **Past values.** The answer has no update time per value, no revision
  mark, and no `Last-Modified` or `ETag`.
  - One fetch cannot show whether a past value was ever changed, and no
    check here can see it.
  - Only a second fetch on a later day, compared value by value with this
    one, would show changes made between the two.

**The default rule is supported, and the evidence does not call for a
longer lag.** Under it, row t takes the value stamped t−1.
- That value becomes the newest at about 00:00 UTC on t−1, and is replaced
  at 00:00 UTC on t, 24 hours before row t's close. Even if the newest
  value could change during its own day, it is fixed a day before it is
  used.
- A longer lag would not help with revisions made later still.
- A zero lag (row t takes the value stamped t) would be known at t's close
  only if the newest value never changes during its day, and one fetch
  cannot show that. I recommend the default.
- **Its cost.** Under the default, the `fng` of row t reflects data up to
  about 00:00 UTC on t−1, so it is about two days old at t's close.

## 5. The four new targets

Computed from the raw Bitstamp closes as Phase 1 defines them, with
zero-volume days missing (ruling 10).
- `top_h` is 1 when C_t is strictly above every close of t+1..t+h.
- `bottom_h` is 1 when C_t is strictly below every close of t+1..t+h.
- Each is blank when C_t or any of those closes is missing.

### 5.1 Table A's rows (2012-12-17..2026-11-27, 5,094 rows)

| Year | Rows with a 7-day target | `top_7d` = 1 | `bottom_7d` = 1 | Rows with a 30-day target | `top_30d` = 1 | `bottom_30d` = 1 |
|---|---|---|---|---|---|---|
| 2012 | 15 | 20.0% | 13.3% | 15 | 0.0% | 0.0% |
| 2013 | 365 | 11.8% | 43.8% | 365 | 7.4% | 31.8% |
| 2014 | 363 | 31.4% | 17.4% | 340 | 20.9% | 6.2% |
| 2015 | 357 | 18.2% | 26.3% | 357 | 10.1% | 19.3% |
| 2016 | 366 | 17.2% | 33.6% | 366 | 8.2% | 23.8% |
| 2017 | 365 | 11.8% | 35.3% | 365 | 3.0% | 27.4% |
| 2018 | 365 | 25.8% | 17.8% | 365 | 17.3% | 4.9% |
| 2019 | 365 | 20.5% | 23.8% | 365 | 11.2% | 13.2% |
| 2020 | 366 | 11.2% | 31.1% | 366 | 4.9% | 24.3% |
| 2021 | 365 | 18.1% | 20.3% | 365 | 9.3% | 11.5% |
| 2022 | 365 | 24.4% | 16.4% | 365 | 11.8% | 6.8% |
| 2023 | 365 | 17.0% | 24.1% | 365 | 5.5% | 15.1% |
| 2024 | 366 | 17.2% | 26.2% | 366 | 6.0% | 14.5% |
| 2025 | 365 | 20.3% | 20.5% | 365 | 8.5% | 8.5% |
| 2026 | 324 | 24.4% | 16.0% | 301 | 12.0% | 9.0% |
| all | 5,077 | 19.2% | 25.3% | 5,031 | 9.6% | 15.5% |

- **Blank rows.**
  - The 7-day targets are blank on 17 rows: 2014-12-30..2015-01-08 (10),
    where C_t or a close of the next seven days is missing, and the last
    seven, 2026-11-21..27.
  - The 30-day targets are blank on 63 rows: 2014-12-07..2015-01-08 (33)
    and the last 30, 2026-10-29..11-27.
  - They are blank nowhere else. They need no σ30, so they have values on
    2015-01-09..02-04, where `up_7d` and `down_7d` are blank.
- **No row has `top_h` and `bottom_h` both 1.** By definition they cannot
  be.
- **`bottom` is more common than `top`** (25.3% against 19.2% at 7 days),
  because the price rose over these years. The years swing with the market:
  2014, 2018 and 2022 fell; 2013, 2017 and 2020 rallied.
- **The first 75% and the last 25% of the table's rows**
  (2012-12-17..2023-06-02 and 2023-06-03..2026-11-27):

  | Target | First 75% | Last 25% |
  |---|---|---|
  | `top_7d` | 19.1% | 19.6% |
  | `bottom_7d` | 26.5% | 21.6% |
  | `top_30d` | 10.0% | 8.4% |
  | `bottom_30d` | 16.8% | 11.7% |

### 5.2 Table B's rows (2019-12-09..2026-11-27, 2,546 rows)

Table B's rows are table A's from 2019-12-09, so its years from 2020 on are
those above.

| Year | Rows with a 7-day target | `top_7d` = 1 | `bottom_7d` = 1 | Rows with a 30-day target | `top_30d` = 1 | `bottom_30d` = 1 |
|---|---|---|---|---|---|---|
| 2019 | 23 | 13.0% | 8.7% | 23 | 0.0% | 4.3% |
| 2020 to 2026 | as in table A | | | | | |
| all | 2,539 | 18.8% | 22.1% | 2,516 | 8.1% | 12.8% |

- The targets are blank only on the last 7 rows (7-day) or the last 30
  (30-day).
- **The first 75% and the last 25% of B's rows** (2019-12-09..2025-02-28
  and 2025-03-01..2026-11-27):

  | Target | First 75% | Last 25% |
  |---|---|---|
  | `top_7d` | 17.6% | 22.4% |
  | `bottom_7d` | 23.2% | 18.7% |
  | `top_30d` | 7.6% | 9.7% |
  | `bottom_30d` | 14.0% | 9.1% |

## 6. The first rows of tables E and F (rule 8)

**How this was measured.** I modelled the 23 columns as Phase 1 defines
them, with my readings of section 7, points 4, 6 and 7. The model runs on
the build's own calendar, loaders and availability rules: `build_dataset.py`
and `features.py` were imported, and `build()` was run in memory, which
writes nothing.
- Coin Metrics goes through ruling 15's as-of series, whose as-of day
  equalled the build's `cm_day` on every row.
- Fear and Greed is used one day late.
- This is a model of when each column has a value, with the values
  computed. It is not the build.

### 6.1 First values and first rows

| Column | First value | Column | First value |
|---|---|---|---|
| `dd_30_sig`, `up_30_sig` | 2012-01-08 | `exnet_7` | 2011-05-01 |
| `dd_90_sig`, `up_90_sig` | 2012-01-21 | `exnet_30` | 2011-05-24 |
| `days_since_high_30`, `days_since_low_30` | 2011-10-12 | `exsply_g30` | 2011-05-25 |
| `down_streak` | 2011-08-19 | `exsply_z365` | 2012-04-23 |
| `up_streak` | 2011-08-21 | `fund_neg_days_30` | 2019-10-10 |
| `puell` | 2011-07-18 | `fund_neg_streak` | 2019-09-11 |
| `hash_ribbon` | 2009-03-10 | `fund_neg_sum_14` | 2019-09-24 |
| `hash_ribbon_days` | 2009-03-11 | `fng` | 2018-02-02 |
| | | `fng_mean_7` | 2018-02-08 |
| | | `fng_chg_7` | 2018-02-09 |
| | | `fng_z_90` | 2018-05-02 |
| | | `fng_fear_days_30` | 2018-03-03 |

- **Table E: 2012-12-17 to 2026-11-27, 5,094 rows, 114 columns.**
  - The 15 columns all have values from 2012-04-23 (`exsply_z365` is the
    last), and none is blank from then until the 2015 gap.
  - Rule 8 alone gives E the same day as A, 2012-12-01. Ruling 12 moved A
    to 2012-12-17 so that no blank cell comes from the 2011 days, and the
    same reason holds for E.
  - On 2012-12-17 every one of E's 114 columns has a value. This is the
    expected answer.
- **Table F: 2019-12-09 to 2026-11-27, 2,546 rows, 142 columns.**
  - The 8 columns all have values from 2019-10-10 (`fund_neg_days_30` is
    the last).
  - Rule 8 gives 2019-12-09, table B's own first row, with every one of
    F's 142 columns present. This is the expected answer.
### 6.2 Blank cells after the first rows

**Table E: 136 cells of the 15 columns, on 30 rows, all in the 2015
Bitstamp gap:**

| Column | Blank on |
|---|---|
| `dd_30_sig`, `dd_90_sig`, `up_30_sig`, `up_90_sig` | 2015-01-06..02-04 (30 each), where C_t or σ30_t is missing |
| `days_since_high_30`, `days_since_low_30` | 2015-01-06..01-08 (3 each) |
| `down_streak` | 2015-01-06..01-11 (6) |
| `up_streak` | 2015-01-06..01-09 (4) |

- These 30 rows are among the 49 rows on which table A already has blank
  cells.
- 2015-01-08 is inside a longer gap, so the rules say to stop for you
  (decision 4).

**Table F: 11 cells of the Fear and Greed columns, on 8 rows**, from the
missing value of 2024-10-26 (section 4.2, decision 3). None comes from the
15 columns or the funding columns.

### 6.3 A preview of the level screen (check 7)

The screen was run on the model's values over table A's rows. The earliest
75% is 2012-12-17..2023-06-02 and the latest 25% is 2023-06-03..2026-11-27,
1,274 rows. The funding and Fear and Greed columns have early values only
from 2019 and 2018.

- **No new column is above 10%.**
- The highest are:
  - `fund_neg_days_30` at 1.7%: 22 late values above the early maximum of
    19, up to 23;
  - `dd_30_sig` at 0.8%: 10 late values below the early minimum of −2.35,
    down to −2.83;
  - `exsply_z365` and `fund_neg_streak` at 0.2%, and `fng_z_90` at 0.1%.
  - Every other column is at 0.0%, under either Extreme Fear threshold.
- **The flow columns' late values lie in a much narrower band than their
  early ones.** For `exnet_7`, the early range is −0.176 to 0.272 and the
  late one −0.027 to 0.019. In 2011 to 2013 exchanges held far less BTC,
  so the same flows were larger shares of it. The screen does not count
  this, but the models will see it.

## 7. What I think is wrong or open in the prompt

1. **"Fetch through 2026-11-27 and no later" cannot be met by a response
   saved as received** (decision 1, section 3).
2. **The Extreme Fear band is 0 to 25** (decision 2, section 4.3).
3. **The 2024-10-26 gap** gives table F blank cells (decision 3).
4. **`fng_fear_days_30` across a missing day.** "The last 30 values" can
   be read two ways.
   - Proposed: count the values at or below the threshold among the lagged
     values of rows t−29..t (that is, the index's days t−30..t−1). Like
     every window, it needs 27 of 30, and the count is not scaled. On
     2024-10-27..11-25 it then counts 29 values.
   - The alternatives are:
     - to scale the count to 30, as `fund_7` and `fund_30` are scaled,
       which gives counts that are not whole numbers;
     - to reach back to the 30th value before, which makes the window
       31 days long.
   - `fund_neg_days_30` has no missing day in table F's rows.
5. **The exchange flows were recomputed in April 2026** (decision 5,
   section 2.2).
6. **Where the new Coin Metrics windows are taken.** On row t, the as-of
   day D is usually t−1 (ruling 15). There are two readings:
   - **(a) The as-of series of rows**, as ruling 15 computes the existing
     `_g7`, `_g30`, `_z365` and `mvrv` columns: a window of n days is the
     as-of values of rows t−n+1..t.
   - **(b) The Coin Metrics days**: a window of n days is the days
     D−n+1..D, computed on Coin Metrics' own days and then carried to row
     t, as the FX columns are computed on fixing dates. This is what
     `puell`'s wording says ("the 365 days ending with the as-of day").

   The readings differ only on windows that hold one of the eight rows
   whose as-of day is not t−1 (2021-02-25, 2024-08-15..18, 2025-05-02..04).
   On those rows (a) repeats a Coin Metrics day and then skips one. In the
   model:
   - `puell` differs on 992 rows, by at most 0.0038;
   - `exnet_7` on 26 rows, by up to 0.0162, which is 0.69 of its standard
     deviation;
   - `exnet_30` on 95 rows, by up to 0.0162 (0.28 of its standard
     deviation).

   I recommend (b) for all seven new Coin Metrics columns, because a sum of
   flows should count each day once. The 14 existing Coin Metrics columns
   cannot change, and they stay as built. Check 2 would then also test that
   the days before D were known at the cut.
7. **Streaks and day counts across a missing day.** Proposed readings:
   - **`down_streak` and `up_streak`:**
     - blank when day t's return is missing;
     - 0 when day t's return is not negative (for `up_streak`, not
       positive);
     - otherwise the length of the run, but blank if the run reaches a day
       with no return, since its length is then unknown.

     In the model this blanks 2015-01-06..11 and 2015-01-06..09 (section
     6.2). `fund_neg_streak` follows the same rule, and has no missing day
     in table F's rows.
   - **`days_since_high_30` and `days_since_low_30`:** taken over the 30
     days ending t, with 27 needed and C_t present. On ties the latest day
     counts, as for `days_since_ath`.
   - **`hash_ribbon_days`:** a change of sign happens on row t when the
     sign of `hash_ribbon` differs from row t−1's, and the count is 0 on
     that row. `hash_ribbon` is never exactly 0. The column is blank
     before the first change.
   - **`dd_*_sig` and `up_*_sig`:** each needs C_t, its window under the
     90% rule, and σ30_t (`vol_cc_30`).
   - **Zero values** of Coin Metrics count as missing only for the metrics
     whose logarithm is taken (section 2.1).
8. **`tp_daily.csv` and where the four targets go.** The prompt puts the
   targets in the profiler files only, and `btc_daily_full.csv` cannot take
   them. Proposed layout of `tp_daily.csv`, on table A's rows:
   - `date`;
   - `fng_day`, the Fear and Greed date the row used, as `cm_day` and
     `fx_day` do for their sources;
   - the 15 columns;
   - the 8 columns, blank before their windows lie inside the history of
     funding and of the index, as the Binance columns are in
     `btc_daily_full.csv`;
   - `top_7d`, `bottom_7d`, `top_30d` and `bottom_30d`.

   `build_info_ef.json` would hold E's and F's rows, blank cells and first
   rows, the Fear and Greed file read and the values dropped after the last
   day, and the target shares. Check 2 would cut the Fear and Greed file to
   the values dated on or before t−1, written back in the same JSON layout.
9. **Three readings of the backtest.**
   - **(a) "Then carry on from day t+h".** I read this as: day t+h may
     itself start the next round trip. On a day when the `top` model fires
     at the buy-back close, the run then buys back and sells again at the
     same close, paying 2f for no change in what it holds. The other
     reading is that the next sale comes no earlier than t+h+1. Which is
     meant? The random draws' "without overlap" follows the same answer.
   - **(b) S2.** After a buy-back on day u, the run carries on from day u,
     by the same reading.
   - **(c) The random reference may have no room for S2.**
     - Under S1's holding rule, round trips of h days without overlap fit
       only about D/h times into D holdout days. Table E's 30-day holdout
       holds about 1,250 days, so about 40 trips fit.
     - S2's trips can be shorter, so S2 can make more round trips than any
       draw can place.
     - Proposed: report that the reference cannot be drawn in that case.
   - **The percentile.** I propose the share of draws that end with less
     BTC, plus half of those that end with the same.
   - **What the runs provide.** Checked on `runs/a_up_7d`: `profile.json`
     has `validation.train_end`, and `predictions.csv` has `row`, `y_true`
     and `y_pred`. `row` is the 0-based row of the profiler file (row 3823
     is 2023-06-06, the holdout's first day), and `y_pred` is the
     probability of class 1. So the backtest's inputs exist as the prompt
     assumes.
10. **Ruling numbers.** `README.md` ends at ruling 34, so this prompt's
    rules would be 35 onwards. If you answer this report with numbered
    rulings, as for the two earlier Phase 0 reports, they and the prompt's
    rules need one sequence. Please say which comes first: in the FX
    session, the Phase 0 rulings did.

## 8. Files written in Phase 0, and how I worked

- **`reports/tp_sources.md`**, this report. Section 1 was written first, at
  13:25 UTC, before any script. The rest was assembled in a staging file
  beside it, which became this file.
- **`scripts/fetch_fng.py`**, the only code here that uses the network. It
  ran once, at 13:30:45 UTC.
- **`data/raw/fng/fng_all.json`**: one file, 303,672 bytes.
- **`data/raw/manifest.json`**: the `fng` entry was added, and every other
  entry is unchanged (section 3).
- **A temporary file** of the model's values,
  `data/scratch/tp_phase0_model.pkl`, was written during the measurements
  and deleted afterwards.
- **Nothing else.**
  - The measurements were run as code piped to the interpreter, as in the
    FX Phase 0, so no inspection script was written ("write nothing
    else").
  - To make them repeatable, I would save that code in Phase 1 as
    `scripts/inspect_tp.py`, reading only like `inspect_ecb.py`, if you
    want it.
  - Not run: the other fetch scripts, `build_dataset.py` or
    `check_dataset.py` as processes, and ML Professor. No file of
    `data/raw/` outside `fng/` changed.
- Every file was written through PowerShell, and only under
  `experiments/crypto`. Nothing was blocked by the guard or a hook.

To repeat the fetch, run from `E:\CODE\ml-professor`. It would replace the
file with a newer answer.

```powershell
E:\CODE\ml-professor\mlprof_env\Scripts\python.exe experiments\crypto\scripts\fetch_fng.py
```