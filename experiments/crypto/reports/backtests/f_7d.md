# Backtest: table F, 7-day horizon

**Exploratory: thresholds fixed from training base rates, but these holdout days have been seen before.**

Holdout: 2025-02-24 to 2026-11-20, 635 days. Start: 1 BTC. Holding ends with 1.0 BTC.

| Model | Run | Training rows to | Base rate | Fires at m = 1.25 / 1.5 / 2.0 (threshold, days) |
|---|---|---|---|---|
| top | `f_top_7d` | 2025-02-16 (1897 rows) | 0.1755 | 1.25: 0.2194, 484; 1.50: 0.2633, 457; 2.00: 0.3511, 397 |
| bottom | `f_bottom_7d` | 2025-02-16 (1897 rows) | 0.2325 | 1.25: 0.2906, 54; 1.50: 0.3487, 34; 2.00: 0.4649, 14 |

Selling on the first holdout day and buying back on the last ends with: f = 0.0: 1.5567 BTC; f = 0.001: 1.5536 BTC; f = 0.002: 1.5505 BTC.

| Strategy | m | f | Round trips | Ended with more BTC | Cut at the last day | Final BTC | Random median BTC | Percentile among random |
|---|---|---|---|---|---|---|---|---|
| S1 | 1.25 | 0.0 | 74 | 43 (58%) | 0 | 1.5244 | 1.4507 | 59.3 |
| S1 | 1.25 | 0.001 | 74 | 41 (55%) | 0 | 1.3146 | 1.2510 | 59.3 |
| S1 | 1.25 | 0.002 | 74 | 36 (49%) | 0 | 1.1335 | 1.0787 | 59.3 |
| S2 | 1.25 | 0.0 | 82 | 49 (60%) | 0 | 1.5831 | 1.4042 | 70.9 |
| S2 | 1.25 | 0.001 | 82 | 45 (55%) | 0 | 1.3435 | 1.1917 | 70.9 |
| S2 | 1.25 | 0.002 | 82 | 42 (51%) | 0 | 1.1400 | 1.0112 | 70.9 |
| S1 | 1.5 | 0.0 | 74 | 42 (57%) | 0 | 1.4311 | 1.4507 | 46.4 |
| S1 | 1.5 | 0.001 | 74 | 40 (54%) | 0 | 1.2342 | 1.2510 | 46.4 |
| S1 | 1.5 | 0.002 | 74 | 35 (47%) | 0 | 1.0642 | 1.0787 | 46.4 |
| S2 | 1.5 | 0.0 | 76 | 42 (55%) | 0 | 1.4874 | 1.4299 | 57.1 |
| S2 | 1.5 | 0.001 | 76 | 41 (54%) | 0 | 1.2776 | 1.2282 | 57.1 |
| S2 | 1.5 | 0.002 | 76 | 39 (51%) | 0 | 1.0972 | 1.0547 | 57.1 |
| S1 | 2.0 | 0.0 | 68 | 38 (56%) | 0 | 1.9452 | 1.3868 | 93.3 |
| S1 | 2.0 | 0.001 | 68 | 38 (56%) | 0 | 1.6977 | 1.2104 | 93.3 |
| S1 | 2.0 | 0.002 | 68 | 37 (54%) | 0 | 1.4816 | 1.0563 | 93.3 |
| S2 | 2.0 | 0.0 | 68 | 39 (57%) | 0 | 2.0576 | 1.3990 | 95.5 |
| S2 | 2.0 | 0.001 | 68 | 39 (57%) | 0 | 1.7959 | 1.2210 | 95.5 |
| S2 | 2.0 | 0.002 | 68 | 38 (56%) | 0 | 1.5672 | 1.0655 | 95.5 |

No m is chosen as the result: all three are reported. The random reference is 1000 draws with seed 0 of each strategy's own round trips, each draw uniform over the arrangements the rules allow: any order, no two sharing a day, no sale on the buy-back close or on the last day, and only the last trip cut at the last day. The percentile is the share of draws ending with less BTC plus half the share ending with the same.
