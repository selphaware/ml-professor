# Backtest: table B, 7-day horizon

**Exploratory: thresholds fixed from training base rates, but these holdout days have been seen before.**

Holdout: 2025-02-24 to 2026-11-20, 635 days. Start: 1 BTC. Holding ends with 1.0 BTC.

| Model | Run | Training rows to | Base rate | Fires at m = 1.25 / 1.5 / 2.0 (threshold, days) |
|---|---|---|---|---|
| top | `b_top_7d` | 2025-02-16 (1897 rows) | 0.1755 | 1.25: 0.2194, 365; 1.50: 0.2633, 306; 2.00: 0.3511, 215 |
| bottom | `b_bottom_7d` | 2025-02-16 (1897 rows) | 0.2325 | 1.25: 0.2906, 110; 1.50: 0.3487, 78; 2.00: 0.4649, 33 |

Selling on the first holdout day and buying back on the last ends with: f = 0.0: 1.5567 BTC; f = 0.001: 1.5536 BTC; f = 0.002: 1.5505 BTC.

| Strategy | m | f | Round trips | Ended with more BTC | Cut at the last day | Final BTC | Random median BTC | Percentile among random |
|---|---|---|---|---|---|---|---|---|
| S1 | 1.25 | 0.0 | 61 | 29 (48%) | 0 | 0.8226 | 1.3297 | 2.6 |
| S1 | 1.25 | 0.001 | 61 | 27 (44%) | 0 | 0.7281 | 1.1769 | 2.6 |
| S1 | 1.25 | 0.002 | 61 | 27 (44%) | 0 | 0.6443 | 1.0416 | 2.6 |
| S2 | 1.25 | 0.0 | 75 | 44 (59%) | 0 | 1.4359 | 1.3225 | 62.9 |
| S2 | 1.25 | 0.001 | 75 | 41 (55%) | 0 | 1.2358 | 1.1382 | 62.9 |
| S2 | 1.25 | 0.002 | 75 | 40 (53%) | 0 | 1.0634 | 0.9795 | 62.9 |
| S1 | 1.5 | 0.0 | 55 | 29 (53%) | 0 | 1.0577 | 1.2934 | 22.2 |
| S1 | 1.5 | 0.001 | 55 | 27 (49%) | 0 | 0.9475 | 1.1586 | 22.2 |
| S1 | 1.5 | 0.002 | 55 | 26 (47%) | 0 | 0.8486 | 1.0377 | 22.2 |
| S2 | 1.5 | 0.0 | 61 | 34 (56%) | 0 | 1.2254 | 1.2792 | 44.0 |
| S2 | 1.5 | 0.001 | 61 | 32 (52%) | 0 | 1.0846 | 1.1323 | 44.0 |
| S2 | 1.5 | 0.002 | 61 | 30 (49%) | 0 | 0.9598 | 1.0020 | 44.0 |
| S1 | 2.0 | 0.0 | 46 | 23 (50%) | 0 | 1.3890 | 1.2370 | 68.3 |
| S1 | 2.0 | 0.001 | 46 | 23 (50%) | 0 | 1.2668 | 1.1282 | 68.3 |
| S1 | 2.0 | 0.002 | 46 | 23 (50%) | 0 | 1.1553 | 1.0289 | 68.3 |
| S2 | 2.0 | 0.0 | 47 | 24 (51%) | 0 | 1.3358 | 1.2411 | 60.9 |
| S2 | 2.0 | 0.001 | 47 | 23 (49%) | 0 | 1.2159 | 1.1297 | 60.9 |
| S2 | 2.0 | 0.002 | 47 | 23 (49%) | 0 | 1.1066 | 1.0282 | 60.9 |

No m is chosen as the result: all three are reported. The random reference is 1000 draws with seed 0 of each strategy's own round trips, each draw uniform over the arrangements the rules allow: any order, no two sharing a day, no sale on the buy-back close or on the last day, and only the last trip cut at the last day. The percentile is the share of draws ending with less BTC plus half the share ending with the same.
