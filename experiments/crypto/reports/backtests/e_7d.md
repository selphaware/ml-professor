# Backtest: table E, 7-day horizon

**Exploratory: thresholds fixed from training base rates, but these holdout days have been seen before.**

Holdout: 2023-05-31 to 2026-11-20, 1270 days. Start: 1 BTC. Holding ends with 1.0 BTC.

| Model | Run | Training rows to | Base rate | Fires at m = 1.25 / 1.5 / 2.0 (threshold, days) |
|---|---|---|---|---|
| top | `e_top_7d` | 2023-05-23 (3800 rows) | 0.1900 | 1.25: 0.2375, 546; 1.50: 0.2850, 201; 2.00: 0.3800, 4 |
| bottom | `e_bottom_7d` | 2023-05-23 (3800 rows) | 0.2645 | 1.25: 0.3306, 223; 1.50: 0.3967, 35; 2.00: 0.5289, 0 |

Selling on the first holdout day and buying back on the last ends with: f = 0.0: 0.4628 BTC; f = 0.001: 0.4619 BTC; f = 0.002: 0.4609 BTC.

| Strategy | m | f | Round trips | Ended with more BTC | Cut at the last day | Final BTC | Random median BTC | Percentile among random |
|---|---|---|---|---|---|---|---|---|
| S1 | 1.25 | 0.0 | 104 | 48 (46%) | 0 | 0.6280 | 0.6355 | 49.0 |
| S1 | 1.25 | 0.001 | 104 | 48 (46%) | 0 | 0.5100 | 0.5161 | 49.0 |
| S1 | 1.25 | 0.002 | 104 | 46 (44%) | 0 | 0.4141 | 0.4191 | 49.0 |
| S2 | 1.25 | 0.0 | 116 | 55 (47%) | 0 | 0.8778 | 0.6607 | 75.1 |
| S2 | 1.25 | 0.001 | 116 | 52 (45%) | 0 | 0.6960 | 0.5239 | 75.1 |
| S2 | 1.25 | 0.002 | 116 | 51 (44%) | 0 | 0.5517 | 0.4153 | 75.1 |
| S1 | 1.5 | 0.0 | 52 | 26 (50%) | 0 | 1.1210 | 0.7940 | 81.3 |
| S1 | 1.5 | 0.001 | 52 | 26 (50%) | 0 | 1.0102 | 0.7155 | 81.3 |
| S1 | 1.5 | 0.002 | 52 | 25 (48%) | 0 | 0.9103 | 0.6448 | 81.3 |
| S2 | 1.5 | 0.0 | 53 | 27 (51%) | 0 | 1.1163 | 0.8065 | 80.1 |
| S2 | 1.5 | 0.001 | 53 | 27 (51%) | 0 | 1.0039 | 0.7253 | 80.1 |
| S2 | 1.5 | 0.002 | 53 | 26 (49%) | 0 | 0.9028 | 0.6523 | 80.1 |
| S1 | 2.0 | 0.0 | 3 | 2 (67%) | 0 | 1.0998 | 0.9904 | 86.0 |
| S1 | 2.0 | 0.001 | 3 | 2 (67%) | 0 | 1.0932 | 0.9844 | 86.0 |
| S1 | 2.0 | 0.002 | 3 | 2 (67%) | 0 | 1.0867 | 0.9785 | 86.0 |
| S2 | 2.0 | 0.0 | 3 | 2 (67%) | 0 | 1.0998 | 0.9904 | 86.0 |
| S2 | 2.0 | 0.001 | 3 | 2 (67%) | 0 | 1.0932 | 0.9844 | 86.0 |
| S2 | 2.0 | 0.002 | 3 | 2 (67%) | 0 | 1.0867 | 0.9785 | 86.0 |

No m is chosen as the result: all three are reported. The random reference is 1000 draws with seed 0 of each strategy's own round trips, each draw uniform over the arrangements the rules allow: any order, no two sharing a day, no sale on the buy-back close or on the last day, and only the last trip cut at the last day. The percentile is the share of draws ending with less BTC plus half the share ending with the same.
