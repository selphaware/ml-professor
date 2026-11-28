# Backtest: table A, 7-day horizon

**Exploratory: thresholds fixed from training base rates, but these holdout days have been seen before.**

Holdout: 2023-05-31 to 2026-11-20, 1270 days. Start: 1 BTC. Holding ends with 1.0 BTC.

| Model | Run | Training rows to | Base rate | Fires at m = 1.25 / 1.5 / 2.0 (threshold, days) |
|---|---|---|---|---|
| top | `a_top_7d` | 2023-05-23 (3800 rows) | 0.1900 | 1.25: 0.2375, 550; 1.50: 0.2850, 189; 2.00: 0.3800, 7 |
| bottom | `a_bottom_7d` | 2023-05-23 (3800 rows) | 0.2645 | 1.25: 0.3306, 247; 1.50: 0.3967, 77; 2.00: 0.5289, 4 |

Selling on the first holdout day and buying back on the last ends with: f = 0.0: 0.4628 BTC; f = 0.001: 0.4619 BTC; f = 0.002: 0.4609 BTC.

| Strategy | m | f | Round trips | Ended with more BTC | Cut at the last day | Final BTC | Random median BTC | Percentile among random |
|---|---|---|---|---|---|---|---|---|
| S1 | 1.25 | 0.0 | 103 | 50 (49%) | 0 | 1.5208 | 0.6492 | 98.0 |
| S1 | 1.25 | 0.001 | 103 | 49 (48%) | 0 | 1.2375 | 0.5283 | 98.0 |
| S1 | 1.25 | 0.002 | 103 | 48 (47%) | 0 | 1.0068 | 0.4298 | 98.0 |
| S2 | 1.25 | 0.0 | 123 | 62 (50%) | 0 | 1.2395 | 0.6652 | 93.1 |
| S2 | 1.25 | 0.001 | 123 | 57 (46%) | 0 | 0.9691 | 0.5201 | 93.1 |
| S2 | 1.25 | 0.002 | 123 | 54 (44%) | 0 | 0.7575 | 0.4065 | 93.1 |
| S1 | 1.5 | 0.0 | 55 | 28 (51%) | 0 | 1.0022 | 0.7825 | 72.9 |
| S1 | 1.5 | 0.001 | 55 | 26 (47%) | 0 | 0.8977 | 0.7009 | 72.9 |
| S1 | 1.5 | 0.002 | 55 | 23 (42%) | 0 | 0.8041 | 0.6278 | 72.9 |
| S2 | 1.5 | 0.0 | 58 | 30 (52%) | 0 | 1.1018 | 0.8092 | 80.1 |
| S2 | 1.5 | 0.001 | 58 | 28 (48%) | 0 | 0.9811 | 0.7205 | 80.1 |
| S2 | 1.5 | 0.002 | 58 | 24 (41%) | 0 | 0.8735 | 0.6415 | 80.1 |
| S1 | 2.0 | 0.0 | 5 | 3 (60%) | 0 | 1.1247 | 0.9796 | 85.1 |
| S1 | 2.0 | 0.001 | 5 | 3 (60%) | 0 | 1.1135 | 0.9698 | 85.1 |
| S1 | 2.0 | 0.002 | 5 | 3 (60%) | 0 | 1.1024 | 0.9602 | 85.1 |
| S2 | 2.0 | 0.0 | 5 | 3 (60%) | 0 | 1.1247 | 0.9796 | 85.1 |
| S2 | 2.0 | 0.001 | 5 | 3 (60%) | 0 | 1.1135 | 0.9698 | 85.1 |
| S2 | 2.0 | 0.002 | 5 | 3 (60%) | 0 | 1.1024 | 0.9602 | 85.1 |

No m is chosen as the result: all three are reported. The random reference is 1000 draws with seed 0 of each strategy's own round trips, each draw uniform over the arrangements the rules allow: any order, no two sharing a day, no sale on the buy-back close or on the last day, and only the last trip cut at the last day. The percentile is the share of draws ending with less BTC plus half the share ending with the same.
