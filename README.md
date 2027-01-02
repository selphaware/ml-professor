# Predictable Professor

[![PyPI version](https://img.shields.io/pypi/v/predictable-professor?label=PyPI)](https://pypi.org/project/predictable-professor/)

**On PyPI:**
[`predictable-professor`](https://pypi.org/project/predictable-professor/), an
early (alpha) release for Python 3.12. Install it as `predictable-professor`
and import it as `predictable_professor`. Up to 0.1.0a7 the package was
`mlprofessor`. The PyPI page has the short guide to installing and using it.
This README is the full reference, and its commands are run from a clone of
this repo, where the package is never installed.

Predictable Professor measures how predictable one target column of one table
is. You give it a table and name a target column. It holds out a quarter of
the rows, fits a few standard model families on the rest, scores the chosen
one on the held-out rows, and reports that score against a simple baseline,
with an interval, a p-value, and a complete account of every row and column it
used or set aside.

Phase 1 covers one table, supervised learning, classification (two classes or
more; see "Three or more classes") and regression, and a random, grouped or
time-ordered validation scheme. It is a measuring
tool, not a model-building tool: it does not produce a model you should deploy.

It can also **predict one column ahead in time**, a number of steps you choose,
with SARIMA among its models, and say how good such predictions have been: see
"Predicting ahead".

## Experiments

Runs of the tool on real and synthetic tables are kept under `experiments/`,
outside the package. Their results are provisional until phase 1 closes.

### Dow Jones, one month ahead (2026-12-11)

The monthly Dow Jones index, 1914 to 1968, with 185 features built from its
own past. The question: how well can next month's price be predicted? The
holdout is the last 99 months, October 1960 to December 1968.

| On the 99 holdout months | Model (`linear-4`) | Previous month's price |
|---|---|---|
| MSE | 2,578.56 | 533.95 |
| RMSE, index points | 50.78 | 23.11 |
| R² | 0.797 | 0.958 |

**Skill −3.83** (95% interval −7.08 to −1.65, approximate). An R² of 0.80
looks like a fit. Against simply repeating last month's price it is 4.83
times the squared error, and the model predicts too low in 80 of the 99
months. The tool scores against that baseline, so the run reads as no
evidence of predictability.

This is one run, and a weak test of the question: the feature windows were
sized for daily data and the target is the price level, which in the holdout
rises above every training price. It shows the tool refusing a good-looking
fit. It does not show that the index cannot be predicted.

The whole dashboard follows, section by section, as pictures of the page.
GitHub does not run the page itself, so the pictures do not respond to the
mouse. For the live version, with the date filter, hover values and CSV
export, download
[`dowjones_regression_dashboard.html`](experiments/dowjones/reports/dowjones_regression_dashboard.html)
(4.7 MB, self-contained) and open it locally. Method, caveats and what was
checked: [`experiments/dowjones/README.md`](experiments/dowjones/README.md).

#### 01 Overview

![Dow Jones dashboard, section 01: headline figures, benchmark comparison and intervals](experiments/dowjones/reports/img/01_overview.png)

#### 02 Forecast

![Section 02: holdout price against the model and the previous value, calibration, and forecast changes](experiments/dowjones/reports/img/02_forecast.png)

#### 03 Diagnostics

![Section 03: residuals, error distribution, rolling and cumulative error, annual performance, largest errors](experiments/dowjones/reports/img/03_diagnostics.png)

#### 04 Model selection

![Section 04: cross-validation leaderboard, fold stability and all 18 configurations](experiments/dowjones/reports/img/04_model_selection.png)

#### 05 Features

The chart shows the 15 features with the largest skill fall, and the picture
shows the first rows of the column table. All 187 columns are in the table
under the picture.

![Section 05: feature ranking, feature audit and the column table](experiments/dowjones/reports/img/05_features.png)

<details>
<summary>All 187 submitted columns, by skill fall</summary>

| Column | Role | Reason | Missing | Imputed | Shuffled MSE | Skill fall |
|---|---:|---:|---:|---:|---:|---:|
| `sma_252` | feature | — | 0 | 0 | 2,946.47 | 0.6890 |
| `price_lag_50` | feature | — | 0 | 0 | 2,801.99 | 0.4184 |
| `ema_252` | feature | — | 0 | 0 | 2,795.45 | 0.4062 |
| `sma_126` | feature | — | 0 | 0 | 2,780.69 | 0.3786 |
| `price_lag_1` | feature | — | 0 | 0 | 2,780.38 | 0.3780 |
| `price_lag_3` | feature | — | 0 | 0 | 2,743.86 | 0.3096 |
| `price_lag_63` | feature | — | 0 | 0 | 2,741.05 | 0.3043 |
| `price_lag_2` | feature | — | 0 | 0 | 2,740.06 | 0.3025 |
| `sma_5` | feature | — | 0 | 0 | 2,735.02 | 0.2930 |
| `ema_5` | feature | — | 0 | 0 | 2,729.90 | 0.2835 |
| `ema_126` | feature | — | 0 | 0 | 2,711.64 | 0.2492 |
| `ema_20` | feature | — | 0 | 0 | 2,702.52 | 0.2322 |
| `ema_10` | feature | — | 0 | 0 | 2,701.31 | 0.2299 |
| `price_lag_126` | feature | — | 0 | 0 | 2,700.33 | 0.2281 |
| `return_autocorr_252` | feature | — | 0 | 0 | 2,699.79 | 0.2271 |
| `price_lag_100` | feature | — | 0 | 0 | 2,695.61 | 0.2192 |
| `ema_50` | feature | — | 0 | 0 | 2,691.88 | 0.2122 |
| `sma_10` | feature | — | 0 | 0 | 2,690.19 | 0.2091 |
| `sma_20` | feature | — | 0 | 0 | 2,688.33 | 0.2056 |
| `price_lag_5` | feature | — | 0 | 0 | 2,688.12 | 0.2052 |
| `ema_63` | feature | — | 0 | 0 | 2,685.92 | 0.2011 |
| `sma_63` | feature | — | 0 | 0 | 2,675.00 | 0.1806 |
| `sma_50` | feature | — | 0 | 0 | 2,656.52 | 0.1460 |
| `price_lag_10` | feature | — | 0 | 0 | 2,654.87 | 0.1429 |
| `momentum_252` | feature | — | 0 | 0 | 2,639.25 | 0.1137 |
| `rsi_28` | feature | — | 0 | 0 | 2,638.53 | 0.1123 |
| `price_lag_20` | feature | — | 0 | 0 | 2,636.18 | 0.1079 |
| `price_lag_21` | feature | — | 0 | 0 | 2,630.81 | 0.0979 |
| `price_vs_ema_126` | feature | — | 0 | 0 | 2,630.22 | 0.0968 |
| `range_position_20` | feature | — | 0 | 0 | 2,628.22 | 0.0930 |
| `price_vs_sma_252` | feature | — | 0 | 0 | 2,623.20 | 0.0836 |
| `price_vs_ema_252` | feature | — | 0 | 0 | 2,620.54 | 0.0786 |
| `price_vs_ema_63` | feature | — | 0 | 0 | 2,616.92 | 0.0719 |
| `range_position_10` | feature | — | 0 | 0 | 2,616.81 | 0.0716 |
| `price_vs_sma_126` | feature | — | 0 | 0 | 2,614.29 | 0.0669 |
| `bollinger_pct_b_20` | feature | — | 0 | 0 | 2,611.10 | 0.0610 |
| `rsi_14` | feature | — | 0 | 0 | 2,610.49 | 0.0598 |
| `price_zscore_20` | feature | — | 0 | 0 | 2,609.00 | 0.0570 |
| `rsi_7` | feature | — | 0 | 0 | 2,605.37 | 0.0502 |
| `positive_return_fraction_252` | feature | — | 0 | 0 | 2,604.23 | 0.0481 |
| `price_vs_ema_50` | feature | — | 0 | 0 | 2,603.64 | 0.0470 |
| `range_position_126` | feature | — | 0 | 0 | 2,603.16 | 0.0461 |
| `price_zscore_10` | feature | — | 0 | 0 | 2,602.11 | 0.0441 |
| `momentum_20` | feature | — | 0 | 0 | 2,600.15 | 0.0404 |
| `return_mean_20` | feature | — | 0 | 0 | 2,598.63 | 0.0376 |
| `price_vs_sma_63` | feature | — | 0 | 0 | 2,596.50 | 0.0336 |
| `drawdown_252` | feature | — | 0 | 0 | 2,596.25 | 0.0331 |
| `momentum_126` | feature | — | 0 | 0 | 2,596.03 | 0.0327 |
| `positive_return_fraction_126` | feature | — | 0 | 0 | 2,595.86 | 0.0324 |
| `return_q10_20` | feature | — | 0 | 0 | 2,595.52 | 0.0318 |
| `range_position_252` | feature | — | 0 | 0 | 2,595.26 | 0.0313 |
| `price_zscore_126` | feature | — | 0 | 0 | 2,594.19 | 0.0293 |
| `price_zscore_252` | feature | — | 0 | 0 | 2,593.31 | 0.0276 |
| `return_mean_252` | feature | — | 0 | 0 | 2,593.24 | 0.0275 |
| `drawdown_126` | feature | — | 0 | 0 | 2,592.91 | 0.0269 |
| `log_return_lag_1` | feature | — | 0 | 0 | 2,592.87 | 0.0268 |
| `return_skew_63` | feature | — | 0 | 0 | 2,591.95 | 0.0251 |
| `return_lag_1` | feature | — | 0 | 0 | 2,591.29 | 0.0238 |
| `log_price_trend_20` | feature | — | 0 | 0 | 2,589.55 | 0.0206 |
| `vol_ratio_50_252` | feature | — | 0 | 0 | 2,589.53 | 0.0205 |
| `return_q90_252` | feature | — | 0 | 0 | 2,587.86 | 0.0174 |
| `return_mean_126` | feature | — | 0 | 0 | 2,587.56 | 0.0169 |
| `downside_rms_20` | feature | — | 0 | 0 | 2,587.25 | 0.0163 |
| `return_autocorr_126` | feature | — | 0 | 0 | 2,586.29 | 0.0145 |
| `mean_abs_return_10` | feature | — | 0 | 0 | 2,586.27 | 0.0145 |
| `return_kurtosis_50` | feature | — | 0 | 0 | 2,585.90 | 0.0138 |
| `price_vs_ema_20` | feature | — | 0 | 0 | 2,585.89 | 0.0137 |
| `price_vs_sma_20` | feature | — | 0 | 0 | 2,585.78 | 0.0135 |
| `downside_rms_10` | feature | — | 0 | 0 | 2,585.74 | 0.0135 |
| `return_mean_63` | feature | — | 0 | 0 | 2,585.60 | 0.0132 |
| `return_q10_252` | feature | — | 0 | 0 | 2,585.59 | 0.0132 |
| `momentum_63` | feature | — | 0 | 0 | 2,585.24 | 0.0125 |
| `price_vs_sma_50` | feature | — | 0 | 0 | 2,585.14 | 0.0123 |
| `sma_ratio_5_20` | feature | — | 0 | 0 | 2,584.90 | 0.0119 |
| `bollinger_pct_b_50` | feature | — | 0 | 0 | 2,584.72 | 0.0115 |
| `momentum_5` | feature | — | 0 | 0 | 2,584.62 | 0.0114 |
| `price_zscore_50` | feature | — | 0 | 0 | 2,584.39 | 0.0109 |
| `range_pct_20` | feature | — | 0 | 0 | 2,584.37 | 0.0109 |
| `price_lag_200` | feature | — | 0 | 0 | 2,584.35 | 0.0108 |
| `return_skew_252` | feature | — | 0 | 0 | 2,584.21 | 0.0106 |
| `return_mean_5` | feature | — | 0 | 0 | 2,584.01 | 0.0102 |
| `price_vs_ema_5` | feature | — | 0 | 0 | 2,583.25 | 0.0088 |
| `price_vs_sma_5` | feature | — | 0 | 0 | 2,583.18 | 0.0087 |
| `downside_rms_252` | feature | — | 0 | 0 | 2,582.91 | 0.0082 |
| `day_of_year_sin` | feature | — | 0 | 0 | 2,582.57 | 0.0075 |
| `price_vs_ema_10` | feature | — | 0 | 0 | 2,582.36 | 0.0071 |
| `drawdown_5` | feature | — | 0 | 0 | 2,582.17 | 0.0068 |
| `mean_abs_return_252` | feature | — | 0 | 0 | 2,581.93 | 0.0063 |
| `sma_ratio_10_50` | feature | — | 0 | 0 | 2,581.77 | 0.0060 |
| `return_volatility_20` | feature | — | 0 | 0 | 2,581.68 | 0.0058 |
| `momentum_2` | feature | — | 0 | 0 | 2,581.45 | 0.0054 |
| `return_volatility_252` | feature | — | 0 | 0 | 2,581.29 | 0.0051 |
| `price_vs_sma_10` | feature | — | 0 | 0 | 2,580.77 | 0.0042 |
| `return_volatility_10` | feature | — | 0 | 0 | 2,580.76 | 0.0041 |
| `month_sin` | feature | — | 0 | 0 | 2,580.14 | 0.0030 |
| `log_return_lag_5` | feature | — | 0 | 0 | 2,580.13 | 0.0029 |
| `return_lag_5` | feature | — | 0 | 0 | 2,580.03 | 0.0028 |
| `return_kurtosis_20` | feature | — | 0 | 0 | 2,579.78 | 0.0023 |
| `macd_pct` | feature | — | 0 | 0 | 2,579.57 | 0.0019 |
| `mean_abs_return_63` | feature | — | 0 | 0 | 2,579.54 | 0.0018 |
| `price_lag_252` | feature | — | 0 | 0 | 2,579.54 | 0.0018 |
| `momentum_50` | feature | — | 0 | 0 | 2,579.43 | 0.0016 |
| `mean_abs_return_50` | feature | — | 0 | 0 | 2,579.37 | 0.0015 |
| `day_of_week` | feature | — | 0 | 0 | 2,579.30 | 0.0014 |
| `macd_signal_pct` | feature | — | 0 | 0 | 2,579.16 | 0.0011 |
| `month` | feature | — | 0 | 0 | 2,579.11 | 0.0010 |
| `return_q10_126` | feature | — | 0 | 0 | 2,579.08 | 0.0010 |
| `return_autocorr_50` | feature | — | 0 | 0 | 2,579.08 | 0.0010 |
| `range_position_5` | feature | — | 0 | 0 | 2,578.85 | 0.0005 |
| `return_q90_20` | feature | — | 0 | 0 | 2,578.78 | 0.0004 |
| `downside_rms_126` | feature | — | 0 | 0 | 2,578.64 | 0.0002 |
| `mean_abs_return_126` | feature | — | 0 | 0 | 2,578.56 | 0.0000 |
| `weekday_cos` | feature | — | 0 | 0 | 2,578.56 | -0.0000 |
| `price_zscore_5` | feature | — | 0 | 0 | 2,578.52 | -0.0001 |
| `macd_histogram_pct` | feature | — | 0 | 0 | 2,578.39 | -0.0003 |
| `return_volatility_63` | feature | — | 0 | 0 | 2,578.36 | -0.0004 |
| `weekday_sin` | feature | — | 0 | 0 | 2,578.35 | -0.0004 |
| `return_volatility_126` | feature | — | 0 | 0 | 2,578.22 | -0.0006 |
| `return_lag_10` | feature | — | 0 | 0 | 2,578.18 | -0.0007 |
| `return_lag_20` | feature | — | 0 | 0 | 2,578.17 | -0.0007 |
| `return_skew_126` | feature | — | 0 | 0 | 2,578.15 | -0.0008 |
| `downside_rms_63` | feature | — | 0 | 0 | 2,578.14 | -0.0008 |
| `return_mean_50` | feature | — | 0 | 0 | 2,578.12 | -0.0008 |
| `log_return_lag_10` | feature | — | 0 | 0 | 2,578.05 | -0.0009 |
| `sma_ratio_20_50` | feature | — | 0 | 0 | 2,578.01 | -0.0010 |
| `return_q90_126` | feature | — | 0 | 0 | 2,578.00 | -0.0010 |
| `range_pct_252` | feature | — | 0 | 0 | 2,577.88 | -0.0013 |
| `return_q90_63` | feature | — | 0 | 0 | 2,577.76 | -0.0015 |
| `vol_ratio_5_20` | feature | — | 0 | 0 | 2,577.76 | -0.0015 |
| `month_cos` | feature | — | 0 | 0 | 2,577.60 | -0.0018 |
| `log_return_lag_20` | feature | — | 0 | 0 | 2,577.33 | -0.0023 |
| `return_volatility_50` | feature | — | 0 | 0 | 2,577.30 | -0.0024 |
| `downside_rms_50` | feature | — | 0 | 0 | 2,577.19 | -0.0026 |
| `quarter` | feature | — | 0 | 0 | 2,577.18 | -0.0026 |
| `return_q10_63` | feature | — | 0 | 0 | 2,576.97 | -0.0030 |
| `momentum_10` | feature | — | 0 | 0 | 2,576.97 | -0.0030 |
| `log_price_trend_50` | feature | — | 0 | 0 | 2,576.95 | -0.0030 |
| `return_volatility_5` | feature | — | 0 | 0 | 2,576.92 | -0.0031 |
| `momentum_3` | feature | — | 0 | 0 | 2,576.82 | -0.0033 |
| `positive_return_fraction_63` | feature | — | 0 | 0 | 2,576.76 | -0.0034 |
| `bollinger_width_50` | feature | — | 0 | 0 | 2,576.61 | -0.0036 |
| `log_price_trend_10` | feature | — | 0 | 0 | 2,576.61 | -0.0037 |
| `range_pct_63` | feature | — | 0 | 0 | 2,576.60 | -0.0037 |
| `return_q10_50` | feature | — | 0 | 0 | 2,576.47 | -0.0039 |
| `return_mean_10` | feature | — | 0 | 0 | 2,575.85 | -0.0051 |
| `day_of_year_cos` | feature | — | 0 | 0 | 2,575.81 | -0.0051 |
| `vol_ratio_10_50` | feature | — | 0 | 0 | 2,575.75 | -0.0052 |
| `return_q90_50` | feature | — | 0 | 0 | 2,574.94 | -0.0068 |
| `log_return_lag_2` | feature | — | 0 | 0 | 2,574.63 | -0.0074 |
| `drawdown_10` | feature | — | 0 | 0 | 2,573.95 | -0.0086 |
| `downside_rms_5` | feature | — | 0 | 0 | 2,573.88 | -0.0088 |
| `price_zscore_63` | feature | — | 0 | 0 | 2,573.60 | -0.0093 |
| `return_autocorr_63` | feature | — | 0 | 0 | 2,573.03 | -0.0103 |
| `range_pct_126` | feature | — | 0 | 0 | 2,572.77 | -0.0108 |
| `positive_return_fraction_5` | feature | — | 0 | 0 | 2,572.74 | -0.0109 |
| `drawdown_63` | feature | — | 0 | 0 | 2,572.67 | -0.0110 |
| `return_skew_20` | feature | — | 0 | 0 | 2,572.65 | -0.0111 |
| `return_autocorr_20` | feature | — | 0 | 0 | 2,572.46 | -0.0114 |
| `return_lag_2` | feature | — | 0 | 0 | 2,572.30 | -0.0117 |
| `return_lag_3` | feature | — | 0 | 0 | 2,572.19 | -0.0119 |
| `log_return_lag_3` | feature | — | 0 | 0 | 2,572.07 | -0.0122 |
| `mean_abs_return_20` | feature | — | 0 | 0 | 2,572.02 | -0.0122 |
| `range_pct_50` | feature | — | 0 | 0 | 2,571.09 | -0.0140 |
| `drawdown_50` | feature | — | 0 | 0 | 2,570.87 | -0.0144 |
| `mean_abs_return_5` | feature | — | 0 | 0 | 2,570.54 | -0.0150 |
| `bollinger_width_20` | feature | — | 0 | 0 | 2,570.34 | -0.0154 |
| `range_pct_5` | feature | — | 0 | 0 | 2,569.56 | -0.0168 |
| `drawdown_20` | feature | — | 0 | 0 | 2,568.68 | -0.0185 |
| `return_skew_50` | feature | — | 0 | 0 | 2,568.55 | -0.0187 |
| `range_position_63` | feature | — | 0 | 0 | 2,566.49 | -0.0226 |
| `range_pct_10` | feature | — | 0 | 0 | 2,565.35 | -0.0247 |
| `vol_ratio_20_50` | feature | — | 0 | 0 | 2,565.29 | -0.0248 |
| `return_kurtosis_252` | feature | — | 0 | 0 | 2,564.68 | -0.0260 |
| `sma_ratio_50_252` | feature | — | 0 | 0 | 2,560.04 | -0.0347 |
| `positive_return_fraction_20` | feature | — | 0 | 0 | 2,559.73 | -0.0353 |
| `return_kurtosis_126` | feature | — | 0 | 0 | 2,557.28 | -0.0398 |
| `range_position_50` | feature | — | 0 | 0 | 2,551.71 | -0.0503 |
| `positive_return_fraction_50` | feature | — | 0 | 0 | 2,550.86 | -0.0519 |
| `return_kurtosis_63` | feature | — | 0 | 0 | 2,550.41 | -0.0527 |
| `log_price_trend_126` | feature | — | 0 | 0 | 2,545.79 | -0.0614 |
| `positive_return_fraction_10` | feature | — | 0 | 0 | 2,540.13 | -0.0720 |
| `date` | time | — | 0 | 0 | — | — |
| `target` | target | — | 0 | 0 | — | — |
| `day_of_month` | excluded | constant | 0 | 0 | — | — |
| `month_start` | excluded | constant | 0 | 0 | — | — |
| `month_end` | excluded | constant | 0 | 0 | — | — |
| `quarter_end` | excluded | constant | 0 | 0 | — | — |

</details>

#### 06 Data and validation

![Section 06: the full price history with the split, the validation folds, next experiments and the tool's limitations](experiments/dowjones/reports/img/06_data_validation.png)

#### 07 Records

The picture shows the first rows. All 99 holdout predictions are in the table
under it.

![Section 07: the holdout records table and the dashboard's provenance note](experiments/dowjones/reports/img/07_records.png)

<details>
<summary>All 99 holdout predictions</summary>

| Date | Row | Actual | ML prediction | Previous value | Residual | Abs % error | Direction correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1960-10-01 | 296 | 582.45 | 611.87 | 598.10 | 29.42 | 5.05% | No |
| 1960-11-01 | 297 | 601.14 | 605.28 | 582.45 | 4.14 | 0.69% | Yes |
| 1960-12-01 | 298 | 609.54 | 612.73 | 601.14 | 3.19 | 0.52% | Yes |
| 1961-01-01 | 299 | 632.20 | 610.86 | 609.54 | -21.34 | 3.38% | Yes |
| 1961-02-01 | 300 | 650.01 | 625.53 | 632.20 | -24.48 | 3.77% | No |
| 1961-03-01 | 301 | 670.56 | 634.37 | 650.01 | -36.19 | 5.40% | No |
| 1961-04-01 | 302 | 684.90 | 644.72 | 670.56 | -40.18 | 5.87% | No |
| 1961-05-01 | 303 | 693.03 | 652.85 | 684.90 | -40.18 | 5.80% | No |
| 1961-06-01 | 304 | 691.44 | 660.89 | 693.03 | -30.55 | 4.42% | Yes |
| 1961-07-01 | 305 | 690.66 | 672.69 | 691.44 | -17.97 | 2.60% | Yes |
| 1961-08-01 | 306 | 718.64 | 668.89 | 690.66 | -49.75 | 6.92% | No |
| 1961-09-01 | 307 | 711.02 | 683.37 | 718.64 | -27.65 | 3.89% | Yes |
| 1961-10-01 | 308 | 703.01 | 680.11 | 711.02 | -22.90 | 3.26% | Yes |
| 1961-11-01 | 309 | 724.74 | 674.57 | 703.01 | -50.17 | 6.92% | No |
| 1961-12-01 | 310 | 728.44 | 684.08 | 724.74 | -44.36 | 6.09% | No |
| 1962-01-01 | 311 | 705.16 | 687.26 | 728.44 | -17.90 | 2.54% | Yes |
| 1962-02-01 | 312 | 711.95 | 678.40 | 705.16 | -33.55 | 4.71% | No |
| 1962-03-01 | 313 | 714.21 | 688.64 | 711.95 | -25.57 | 3.58% | No |
| 1962-04-01 | 314 | 690.28 | 689.83 | 714.21 | -0.45 | 0.07% | Yes |
| 1962-05-01 | 315 | 643.71 | 676.64 | 690.28 | 32.93 | 5.12% | Yes |
| 1962-06-01 | 316 | 572.64 | 658.58 | 643.71 | 85.94 | 15.01% | No |
| 1962-07-01 | 317 | 581.78 | 625.27 | 572.64 | 43.49 | 7.47% | Yes |
| 1962-08-01 | 318 | 602.51 | 632.63 | 581.78 | 30.12 | 5.00% | Yes |
| 1962-09-01 | 319 | 597.02 | 635.89 | 602.51 | 38.87 | 6.51% | No |
| 1962-10-01 | 320 | 580.65 | 632.21 | 597.02 | 51.56 | 8.88% | No |
| 1962-11-01 | 321 | 628.82 | 624.71 | 580.65 | -4.11 | 0.65% | Yes |
| 1962-12-01 | 322 | 648.38 | 653.11 | 628.82 | 4.73 | 0.73% | Yes |
| 1963-01-01 | 323 | 672.10 | 661.26 | 648.38 | -10.84 | 1.61% | Yes |
| 1963-02-01 | 324 | 679.75 | 671.91 | 672.10 | -7.84 | 1.15% | No |
| 1963-03-01 | 325 | 674.63 | 678.69 | 679.75 | 4.06 | 0.60% | Yes |
| 1963-04-01 | 326 | 707.12 | 683.97 | 674.63 | -23.15 | 3.27% | Yes |
| 1963-05-01 | 327 | 720.84 | 703.87 | 707.12 | -16.97 | 2.35% | No |
| 1963-06-01 | 328 | 719.14 | 709.99 | 720.84 | -9.15 | 1.27% | Yes |
| 1963-07-01 | 329 | 700.75 | 711.95 | 719.14 | 11.20 | 1.60% | Yes |
| 1963-08-01 | 330 | 714.15 | 706.62 | 700.75 | -7.53 | 1.05% | Yes |
| 1963-09-01 | 331 | 738.52 | 715.72 | 714.15 | -22.80 | 3.09% | Yes |
| 1963-10-01 | 332 | 747.52 | 726.04 | 738.52 | -21.48 | 2.87% | No |
| 1963-11-01 | 333 | 743.24 | 729.27 | 747.52 | -13.97 | 1.88% | Yes |
| 1963-12-01 | 334 | 759.94 | 728.18 | 743.24 | -31.76 | 4.18% | No |
| 1964-01-01 | 335 | 776.62 | 739.36 | 759.94 | -37.26 | 4.80% | No |
| 1964-02-01 | 336 | 793.03 | 746.11 | 776.62 | -46.92 | 5.92% | No |
| 1964-03-01 | 337 | 812.18 | 750.18 | 793.03 | -62.00 | 7.63% | No |
| 1964-04-01 | 338 | 820.94 | 760.88 | 812.18 | -60.06 | 7.32% | No |
| 1964-05-01 | 339 | 823.12 | 763.69 | 820.94 | -59.43 | 7.22% | No |
| 1964-06-01 | 340 | 817.63 | 765.93 | 823.12 | -51.70 | 6.32% | Yes |
| 1964-07-01 | 341 | 844.24 | 766.30 | 817.63 | -77.94 | 9.23% | No |
| 1964-08-01 | 342 | 835.30 | 782.96 | 844.24 | -52.34 | 6.27% | Yes |
| 1964-09-01 | 343 | 863.55 | 779.85 | 835.30 | -83.70 | 9.69% | No |
| 1964-10-01 | 344 | 875.26 | 793.14 | 863.55 | -82.12 | 9.38% | No |
| 1964-11-01 | 345 | 880.04 | 797.40 | 875.26 | -82.64 | 9.39% | No |
| 1964-12-01 | 346 | 866.73 | 800.97 | 880.04 | -65.76 | 7.59% | Yes |
| 1965-01-01 | 347 | 889.89 | 799.80 | 866.73 | -90.09 | 10.12% | No |
| 1965-02-01 | 348 | 894.41 | 813.05 | 889.89 | -81.36 | 9.10% | No |
| 1965-03-01 | 349 | 896.44 | 818.33 | 894.41 | -78.11 | 8.71% | No |
| 1965-04-01 | 350 | 907.71 | 820.54 | 896.44 | -87.17 | 9.60% | No |
| 1965-05-01 | 351 | 927.50 | 826.72 | 907.71 | -100.78 | 10.87% | No |
| 1965-06-01 | 352 | 878.06 | 837.21 | 927.50 | -40.85 | 4.65% | Yes |
| 1965-07-01 | 353 | 873.43 | 822.43 | 878.06 | -51.00 | 5.84% | Yes |
| 1965-08-01 | 354 | 887.70 | 823.51 | 873.43 | -64.19 | 7.23% | No |
| 1965-09-01 | 355 | 922.18 | 830.33 | 887.70 | -91.85 | 9.96% | No |
| 1965-10-01 | 356 | 944.77 | 845.05 | 922.18 | -99.72 | 10.56% | No |
| 1965-11-01 | 357 | 953.31 | 850.81 | 944.77 | -102.50 | 10.75% | No |
| 1965-12-01 | 358 | 955.19 | 855.45 | 953.31 | -99.74 | 10.44% | No |
| 1966-01-01 | 359 | 985.93 | 858.81 | 955.19 | -127.12 | 12.89% | No |
| 1966-02-01 | 360 | 977.15 | 874.27 | 985.93 | -102.88 | 10.53% | Yes |
| 1966-03-01 | 361 | 926.43 | 874.12 | 977.15 | -52.31 | 5.65% | Yes |
| 1966-04-01 | 362 | 943.70 | 858.02 | 926.43 | -85.68 | 9.08% | No |
| 1966-05-01 | 363 | 890.70 | 867.97 | 943.70 | -22.73 | 2.55% | Yes |
| 1966-06-01 | 364 | 888.73 | 846.89 | 890.70 | -41.84 | 4.71% | Yes |
| 1966-07-01 | 365 | 875.87 | 843.99 | 888.73 | -31.88 | 3.64% | Yes |
| 1966-08-01 | 366 | 817.55 | 834.12 | 875.87 | 16.57 | 2.03% | Yes |
| 1966-09-01 | 367 | 791.65 | 818.61 | 817.55 | 26.96 | 3.41% | No |
| 1966-10-01 | 368 | 778.10 | 809.82 | 791.65 | 31.72 | 4.08% | No |
| 1966-11-01 | 369 | 806.55 | 805.72 | 778.10 | -0.83 | 0.10% | Yes |
| 1966-12-01 | 370 | 800.86 | 811.91 | 806.55 | 11.05 | 1.38% | No |
| 1967-01-01 | 371 | 830.56 | 808.73 | 800.86 | -21.83 | 2.63% | Yes |
| 1967-02-01 | 372 | 851.12 | 818.45 | 830.56 | -32.67 | 3.84% | No |
| 1967-03-01 | 373 | 858.11 | 825.70 | 851.12 | -32.41 | 3.78% | No |
| 1967-04-01 | 374 | 868.66 | 830.25 | 858.11 | -38.41 | 4.42% | No |
| 1967-05-01 | 375 | 883.74 | 837.27 | 868.66 | -46.47 | 5.26% | No |
| 1967-06-01 | 376 | 872.66 | 847.09 | 883.74 | -25.57 | 2.93% | Yes |
| 1967-07-01 | 377 | 888.51 | 844.16 | 872.66 | -44.35 | 4.99% | No |
| 1967-08-01 | 378 | 912.46 | 849.70 | 888.51 | -62.76 | 6.88% | No |
| 1967-09-01 | 379 | 923.45 | 855.82 | 912.46 | -67.63 | 7.32% | No |
| 1967-10-01 | 380 | 907.54 | 866.95 | 923.45 | -40.59 | 4.47% | Yes |
| 1967-11-01 | 381 | 865.43 | 867.06 | 907.54 | 1.63 | 0.19% | Yes |
| 1967-12-01 | 382 | 887.20 | 854.63 | 865.43 | -32.57 | 3.67% | No |
| 1968-01-01 | 383 | 884.77 | 863.83 | 887.20 | -20.94 | 2.37% | Yes |
| 1968-02-01 | 384 | 847.20 | 862.71 | 884.77 | 15.51 | 1.83% | Yes |
| 1968-03-01 | 385 | 834.76 | 852.26 | 847.20 | 17.50 | 2.10% | No |
| 1968-04-01 | 386 | 893.37 | 849.92 | 834.76 | -43.45 | 4.86% | Yes |
| 1968-05-01 | 387 | 905.22 | 873.17 | 893.37 | -32.05 | 3.54% | No |
| 1968-06-01 | 388 | 906.82 | 875.63 | 905.22 | -31.19 | 3.44% | No |
| 1968-07-01 | 389 | 905.32 | 878.48 | 906.82 | -26.84 | 2.96% | Yes |
| 1968-08-01 | 390 | 883.72 | 880.60 | 905.32 | -3.12 | 0.35% | Yes |
| 1968-09-01 | 391 | 922.80 | 873.70 | 883.72 | -49.10 | 5.32% | No |
| 1968-10-01 | 392 | 955.47 | 891.26 | 922.80 | -64.21 | 6.72% | No |
| 1968-11-01 | 393 | 964.12 | 902.96 | 955.47 | -61.16 | 6.34% | No |
| 1968-12-01 | 394 | 965.39 | 908.16 | 964.12 | -57.23 | 5.93% | No |

</details>

### Earlier experiments

- [Sine target](experiments/sine/README.md): a synthetic table with a known
  answer. The tool found the planted signal on all five tables and came
  within 0.010 to 0.022 of the best skill any model could get
  ([results](experiments/sine/reports/results.md)).
- [BTC daily](experiments/crypto/README.md): closed, exploratory
  ([results](experiments/crypto/reports/results.md)).

## Setup and how to run it

To use the tool, `pip install predictable-professor` is enough (see the PyPI
page). To work from a clone of this repo, as every command below does, the
package is not installed: it is never installed into the interpreter, and is
found in the current folder. Nothing here depends on one machine or one
folder.

Make an environment with Python 3.12 and the pinned libraries, once:

```
python -m venv mlprof_env
mlprof_env/bin/python -m pip install -r requirements.txt
```

On Windows the environment's interpreter is `mlprof_env\Scripts\python.exe`.
In every command below, `python` stands for that interpreter: call it by its
path, or activate the environment first. A bare `python` may be another
interpreter, or on Windows no interpreter at all.

Dependencies are pinned in `requirements.txt`. Nothing needs the network at
run time.

Run every command from the root of the clone, so that `predictable_professor` is found
in the current folder.

The examples use `examples/customers.csv`, a synthetic table kept in the repo:
400 customers, one row per sign-up day. Its columns are `customer_id`, `signup_date`
(ISO dates, year first, so it can serve as the time column), `plan`, `region`,
`monthly_spend` (six blank cells, kept and handled inside each fold), `support_calls`,
`age`, and the target `churned` (`yes` or `no`, with three blank cells, which
are dropped and counted). Each customer appears on one row, so no entity repeats
and the examples say `--no-entities`. To use your own table, replace the path with
a CSV path; a relative path is read from the repo root.

## Two statements every call must make

Every call says two things, and the tool assumes neither:

- **Whether the rows are ordered in time.** `--time-col COLUMN` (`time_col="COLUMN"`)
  says they are, and names the time column. `--no-time-order` (`time_col=False`)
  says they are not.
- **Whether rows belong together.** `--group-col COLUMN` (`group_col="COLUMN"`)
  says one entity (a customer, a device, one series of a panel) can appear on
  more than one row, and names its column. `--no-entities` (`group_col=False`)
  says no row belongs to one entity.

The default of each is "not said". A call that leaves the time order unsaid stops
with `time_order_undeclared`; one that leaves the entities unsaid stops with
`entities_undeclared`; when both are unsaid, the message asks for both. This
happens whatever the table holds: with or without date columns, with or without
repeated rows, with or without a series of repeated timestamps. On the command
line both stops exit with code `3`, not `2`. A table that fails an earlier check
(an invalid column, too few rows) reports that error first.

A run never goes ahead or stops because of a date form or an autocorrelation.
Those are warnings, read beside the statement the caller has made.

The four combinations and what each gives:

| Time order (`--time-col`) | Entities (`--group-col`) | What the run does |
|---|---|---|
| a column | a column | Time-ordered split. Each entity is scored for regression against its own previous value, in the headline and in the leak screen. |
| a column | `--no-entities` | Time-ordered split, with rows sharing a timestamp never split. For regression the baselines are the training mean and the previous value, where the previous value is the mean target of the timestamp before (see "Baselines under time order"). A repeated-timestamp panel whose per-timestamp mean persists may get the `autocorrelated_panel_target` warning (see Limits). |
| `--no-time-order` | a column | Grouped scheme: all of an entity's rows are on one side of the holdout and in one fold. No p-value. |
| `--no-time-order` | `--no-entities` | Random scheme: rows are taken as independent. A p-value is reported, and `validation.caveat` says where the scheme is optimistic. |

## Command line

Random scheme, with the time order and the entities both stated:

```
python -m predictable_professor profile --data examples/customers.csv --target churned --no-time-order --no-entities --out runs/customers
```

The date column `signup_date` is not a time order here: with `--no-time-order` it
is excluded and named by a `date_column_undeclared` warning, and the split is
random. The same call without `--no-time-order` and without `--time-col` stops
with `time_order_undeclared`, and without `--no-entities` and without `--group-col`
it stops with `entities_undeclared`, whichever columns the table has.

Options (`python -m predictable_professor profile` takes these):

| Option | Meaning | Default |
|---|---|---|
| `--data` | the table, as a CSV file | required |
| `--target` | the target column | required |
| `--out` | folder for `profile.json` and `predictions.csv` (created if missing) | required |
| `--task` | `auto`, `classification` or `regression` | `auto` |
| `--time-col` | the time column, which orders the rows and enables the time-ordered scheme; cannot be given with `--no-time-order` | not said: the run stops |
| `--no-time-order` | states that the rows are not ordered in time, so the split is random even when a column holds dates; cannot be given with `--time-col` | not said: the run stops |
| `--gap` | whole timestamps left out between training and holdout (needs `--time-col`) | 0 |
| `--profile` | `full` or `fast` (see below) | `full` |
| `--seed` | the random seed, a whole number from 0 to 4,294,967,295; the same seed gives the same output | 0 |
| `--n-jobs` | threads; `-1` uses every core | -1 |
| `--duplicates` | `error` stops the run when too many holdout rows have a copy among the training rows; `keep` goes ahead with a warning; `group` keeps together the rows that agree in every feature column (see "Copies of holdout rows") | `error` |
| `--group-col` | the entity column: the rows of one entity stay together (see "Entities"); cannot be given with `--no-entities` | not said: the run stops |
| `--no-entities` | states that no row belongs to one entity; cannot be given with `--group-col` | not said: the run stops |
| `--role` | `COLUMN=ROLE`, with the role `feature` or `excluded`: overrules the role the tool gives that column; any number of times (see "Overriding a column's role") | none |
| `--models` | the model families that run, separated by commas with no spaces: `linear`, `lasso`, `tree`, `forest`, `boosting`, `svm`, `network`; under `fast` only `linear` and `tree` (see "Choosing the models") | the profile's own set |
| `--max-iter` | the iteration cap of the logistic regression, the lasso and the network, a whole number of at least 1 (see "Choosing the models") | 1000 |
| `--folds` | how many cross-validation folds compare the models, 2 to 20 (see "Setting a model's parameters") | 5 |
| `--param` | `FAMILY.PARAMETER=VALUES`: sets a parameter of a model that runs, to one value, several or a range; any number of times (see "Setting a model's parameters") | each model's usual settings |

The command prints a short plain-text summary to standard output, in this order:

- the task, and the validation scheme;
- the rows loaded, the rows used for training, and the rows held out;
- the headline: the metric, the score, the chosen model, the baseline and its
  score, and the skill;
- when you set the chosen model's parameters, a `setting:` line with the one that
  was chosen, and out of how many;
- with three or more classes, a `per class:` line: the class with the lowest
  score against the rest and the class with the highest (see "Three or more
  classes");
- the interval on the score and the interval on the skill, each with its method
  in brackets; where there is no interval, the reason is printed in its place;
- the p-value and the number of shuffles, or, when there is none, the reason;
- one line per warning, with its code and, when it has one, its column;
- the output folder.

Numbers in the summary are printed to at least four significant digits;
`profile.json` holds them as computed.

Exit codes: `0` finished and both files written; `2` the command line could not
be parsed; `3` a named error, with one line `error: <code>: <message>` on
standard error and no files written. The copies error has the code
`holdout_copies_in_training`; the two stops for a missing statement have the
codes `time_order_undeclared` and `entities_undeclared`.

Time-ordered example, with `signup_date` as the time column, a one-timestamp
gap, and the entities stated as none:

```
python -m predictable_professor profile --data examples/customers.csv --target churned --time-col signup_date --gap 1 --no-entities --out runs/customers_time
```

Here the holdout is the latest sign-up days, and the summary gives no p-value,
with the reason: shuffling the holdout assumes independent rows, and rows in time
order are not.

Quick check, with the fast profile:

```
python -m predictable_professor profile --data examples/customers.csv --target churned --no-time-order --no-entities --profile fast --out runs/customers_fast
```

## Python

```python
from predictable_professor import profile

result = profile(
    "examples/customers.csv",   # a path, or a pandas DataFrame
    "churned",
    task="auto",          # "auto", "classification" or "regression"
    time_col=False,       # required: a time column's name, or False (rows are not ordered in time)
    gap=0,                # whole distinct timestamps between training and holdout
    profile="full",       # "full" or "fast"
    seed=0,               # a whole number from 0 to 4,294,967,295
    out_dir="runs/customers",   # optional: writes profile.json and predictions.csv
    n_jobs=-1,
    group_col=False,      # required: an entity column's name, or False (no row belongs to one entity)
    duplicates="error",   # "error", "keep" or "group": see "Copies of holdout rows"
    roles=None,           # optional: {"column": "feature" or "excluded"}: see "Overriding a column's role"
    models=None,          # optional: the families that run, e.g. ["linear", "network"]: see "Choosing the models"
    max_iter=1000,        # the iteration cap of the logistic regression, the lasso and the network
    folds=5,              # how many cross-validation folds compare the models, 2 to 20
    params=None,          # optional: a model's parameters, one value or many: see "Setting a model's parameters"
)

print(result.headline)     # dict: metric, score, baseline, skill, interval, p-value, ...
print(result.rows)         # DataFrame: item, count
print(result.columns)      # one row per input column
print(result.models)       # one row per model configuration
print(result.warnings)     # DataFrame: code, column, message
print(result.predictions)  # DataFrame: row, y_true, y_pred (holdout rows only;
                           # with three or more classes row, y_true, p_0, p_1, ...)
doc = result.to_dict()     # the whole of profile.json as a dict
```

The signature is `profile(data, target, task="auto", time_col=None, gap=0,
profile="full", seed=0, out_dir=None, n_jobs=-1, duplicates="error",
group_col=None, roles=None, models=None, max_iter=1000, folds=5, params=None)`:
sixteen parameters, in this order. A DataFrame passed as `data` is never modified. Run the snippet from the repo
root so that the relative path resolves. Errors are subclasses of
`predictable_professor.errors.ProfileError`; each has a `code` attribute. A call that
leaves `time_col` or `group_col` out stops with the same codes as on the command
line.

## What the output contains

With an output folder, two files are written. Nothing is written if an error
is raised.

**`profile.json`** has these parts:

| Part | Holds |
|---|---|
| `meta` | tool, schema version, profile, seed, `n_jobs`, library versions, `timing` |
| `input` | source, kind, target, the time column and the entity column as passed (a name or `false`), task requested, gap, row and column counts, duplicate rows, the `duplicates` argument, the `roles` argument (an empty object when none was passed), `models` (the families that ran, in table order), `max_iter` (the cap), `folds` and `params` (every value that ran for each parameter you set, an empty object when you set none) |
| `rows` | seven counts: loaded, four reasons for dropping a row, training, holdout |
| `columns` | one record per input column: role, kind, reason, leak rule, counts, and for each feature `shuffled_score`, `shuffled_skill` and `skill_fall` (see "What the headline rests on") |
| `task` | type, whether it was decided by rule or declared, distinct values, classes, positive class (null with three or more classes) |
| `validation` | scheme, holdout share, folds, gap, time form, last training and first holdout timestamp, caveat, holdout rows with a copy among the training rows and their share (random scheme); with an entity column, the entity column and the entities on each side; under `duplicates="group"`, `n_rows_same_features` |
| `headline` | metric, score, chosen model, baseline and its score, skill (null when it has no value), `class_scores` (each class's score against the rest with three or more classes, otherwise null), interval on the score and on the skill, p-value, reasons; for a regression, `largest_row_share` and `largest_row` for the model and the baseline; `rests_on` and `rests_on_floor` (see "What the headline rests on") |
| `baselines` | each baseline scored on the holdout, and which one was used; a regression under time order has both `training_mean` and `previous_value` |
| `cv` | metric, folds scored, configurations, the chosen one, its mean and spread; for a regression, the largest-row keys over the selection folds |
| `models` | one record per configuration, with its `family`: parameters, status, error, fold scores, mean, spread, chosen; for a regression, `largest_row_share` and `largest_row` over the selection folds |
| `warnings` | records of code, column and message |
| `limitations` | the nine fixed sentences described below |

**`predictions.csv`** has a header `row,y_true,y_pred` and one line per holdout
row. `row` is the zero-based position in the source, counted before any row is
dropped. For a classification of two classes `y_pred` is the predicted
probability of the positive class; for regression it is the predicted value.
With three or more classes the header is `row,y_true,p_0,...,p_{k-1}` instead,
one probability for each class in the order of `task.classes`, and there is no
`y_pred` column (see "Three or more classes").

The headline is computed only on holdout rows, which no fitted step has seen.
That holds for the rows themselves, but a holdout row can have an exact copy
among the training rows, and a model can recall such a row. Under the random
scheme, when more than 1% of the holdout rows, and at least 10 of them, have a
copy among the training rows, the run stops with `holdout_copies_in_training`
before any model is fitted, unless the caller passes `duplicates="keep"`
(`--duplicates keep`); then it goes ahead with a `holdout_copies_kept` warning.
The count is always reported (see "Copies of holdout rows" below). Every number
in `headline.score` can be recomputed from `predictions.csv`.

### When skill has no value

Skill is a regression quantity that can have no value. It is `null` in two cases,
and each has its own warning.

- **The baseline predicts the holdout exactly.** The headline baseline's squared
  error on the holdout is then zero, so skill would divide by zero. That happens
  when the target is flat across the holdout under time order, or when the
  training mean is the value of every holdout row under the random scheme.
  `headline.skill`, `skill_low` and `skill_high` are `null`, not an error, an
  infinity or a zero. The warning `skill_undefined` says why; it appears exactly
  once, and only in this case. The score, its interval and every baseline,
  including the zero, are reported as usual. There is no p-value, and
  `p_value_reason` says why.
- **Skill has a value, but no interval.** The baseline is exact on most holdout
  rows and not on all, so skill can be computed in fewer than half of the
  resamples. `headline.skill` is a number, `skill_low` and `skill_high` are
  `null`, and the interval on the score stands. The warning `no_skill_interval`
  says so.

## Three or more classes

A classification target can have any number of classes. With two, everything
in this README holds as written: a run of two classes, like a regression, gives
the same output as before three or more classes were supported, apart from one new
key, `headline.class_scores`, which is `null`, and the end of one warning's message
(below). With three or more, the points below differ.

**Which targets are classes.** Under `task="auto"`:

- two distinct values are a classification, whatever their type;
- a target that is not numeric (text, for example) with three or more distinct
  values is a classification, decided by the rule: text can only be classes;
- a numeric target with more than 20 distinct values is a regression;
- a numeric target with 3 to 20 distinct values stops the run with
  `task_ambiguous`. It could be classes (a region code) or a quantity (a rating
  from 1 to 7), and the rule does not guess. The message gives the number of
  values and says to declare `task='classification'` if the values are classes
  or `task='regression'` if they are a quantity (`--task classification` or
  `--task regression`).

`task="classification"` is accepted for any number of classes, and there is no
upper limit on it: the floor of 10 rows of each class bounds it. When the rule
chooses regression for a target of whole numbers, the warning
`whole_number_regression_target` says to declare `task='classification'` if its
values are classes.

The classes are put in sorted order (by value, or by their text when the values
cannot be compared), and `task.classes` lists them in that order. `task.type` is
`classification` for any number of classes, `task.n_distinct` is the number of
classes, and `task.positive_class` is `null`: no class is the positive one.

**The headline.** With three or more classes the metric is `roc_auc_ovr`. Each
class is scored against the rest: the ROC AUC of that class's probability on the
holdout, with the rows of that class as the positives and every other row as the
negatives. The headline score is the mean of those class scores, each class
counting equally, however many rows it has. So a rare class counts as much as a
common one, and the common classes cannot decide the headline alone. The baseline
is chance, 0.5, and skill is `2 × score − 1`, on the same scale as for two
classes. The folds choose the configuration with the same metric.

The average can be high when one class is easy to pick out and the others cannot
be told apart, so each class's own score is reported beside it (it helps, but see
"Limits": a class score is that class against all the rest), in
`headline.class_scores`: one record for each class, in the order of
`task.classes`, with `class`, `n_holdout` (its holdout rows), `score` (its ROC AUC
against the rest) and `skill` (`2 × score − 1`). The class scores have no interval
and no p-value. The console summary prints, directly after the `headline:` line,
the lowest and the highest of them. In the worked example below:

```
per class: lowest 'north' 0.819733, highest 'west' 0.934133
```

For two classes and for regression, `headline.class_scores` is `null` and the
summary has no such line.

**`predictions.csv`.** The header is `row,y_true,p_0,p_1,...,p_{k-1}` for `k`
classes. `p_i` is the predicted probability of `task.classes[i]`, so `p_0` is the
first class in sorted order. There is no `y_pred` column. Every class score, and
so the headline, can be recomputed from these columns and `y_true`. To get the
most probable class of each holdout row, take the largest `p_i`:

```python
from predictable_professor import profile

result = profile("examples/regions.csv", "region", time_col=False, group_col=False,
                 profile="fast", n_jobs=1)
classes = result.to_dict()["task"]["classes"]
probabilities = result.predictions[[f"p_{i}" for i in range(len(classes))]]
most_probable = [classes[i] for i in probabilities.to_numpy().argmax(axis=1)]
```

`argmax` gives the first class in sorted order among equal probabilities.

**What stops a run.** Nothing is dropped or merged on the caller's behalf:

- **a class with fewer than 10 rows** stops the run with `too_few_rows` (under
  the fast profile's cap, `fast_profile_too_few_rows` where the full profile would
  run). The message says how many classes are under the floor, names the smallest
  with its row count, and says what would run: the table without the rows of
  those classes, or with them merged into another class. For example:
  `1 of the 3 classes has fewer than 10 rows (the smallest, 'west', has 6); at
  least 10 of each class are needed.` The fast profile's cap is a random sample of
  2,000 rows, not stratified, so a rare class can fall under the floor there and
  not in the full profile.
- **a class with no row in the holdout or in the training rows** stops the run
  with the error `class_missing` (exit code `3`). This happens mostly under time
  order, when a class occurs only early or only late in the table. The message
  names the side and the class, for example: `The holdout holds no row of the
  class 'west' (1 of the 3 classes is missing there); every class must be on both
  sides of the split.` In Python the error is
  `predictable_professor.errors.ClassMissingError`.
- **a fold whose training or validation rows lack a class** is not scored, with
  one `fold_not_scored` warning for that fold. When no fold holds every class, the
  run stops with `class_missing`.

In a bootstrap resample of the holdout that lacks a class the score cannot be
computed, so that resample is left out of the interval, as a resample that holds
one class is with two classes. `small_holdout` is raised when the rarest class has fewer than
50 holdout rows, and its message names that class.

**The split.** The random holdout and the folds are stratified on every class.
Under the grouped scheme (an entity column, or `duplicates="group"`) an entity
counts with the class that most of its rows hold; among classes with equally many
of its rows, the last in sorted order. The holdout is then drawn once for each
class, from the entities of that class.

**The leak screen.** Each reading gives every row a probability for each class and
is scored by the same `roc_auc_ovr` skill, against the same lines: 0.98 to exclude a
column, 0.90 to warn about it. A column missing for more than 95% of the training
rows of one class and for less than 5% of another is excluded (`missing_by_class`).
One reading is new: a column that is neither excluded nor warned about on the mean
over the classes, but tells one class from the rest with a skill of 0.98 or more,
is kept as a feature with a `strong_single_column` warning that names the class.
For example, a column `west_flag` added to the table of the worked example below,
1 for the rows of `west` and 0 otherwise, under the fast profile:

```
strong_single_column: 'west_flag' on its own tells class 'west' from the rest with skill 1.000 on the training rows (0.542 over all classes). It is kept as a feature; check that it is known before the outcome.
```

It excludes nothing, because a column that separates one class cleanly is often
honest (a species told apart by one measurement). Check that it is known before
the outcome.

**A model supplied through `predictable_professor.extensions`** is given the classes as
codes 0 to `k − 1` in the order of `task.classes`, and its `predict_proba` must
return one column for each class, in that order: an array of shape `(rows, k)`.
Any other shape, or a value that is not finite, fails that configuration, as an
error does. The step functions `predictable_professor.stages.class_roc_auc` (the class
scores) and `predictable_professor.stages.roc_auc_ovr` (their mean) compute the metric.

**Run time.** Linear models and single trees take about the same time at any
number of classes. Gradient boosting fits one tree per class in each iteration, so
the full profile's time grows with the number of classes: on 5,000 rows by 20
columns one fit of its default configuration took 0.2 seconds with 2 classes, 1.1
with 5, 5.0 with 20 and 13.2 with 50 (`docs/measurements/CP11`). The fast profile
has no boosting.

### A worked example

`examples/regions.csv` is a small synthetic table of 600 sites, made by
`examples/make_regions.py` from the seed 11 with Python's own `random` module, so
the same file comes out on any machine. Its target `region` has three classes:
`north` (300 rows), `east` (189) and `west` (111). `temperature` and `rainfall`
are drawn from a normal distribution whose mean depends on the region (`west` is
the wettest), `channel` is noise, and `site_id` is an identifier, which the run
excludes. The target is text, so the rule makes it a classification.

```
python -m predictable_professor profile --data examples/regions.csv --target region --no-time-order --no-entities --profile fast --out runs/regions
```

The summary:

```
task: classification (rule), scheme: random
rows: 600 loaded, 450 training, 150 holdout
headline: roc_auc_ovr 0.88098 with linear-0; baseline chance 0.5; skill 0.76196
per class: lowest 'north' 0.819733, highest 'west' 0.934133
interval (95%, bootstrap_rows): score 0.839535 to 0.91868
interval on skill: 0.67907 to 0.83736
p-value: 0.00497512 (200 shuffles)
rests on (columns whose skill falls by at least 0.0791449 shuffled): 'rainfall' 0.474661, 'temperature' 0.262708
warnings: 1
  small_holdout: Small holdout: the rarest class ('west') has 28 holdout rows (fewer than 50); the score is uncertain.
wrote profile.json and predictions.csv to runs/regions
```

`headline.class_scores` holds `east` 0.889 (47 holdout rows), `north` 0.820 (75)
and `west` 0.934 (28); their mean is the headline, 0.881. `north` is the
hardest class to tell from the rest, and `west`, the wettest, the easiest. The first lines of `predictions.csv`:

```
row,y_true,p_0,p_1,p_2
0,east,0.2763623166988956,0.7195084374838475,0.004129245817256933
7,east,0.7910554824712647,0.20363297782863035,0.005311539700105059
```

`p_0`, `p_1` and `p_2` are the probabilities of `east`, `north` and `west`. Row 0 is
an `east` row that the model takes for `north`.

## Overriding a column's role

The tool decides each column's role from its values: a feature, or excluded with a
reason. It can be wrong about your column. A column of codes can look like dates, a
measure can look like an identifier, and a column you know to be recorded before the
outcome can look like a leak. A column it keeps can also be one you do not want the
models to use. `roles` lets you overrule it, in both directions. In Python it is a
mapping from a column's name to `"feature"` or `"excluded"`, for example
`roles={"batch": "feature", "age": "excluded"}`. On the command line it is
`--role COLUMN=ROLE`, given any number of times. The value is cut at its last equals
sign, so `--role a=b=feature` names the column `a=b`. A column whose name starts with
a dash is written with an equals sign after the option, `--role=-x=excluded`:
`--role -x=excluded` is read as two options and exits with code `2`.

**`"excluded"`.** A column the tool would use as a feature is excluded with the reason
`excluded_by_caller`. It reaches no model, the leak screen does not read it, and the
search for copies of holdout rows does not compare it. Its record keeps its kind and
its counts, and its warnings about the values it holds (`values_coerced`,
`infinite_values`) are still raised. A column the tool excludes anyway keeps the tool's
own reason and its warnings: a date column you also exclude is still `datetime`, and
is still named by `date_column_undeclared`.

**`"feature"`.** Three rules are not asked for that column: dates written as whole
numbers (`YYYYMMDD`), a text column in which nearly every value is distinct, and the
whole-number identifier. The other rules are asked as usual. When the date-number
rule or the whole-number identifier rule would have excluded the column, it becomes a
feature and one `role_overridden` warning names it, with the reason the rule would
have given (`datetime` or `id_like`). When the column would have been a feature anyway, nothing changes and no
warning is raised. Under `--no-time-order` (`time_col=False`) a column of dates
written as whole numbers that you force in keeps its `date_column_undeclared`
warning beside `role_overridden`: the tool still reads it as a date, and says so
beside your statement about time order. Every other exclusion is refused: the run stops with
`role_override_refused`, naming each such column with its reason as `columns[].reason`
spells it: `all_missing`, `datetime` (a date type, or text in a date form),
`numeric_with_separators`, `constant`, `free_text` or `unsupported_type`. So a text
identifier cannot be forced in: with the identifier rule not asked, the free-text
rule excludes it, and the run stops.

**A caution about copies.** A column forced in against the date-number or
identifier rules usually differs from row to row, so rows written twice no longer
look like copies: two writings of one row carry two identifiers. The run then goes
ahead where it would have stopped with `holdout_copies_in_training`, and under
`duplicates="group"` the rows are split one by one. One `copies_rule_bypassed`
warning says so, with the number of holdout rows that have a copy among the training
rows once the forced-in columns are left out. The headline of such a run is in part
the model's recall of rows it has seen. If the repeated rows matter, do not force the
identifier in, or remove the repeats.

**A suspected leak forced in.** A column you name as a feature is read by the leak
screen like every feature. Where the screen would exclude it, it stays a feature
instead: `leak_rule` in its column record says which rule applied
(`missing_by_class` or `predicts_target`), and one `leak_screen_overridden` warning
names it. Every other column is screened as before. If the column is a leak, the
headline is the leak's. `headline.rests_on` and, at a skill of 0.98 or more, the
`near_perfect_headline` warning name it when the headline rests on it; with several
kept copies sharing the signal, each column's fall can stay under the floor, and
neither names it.

**What is recorded.** `input.roles` holds the mapping as passed, its keys in the order
of the table's columns; it is `{}` when nothing is passed.

**Errors.** An invalid `roles` is an `input_error` before the table is loaded: one
that is not a mapping, a role other than `feature` or `excluded` (the case counts),
or a key that is the target, the time column or the entity column, whose roles are
said by their own arguments. A key that is no column of the table is
`column_not_found`.

**Limits.**

- No override declares a kind (numeric as categorical, or the reverse), and none
  gives a column the role target, time or group.
- A column of codes forced in is a number to the models, not a set of levels.
- Of the rules that need no target, only the rule for dates written as whole numbers
  and the whole-number identifier rule can be overruled. A text column that is nearly
  all distinct values cannot: the free-text rule then refuses it. The leak screen's
  exclusion can be overruled.

**An example.** `age` is excluded by the caller:

```
python -m predictable_professor profile --data examples/customers.csv --target churned --no-time-order --no-entities --profile fast --role age=excluded --out runs/customers_roles
```

The summary:

```
task: classification (rule), scheme: random
rows: 400 loaded, 297 training, 100 holdout
headline: roc_auc 0.830729 with linear-0; baseline chance 0.5; skill 0.661458
interval (95%, bootstrap_rows): score 0.753144 to 0.905577
interval on skill: 0.506289 to 0.811155
p-value: 0.00497512 (200 shuffles)
rests on (columns whose skill falls by at least 0.152433 shuffled): 'support_calls' 0.292708, 'plan' 0.245139
warnings: 2
  date_column_undeclared [signup_date]: 'signup_date' looks like a date and is excluded (time_col=False). Pass it as time_col for a time-ordered split. Random split: this number is optimistic if the rows are ordered in time or one entity appears on many rows.
  small_holdout: Small holdout: the rarer class has 36 holdout rows (fewer than 50); the score is uncertain.
wrote profile.json and predictions.csv to runs/customers_roles
```

The record of `age` in `columns` then has the role `excluded`, the kind `numeric` and
the reason `excluded_by_caller`, and `input.roles` is `{"age": "excluded"}`.

A refusal: the same command with `--role signup_date=feature` in place of
`--role age=excluded` writes nothing, exits with code `3`, and prints one line on
standard error:

```
error: role_override_refused: roles names as a feature the column(s) 'signup_date' (datetime), which the tool excludes even with the rules for dates written as whole numbers and for identifiers left out. Such a column cannot be a feature; remove it from roles, or change it in the table and run again.
```

`signup_date` holds text in a date form, which no override turns into a feature.

## Choosing the models

By default each profile fits its own set of model families: `linear`, `forest`
and `boosting` under `full`, and `linear` and `tree` under `fast`. `models` lets
you name the families that run instead. In Python it is a list (or a tuple or a
set) of family names, for example `models=["linear", "network"]`. On the command
line it is `--models` with the names separated by commas and no spaces,
`--models linear,network`. `models=None`, the default, runs the profile's own
set.

There are seven families. They always run in this order, which is the order of
the models table and the tie-break between equal scores, whatever order you name
them in. A name given twice counts once.

| Name | What it is | Configurations under `full` | Under `fast` |
|---|---|---|---|
| `linear` | logistic regression (classification) or **ridge regression** | 6 | 1 |
| `lasso` | **lasso regression**, or the logistic regression with the lasso's penalty | 6 | not available |
| `tree` | one decision tree | 1 (`tree-0`) | 1 |
| `forest` | a **random forest** | 6 | not available |
| `boosting` | histogram **gradient boosting** | 6 | not available |
| `svm` | a **support vector machine** | 6 | not available |
| `network` | a small neural network | 6 | not available |

Every family does both tasks. `lasso`, `svm` and `network` run only when you name
them. The six configurations are each family's usual settings; to run your own,
see "Setting a model's parameters".

**The lasso** gives a column that adds nothing a weight of exactly 0, so its
statement of what the headline rests on shows which columns it left out. Measured
on 71 tables made from 36 public ones, it did as well as the `linear` family on
the tables as they are, and better on 34 of 35 once 40 columns of noise were added
beside 300 rows. In a regression it is fitted on the target put on a spread of 1,
so that one strength means the same on every table.

**The support vector machine** is scikit-learn's `SVC` and `SVR`. Three things to
know:

- Its time grows with the square of the rows or faster, so each fit uses at most
  5,000 rows, drawn at random (each class keeps its share). One `svm_rows_drawn`
  warning says when that happened. `svm.max_rows` changes the number.
- Its scores in `predictions.csv` are **not probabilities**. They order the rows as
  the machine does, and one half is where it changes its answer. The headline
  reads the order alone.
- Each fit ends after ten million steps if it has not ended before, and a
  `not_converged` warning then names it. Most fits need thousands. A large `C`
  with the kernel `linear` can get there, which on 5,000 rows takes from half a
  minute to several for each fit. `svm.max_iter` sets another number, and `none`
  takes the limit away.

**The network.** `network` is scikit-learn's small feed-forward network
(`MLPClassifier` for a classification, `MLPRegressor` for a regression). It runs
only when you name it, and under the full profile only: it is in no default set.
The tool trains it one pass at a time in a loop of its own. Each fit holds out a
tenth of its own rows (within each class in a classification) and never trains on
them. After every pass it measures the loss on that tenth: the log loss in a
classification, the mean squared error on the standardised target in a
regression. The loop stops when the loss has not fallen by more than 0.0001 for
30 passes, or after `max_iter` passes. The weights kept are those of the last
pass that lowered the best loss so far by more than 0.0001. It reads the loss,
not accuracy: with a rare class accuracy sits at the common class's share from
the first pass and never moves, so a fit stopped on it would keep weights that
have learned nothing. Reading the loss removes that collapse. It does not remove
the noise of a small inner tenth, which still matters on a rare class (see the
limits below). Unless you set them (see "Setting a model's parameters"), the
solver is `adam`, the units are `relu`, the learning rate is 0.01, and the tenth,
the 30 passes and the 0.0001 are as above. It has a grid of six: one hidden layer of 100 or 32 units, or two of 64 and
32, each with a penalty `alpha` of 0.0001 or 0.01. `models[].params` shows
`hidden_layer_sizes` as a list (`[100]`, `[64, 32]`) and `alpha`. In a regression
the network is fitted on the target standardised over the rows of each fit, and
its predictions are turned back to the target's scale before they are scored. It
takes three or more classes as every family does. A fit that raises fails its
configuration, and the run goes on with the others.

**Fewer kinds of model.** When `models` leaves out a family of the profile's
default set, one `default_family_left_out` warning names each family left out.
The headline of such a run measures fewer kinds of model than the tool's
default. A low score says less than the default's would: a family you left out
might have found what these did not.

**Compare families in one run, not across runs.** To learn whether the network
does better than the linear model, name both in one call (`--models
linear,network`): the five folds inside the training rows choose between them,
and the holdout is scored once. Running several calls with different `models`
lists and keeping the one with the highest headline chooses on the holdout: that
headline is no longer an honest measurement, and on tables of pure noise it is
above zero on average.

**The iteration cap.** `max_iter` (`--max-iter N`), a whole number of at least 1,
1000 by default, is the iteration cap of the models that iterate until they
converge: the logistic regression of `linear` in a classification, the lasso, and
the network. It does not reach ridge regression, the tree or the forest, which
have no cap. Boosting and the support vector machine each have a parameter
`max_iter` of their own: boosting's is its number of trees (100 or 300 on its
grid), and the machine's is its own cap, ten million steps. This argument changes neither. When scikit-learn reports that a fit of a
configuration did not converge, one `not_converged` warning names every such
configuration and the cap, and the fit's result is used as it is. For the
network the count is the tool's own: a fit is named when it made `max_iter`
passes and the 30 passes without improvement had not ended it. scikit-learn's
own `ConvergenceWarning` is not passed on to Python's `warnings`: the tool's
warning is in the output instead.

**What is recorded.** `input.models` lists the families whose configurations are
in the models table, in table order: the profile's set when nothing was passed.
`input.max_iter` holds the cap.

**Errors.** An invalid `models` or `max_iter` is an `input_error` before the table
is loaded: a `models` that is not a list, tuple or set (a bare `"linear"` is
refused), an empty one, a name that is not one of the seven (the case counts), and
under the fast profile any but `linear` and `tree`, whose message says to
use `full`. A `max_iter` that is not a whole number of at least 1 (`True` is
refused too). On the command line an empty value, an empty item (`linear,,tree`),
a name that is no family, a space after a comma, `--models` given twice, or a cap
that is not a whole number exits with code `2`. `--models` is given once, with
every family in it; `--max-iter` given twice keeps the last, as other options do; a family the fast profile does not have, or a cap
below 1, exits with code `3`.

**An example.** The linear model and the network on the example table:

```
python -m predictable_professor profile --data examples/customers.csv --target churned --no-time-order --no-entities --profile full --models linear,network --out runs/customers_models
```

The summary:

```
task: classification (rule), scheme: random
rows: 400 loaded, 297 training, 100 holdout
headline: roc_auc 0.813368 with linear-1; baseline chance 0.5; skill 0.626736
interval (95%, bootstrap_rows): score 0.718183 to 0.89436
interval on skill: 0.436367 to 0.78872
p-value: 0.000999001 (1000 shuffles)
rests on (columns whose skill falls by at least 0.176177 shuffled): 'support_calls' 0.286632, 'monthly_spend' 0.228646
warnings: 3
  date_column_undeclared [signup_date]: 'signup_date' looks like a date and is excluded (time_col=False). Pass it as time_col for a time-ordered split. Random split: this number is optimistic if the rows are ordered in time or one entity appears on many rows.
  default_family_left_out: models leaves out forest, boosting, of the full profile's default families (linear, forest, boosting). The headline measures fewer kinds of model than the tool's default, and a low score from it says less.
  small_holdout: Small holdout: the rarer class has 36 holdout rows (fewer than 50); the score is uncertain.
wrote profile.json and predictions.csv to runs/customers_models
```

Here a linear configuration is chosen: on this table the network does no better.
`input.models` is `["linear", "network"]`, and the models table holds `linear-0`
to `linear-5` and `network-0` to `network-5`.

In Python, with a lower cap:

```python
from predictable_professor import profile

result = profile("examples/customers.csv", "churned", time_col=False, group_col=False,
                 models=["linear", "network"], max_iter=200)
print(result.to_dict()["input"]["models"])   # ['linear', 'network']
print(result.warnings)                        # among them default_family_left_out
```

**Limits.**

- The network's inner tenth is drawn at random among each fit's rows (within each
  class in a classification), without regard to time order or entities: under
  time order it is not the latest rows, and with entities it cuts through them.
  It decides when a fit stops and which pass's weights are kept. No score that is
  reported is computed on it: the fold scores and the headline are computed as
  for every family.
- A headline from a narrowed list measures fewer kinds of model, and a low score
  from it says less. The best headline of several runs with different `models`
  lists is chosen on the holdout and is not an honest measurement: compare
  families by naming them together in one run.
- **A rare class.** On a class of about 100 rows or fewer, the network alone can
  still report far too little skill, never too much. Its inner tenth is a tenth of
  the training rows, so it holds about 7.5% of the class's rows: under ten for
  such a class. The inner loss is then noisy, and one fit (in the cases measured,
  the final one) can keep the weights of one of its first passes. Measured on
  tables of 2,000 rows, beside the linear model alone: with the rare class at 5%,
  the network was worse by more than 0.10 on 2 tables of 18; at 2%, worse by more
  than 0.20 on 3 tables of 16. What matters is the count of the class's rows, not
  its share. **On such a target name `linear` beside `network`**
  (`--models linear,network`): where the folds then choose the linear model, the
  headline is its own.
- **Rows written twice, under `duplicates="group"`.** Both copies of a row are in
  each fit, so most of the inner tenth's rows have their copy among the rows the
  network trains on. The inner loss then rewards recall, and the fit runs on,
  often to the cap. No number is inflated, because the folds and the holdout keep
  the copies together. But the run is much slower (minutes where the same rows
  written once took seconds), and `not_converged` can name configurations where a
  larger `max_iter` would not help. Remove the repeats, or leave the network out,
  on such a table.
- **One extreme target value** in a regression takes the network's
  standardisation with it: the deviation of every fit that holds that row is
  huge, and the network learns little of the other rows. `extreme_value` and
  `largest_row_dominates` name the value and the row; look at them before
  reading a network's headline.
- **Few rows of a class in a fit.** The inner tenth is drawn within each class. A
  class with one row in a fit makes that fit fail, and so its configuration. A
  class of a few rows may have none in the inner tenth, and the fit goes ahead
  without it there. Where a fold trains on a handful of rows (see "When the folds
  cannot choose"), every network configuration fails; with the network alone the
  run stops with `all_models_failed`.
- `--models` is given once on the command line; a second one is refused.
- The network is slower than the other families. The example above took about
  13.5 seconds on one thread of a two-core machine, against about 2.4 seconds for
  `--models linear` alone. A full-profile run of the network alone took about 25
  seconds on 1,500 rows by 20 columns, and about 90 seconds on 20,000 rows by 20
  columns there.

## Setting a model's parameters

`params` sets the parameters of the models that run. Each parameter takes one
value, several, or a range, and **every combination runs**. `folds` says how many
cross-validation folds compare them.

```
python -m predictable_professor profile --data examples/customers.csv --target churned --no-time-order --no-entities --models boosting,svm --param boosting.max_iter=50:150:50 --param boosting.max_leaf_nodes=3,7 --param svm.C=0.1:100:x10 --folds 10 --out runs/customers_tuned
```

The same in Python:

```python
from predictable_professor import profile

result = profile("examples/customers.csv", "churned", time_col=False, group_col=False,
                 models=["boosting", "svm"], folds=10,
                 params={"boosting": {"max_iter": {"min": 50, "max": 150, "step": 50},
                                      "max_leaf_nodes": [3, 7]},
                         "svm": {"C": {"min": 0.1, "max": 100, "times": 10}}})
print(result.models[["config", "params", "cv_mean", "chosen"]])
```

That is three times two settings of boosting and four of the support vector
machine, each fitted on ten folds:

```
task: classification (rule), scheme: random
rows: 400 loaded, 297 training, 100 holdout
headline: roc_auc 0.766059 with svm-1; baseline chance 0.5; skill 0.532118
setting: C 1.0 (one of 4 tried for svm)
interval (95%, bootstrap_rows): score 0.663827 to 0.860864
interval on skill: 0.327653 to 0.721728
p-value: 0.000999001 (1000 shuffles)
rests on (columns whose skill falls by at least 0.197038 shuffled): 'support_calls' 0.236806
warnings: 3
  date_column_undeclared [signup_date]: 'signup_date' looks like a date and is excluded (time_col=False). Pass it as time_col for a time-ordered split. Random split: this number is optimistic if the rows are ordered in time or one entity appears on many rows.
  default_family_left_out: models leaves out linear, forest, of the full profile's default families (linear, forest, boosting). The headline measures fewer kinds of model than the tool's default, and a low score from it says less.
  small_holdout: Small holdout: the rarer class has 36 holdout rows (fewer than 50); the score is uncertain.
wrote profile.json and predictions.csv to runs/customers_tuned
```

**The ways to give a value.**

| You want | In Python | On the command line |
|---|---|---|
| one value | `{"C": 10}` | `svm.C=10` |
| several | `{"C": [0.1, 1, 10]}` | `svm.C=0.1,1,10` |
| a range, adding a step | `{"n_estimators": {"min": 100, "max": 500, "step": 100}}` | `forest.n_estimators=100:500:100` |
| a range, multiplying | `{"C": {"min": 0.01, "max": 100, "times": 10}}` | `svm.C=0.01:100:x10` |
| a word, true or false, or none | `{"kernel": "linear"}`, `{"fit_intercept": False}`, `{"max_depth": None}` | `svm.kernel=linear`, `linear.fit_intercept=false`, `forest.max_depth=none` |
| the layers of a network | `{"hidden_layer_sizes": "64x32"}` | `network.hidden_layer_sizes=64x32` |

A range holds both its ends when a whole number of steps fits: 0.1 to 0.5 by 0.1
is five values. Where a parameter takes both a count and a share, a whole number
is a count and a number with a point is a share: `max_features` of `1` is one
column, and of `1.0` all of them.

**What runs.** A model you set at least one parameter of runs the combinations you
gave and none of its usual settings; the parameters you leave out take their
defaults. A model you set nothing of runs its usual settings, as ever. Ten values
of one parameter, five of another and ten folds are 500 fits: at most 200 values
for a parameter and 1,000 settings in a call are taken.

**The headline is still an honest one.** However many settings you ask for, the
folds choose among them, inside the training rows, and the chosen one alone is
scored on the holdout, once. So:

- compare settings **inside one call**, as a list or a range. Running the tool
  again with another value because the headline was low, and keeping the best, is
  choosing on the holdout: that headline is too high.
- the `cv_mean` of the best of many settings is flattered by the choice. The
  headline is not.
- more settings do not promise a better headline. On a table of noise with 60
  settings the honest headline was −0.02 on average, and the best of the 60 on the
  holdout would have claimed 0.13.

**`folds`,** a whole number from 2 to 20, is 5 when you say nothing. More folds
train each fit on more of the rows and compare the models more steadily, for more
time. Under time order they differ: each fold trains on the rows before those it
is scored on, so the first of many folds train on few. It changes neither the holdout nor what the leak screen reads, so two runs
that differ in it are scored on the same rows. With a rare class, or few entities,
many folds leave some without a class or too few entities to form: the first is
named (`fold_not_scored`), the second stops the run.

**Every parameter there is.** The list, with each one's default, what it takes and
a line on what it does:

```
python -m predictable_professor params
python -m predictable_professor params --family svm
```

or `predictable_professor.model_params()`, a DataFrame. Those most often tuned:

| Model | Parameters |
|---|---|
| `linear` | `alpha` for a number (larger is a stronger penalty; 0 is a plain straight line), `C` for classes (smaller is stronger) |
| `lasso` | `alpha` for a number, `C` for classes |
| `tree` | `max_depth`, `min_samples_leaf`, `max_features` |
| `forest` | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| `boosting` | `learning_rate`, `max_iter` (the number of trees), `max_leaf_nodes`, `max_depth`, `l2_regularization` |
| `svm` | `C`, `gamma`, `kernel`, `epsilon` for a number, `max_rows` |
| `network` | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `activation` |

They are scikit-learn's parameters under scikit-learn's names, but for
`svm.max_rows`, which is the tool's. The seed, the threads and the iteration cap
of a run are its own arguments and not on the list.

**Errors.** Before the table is read, an `input_error` says what is wrong and what
would be right: a parameter the model does not have, a value it does not take, a
range that is upside down, a model that does not run, too many settings. A
parameter that belongs to the other task (`alpha` of `linear` in a classification)
stops the run as soon as the task is known. A combination scikit-learn itself
refuses is one failed row of the models table, named by `model_failed`, and the
rest run.

**What is recorded.** `input.params` holds every value that ran, `input.folds` the
number, and each row of `models` its own setting and its score on every fold.

`forecast` takes `params` and `folds` too: see "Predicting ahead".

## Predicting ahead

`forecast` predicts the next values of a column of numbers, as many rows ahead
as you ask for, 1 to 60, and measures how good such predictions were on the
latest quarter of the series.

```powershell
python -m predictable_professor forecast --data examples/shop_sales.csv --target sales --time-col month --steps 6 --out runs/shop
```

```
120 rows, monthly, season 12; 30 held out
  skill 0.504601 with sarima-5: not clearly better than the best simple guess
  step 1 2026-01-01: 182.193 (174.129 to 188.028)
  step 2 2026-02-01: 185.804 (178.629 to 190.434)
  ...
```

The same call gives the same numbers on one machine. On another processor the last
digit of a SARIMA forecast can differ.

From Python:

```python
from predictable_professor import forecast

result = forecast("examples/shop_sales.csv", "sales", "month", steps=6)
result.forecast     # one row per step: time, forecast, low, high, simple
result.steps        # the skill and the typical error at each step
result.backtest     # every prediction made on the held-out quarter, and what happened
result.models       # every configuration tried, with its score on the folds
result.warnings
```

**No one model predicts ahead best.** On 29 public series SARIMA was best on 12,
a linear model on 4, the forest and the network on 2 each and boosting on 1, and
on 8 none beat a simple guess. So the tool tries several on your series and
chooses by how they did inside the training rows. By
default it runs `linear`, `forest`, `boosting` and `sarima`; `--models` names
others: `lasso`, `tree`, `svm` and `network`. `sarima` is
[statsmodels'](https://www.statsmodels.org) and is a model of `forecast` only. So
is `predalpha`, a model for prices that runs only where you name it: see
[How far a price will move](#how-far-a-price-will-move).

**Skill is measured against the best simple guess,** step by step: the last
value, a straight line on, the average, the same time last season, or that plus
the trend. 0 is no better than the best of them, 1 is perfect. Many real series,
prices above all, cannot be predicted better than by their last value. Then the
result says `no`, with a warning, and the forecast is not to be relied on.

| `beats_simple_guess` | Means |
|---|---|
| `yes` | the 95% interval of the skill lies above 0; it needs a holdout of at least four times the steps |
| `unclear` | the skill is above 0, but the holdout is too short or too varied to be sure |
| `no` | no model did better than a simple guess |

**`low` and `high`** come from the errors made on the held-out quarter at that
step, and are meant to hold four in five of the values that come. Where the
holdout is short beside the steps they are wider, because it says less. They are
a guide, not a guarantee: on made-up series whose next values were kept back they
held 75% to 96% (59% to 90% of a series that grows by a share of itself).

**`simple`** beside them is what the best simple guess says: the value to use where
the result says `no`.

**Your own settings.** `params` and `folds` work as they do for `profile` (see
"Setting a model's parameters"), and SARIMA's orders are parameters like any other:

```
python -m predictable_professor forecast --data examples/shop_sales.csv --target sales --time-col month --steps 6 --models sarima --param sarima.p=0:2:1 --param sarima.q=0:2:1 --folds 4 --out runs/shop_tuned
```

```
120 rows, monthly, season 12; 30 held out
  skill 0.504601 with sarima-4: not clearly better than the best simple guess
  setting: (1, 1, 1)(0, 1, 1) with a season of 12 (one of 9 tried for sarima)
  step 1 2026-01-01: 182.193 (174.129 to 188.028)
  ...
```

Those are nine SARIMAs, (p, 1, q)(0, 1, 1), over four folds. The orders you leave
out are those of its first usual setting: (0, 1, 1)(0, 1, 1) with a season, (2, 0, 1)
without. There are 3 folds unless
you say otherwise; a short series has room for fewer, and `fewer_folds` says how
many ran. `python -m predictable_professor params --forecast` lists every parameter,
PredAlpha's among them.

### What it needs

- **A time column** (`--time-col`) with one row for each timestamp, and at least
  40 rows. A step is one row. The more steps, the more rows: 60 rows allow 6
  steps, 144 allow 27. It uses the latest 3,000 rows.
- **Dates** are read and written on the table's own clock: midnight in London is
  the start of a day there. `forecast.json` names the time zone, if the column has
  one. Months may be written `202311`, days `20231130`.
- **A season**, if there is one, is worked out from the dates: 12 for months, 4
  for quarters, 7 for days, 5 for business days, 52 for weeks, 24 for hours.
  `--season 12` says it yourself, `--no-season` says there is none.
- **Up to five series.** A table is one series unless `--group-col` names the
  column that tells them apart (a share, a shop). Each is predicted on its own:
  its own split, models, skill and forecast. A column left out as a suspected leak
  in one of them is left out for all. More than five stop the run.

### The other columns

Every model but SARIMA is tried twice, on the past values alone and with the
table's other columns, so the models table shows whether they helped. A column
is read only as it stands on the row a forecast starts from: in the example,
this month's `adverts` may tell next month's sales, and next month's `adverts`
are never used.

A column that already holds a later value of the target (tomorrow's price beside
today's), or a later change of it (tomorrow's return), is excluded as a suspected
leak and named. One that holds only a part of what comes, such as an average
centred on its day, is kept; where the forecast then rests on the columns, the
`columns_decide` warning names them and asks whether each was known on its day.
The tool cannot see that a column was filled in or corrected after its date: leave
such a column out with `--role COLUMN=excluded`.

### The files

| File | Holds |
|---|---|
| `forecast.csv` | the forecast: series, step, time, forecast, low, high, and the best simple guess |
| `backtest.csv` | every prediction made on the holdout, what happened, and the best simple guess |
| `forecast.json` | the whole result: skill and errors at each step, the models, the columns, the warnings |

## How far a price will move

Which way a price goes tomorrow can hardly be predicted. How far it goes often can,
a little: calm days follow calm days, and storms follow storms.
[PredAlpha](https://pypi.org/project/predalpha/) is a model built for that, and
`forecast` has it as the family `predalpha`. **It runs only where you name it:** it
is for prices and it predicts one row ahead, so it is in no default set.

```powershell
python -m predictable_professor forecast --data examples/share_price.csv --target close --time-col day --models linear,predalpha --out runs/share
```

```
2000 rows, business days, season 5; 500 held out
  skill -0.000514081 (95%: -0.00266116 to 0.00128885) with last_value: no better than the best simple guess
  step 1 2025-09-01: 59.01 (57.34 to 60.43)
  how far (predalpha), next row: skill 0.0567532 (95%: -0.00662584 to 0.128202): not clearly better than the best simple guess
    expected size 0.59646%; nine in ten between 58.2435 and 59.7695; its range held 89.4% of the held-out rows
  ...
```

`examples/share_price.csv` is a made-up price with calm spells and stormy ones. The
first three lines are the forecast as ever: nothing beat the last value, as with
most prices. The last two are what `predalpha` adds.

- **It competes like any other model** for the next value, and further ahead by
  carrying its expected change on. On prices it will mostly tie with the last value.
- **How far** is measured for the next row only, whatever `--steps` is. Every
  held-out row is predicted from the row before it. Skill is 1 minus the squared
  error of the size PredAlpha expected over that of the best of five simple guesses
  of size: the size of the last change, the average of the latest 20, of the latest
  250, of all, and an average in which older rows fade. The verdict is `yes` only
  where the whole 95% interval is above 0, as for the forecast itself.
- **Its own range** is made to hold nine rows in ten, and the result says what
  share of the held-out rows it did hold. It widens in a storm and narrows in a
  calm, which the forecast's own `low` and `high` do not. Those stay what they
  were, whichever model is used.
- **The gain is small.** Here the skill is 0.06 and not clearly above 0. A good
  simple guess of size is hard to beat, and the result says so when it is not
  beaten.

```python
from predictable_professor import forecast

result = forecast("examples/share_price.csv", "close", "day", models=["linear", "predalpha"])
result.how_far                            # one row per held-out row: change, size, low, high
far = result.to_dict()["series"][0]["how_far"]
far["skill"], far["beats_simple_guess"]   # the size against the best simple guess
far["inside"]                             # the share of held-out rows its range held
far["groups"]                             # the rows in fifths by the size expected
far["next"]                               # the next row: expected change, size, low, high
far["evidence"]                           # PredAlpha's own pots: direction and size
```

What to know before using it:

- **Changes, not values.** A column that is above zero throughout its training rows
  is read by its percentage changes, any other (a spread, a yield change) by its
  plain differences. `far["change"]` says which.
- **326 rows at least.** PredAlpha says nothing until it has seen more than 120
  changes, and it must have spoken before the models are compared. On a shorter
  series it is left out, the models table says why, and there is no `how_far`.
- **It learns as it goes,** through the held-out rows too. Each forecast is still
  made from earlier rows alone, but the other models are fitted once, before the
  held-out rows begin, so the comparison of values is not quite like for like.
- **The other columns are not given to it,** and each series is read on its own.
- With `predalpha` named, a fourth file is written, `how_far.csv`, and
  `forecast.json` holds `how_far` for each series.
- **PredAlpha is early research. Nothing here is investment advice.**

## Validation schemes

Say `--time-col` (or `time_col="COLUMN"`) whenever row order carries meaning: rows
are recorded over time, or the target can drift, trend or be autocorrelated.
The tool never guesses a time column, and it never assumes that the rows are
ordered in time.

- **Random scheme** (`--no-time-order`, or `time_col=False`). A quarter of the rows are drawn at random
  as the holdout, stratified by class for classification. Five folds are shuffled
  from the seed. Use it for independent rows. Its result is optimistic if rows
  are ordered in time or one entity appears on many rows; `validation.caveat`
  says so. When one entity appears on many rows, name its column (see
  "Entities"); the scheme then becomes `grouped`.
- **Time-ordered scheme** (`--time-col` given). The holdout is the latest whole
  timestamps that together hold at least a quarter of the rows; rows sharing a
  timestamp are never split. `--gap N` removes the N timestamps just before the
  holdout from training, to keep near-term information out. Training is cut into
  six contiguous blocks, and each fold validates on the next block. The time
  column must be a datetime column, a numeric column, or text in ISO 8601 with
  the year first (`YYYY-MM-DD`, optionally with a time). The fraction of a
  second may have one to nine digits; ten or more raise `time_column_invalid`.
  A whole-number time column with values above 2**53, such as nanoseconds since
  1970, is compared exactly, so every distinct value is its own timestamp.
  Anything else, such as
  `25/01/2024`, raises `time_column_invalid`: the tool never guesses between
  day-first and month-first, so convert the column first.

### Baselines under time order

Under the time-ordered scheme a regression is always scored against two baselines,
the training mean and the previous value, so a trending target is not scored only
against the training mean. Both are reported in `baselines`. The one with the lower
error on the holdout is the headline baseline, and a tie goes to the training mean.

The previous value of a row is the mean target of the timestamp before it, that is,
the timestamp `gap + 1` distinct timestamps earlier. With one row for each timestamp
that is simply the row before. When a timestamp repeats, all of its rows share that
one previous value, so a repeated row does not change the baseline. This holds with
or without repeated timestamps.

With an entity column the previous value is each entity's own (see "Entities").
With `--no-entities` and repeated timestamps, a panel whose rows share timestamps
may still get the `autocorrelated_panel_target` warning. That warning names the
baseline the run used. If the rows are several series, such as one per customer or
per device, declare the column that names each series with `--group-col` (or
`group_col="COLUMN"`), so that each series is scored against its own previous value
and no series is split across the holdout.

### Statements a caller should read

Three parts of the output say when one row or one value decides the result.

- **`largest_row_share` and `largest_row`.** For a regression, these report the
  share of the squared error that the single largest row carries, and that row, for
  the model and for the baseline. They appear in `headline` (on the holdout), in
  `cv` (over the selection folds, for the chosen configuration and for the headline
  baseline), and for every configuration in `models`. The share is taken of the
  squared errors, not of the absolute errors. When one row carries more than half of
  the squared error, the warning `largest_row_dominates` is raised, once for each
  of the statements above one half. The score, the skill and the choice of model keep
  that row. The statement tells the caller that the result rests on one row.
- **`extreme_value`.** This warning names a value that is far outside all the other
  values of its column: a numeric feature, or a regression target, whose gap to the next
  value inward is more than 30 times the spread of the ten distinct values after it.
  Typical cases are `-999` or `999999` standing for a missing value in a column that
  otherwise runs from about 1,000 to 100,000. The value is used as it is, and the
  score, the skill and the choice keep it. The remedy is to write an empty cell where
  the value means "missing": empty cells are handled inside each fold, and the rows
  are then counted in the usual way.

### What the headline rests on

Every feature is shuffled once on the holdout, to ask how much the headline
depends on it. On each run that finishes, each feature's record in `columns`
holds three numbers:

- **`shuffled_score`**: the chosen model's score on the holdout with that
  feature's holdout values shuffled among the holdout rows. It is the mean of five
  shuffles, drawn from the seed. Nothing is refitted: the same fitted model scores
  the shuffled rows.
- **`shuffled_skill`**: the skill of that score, against the same headline baseline.
- **`skill_fall`**: `headline.skill` minus `shuffled_skill`, how far the headline
  falls when the feature's holdout values are shuffled. It can be negative, and it is
  `null` where `headline.skill` is.

`headline.rests_on` lists the features whose `skill_fall` is at least
`headline.rests_on_floor`, at most five of them, largest fall first. The floor is the
larger of 0.05 and the half-width of the skill interval (or of a bootstrap of the holdout
rows, where the skill has no interval). The console summary prints this list. An empty
list means that no feature's shuffle lowers the headline by the floor.

Copies of one another share one fall. Two columns are copies when, as the models
receive them, they are the same column within 1e-9, or one is the other's negation.
So a column that is a straight-line rescaling of another (`2 × f + 3`) is a copy of it,
and a text column whose levels are only renamed is a copy of the column. Copies are
shuffled together, so they show the same three numbers. Two columns that carry the same
information without being copies each show less than they share: shuffling one leaves
the other to carry the signal, so each can fall below the floor while together they
carry the headline.

A model that cannot predict a shuffled matrix leaves that feature's three keys `null`,
with a `shuffled_score_not_computed` warning naming it, and the run finishes.

**`near_perfect_headline`.** When `headline.skill` is 0.98 or more, the run raises
one `near_perfect_headline` warning. It changes no number and excludes no column. It
names each column of `headline.rests_on` and asks whether that column is known before
the outcome. An easy table carries it too, so a near-perfect headline on an easy table
should prompt the caller to check each named column: if one is recorded after the
outcome, or is a copy of it, the headline is not a prediction. When the list is empty,
the warning says that no column's fall reaches the floor.

**`holdout_far_above_quarter`.** Under time order, when the holdout holds half of the
rows or more, this warning is raised once. Whole timestamps made the holdout far more
than a quarter of the rows, so the score rests on a short, late stretch of the table.
Its message gives the holdout rows and the rows split. The random and grouped schemes
do not raise it.

### When the folds cannot choose: `selection_not_made`

The choice between configurations is made on the five folds inside the training rows.
With an entity column, the folds are whole entities, and one entity can hold nearly
all the training rows. When some fold then has fewer than 50 training rows and fewer
training rows than validation rows, the folds cannot make a choice. The run still
scores and reports every fold, but makes no choice: the configurations are taken in
their own order, the first one is the chosen one, and the warning `selection_not_made`
says so. The fallback for a configuration that fails after the choice follows the same
order. The headline is then the score of a configuration chosen by order rather than
by the folds, so it rests on that choice and not on the evidence.

### What the leak screen does

Before the models are fitted, each feature is read on its own against the target, on
the training rows only. A column that predicts the target almost perfectly is excluded
as a suspected leak. The reading does not depend on the column's scale: a copy of the
target multiplied by a large or small factor is excluded in the same way as an exact
copy. Under time order a copy of a trending target is excluded too, while the lag of
that target, which is a legitimate feature, stays.

The `strong_single_column` warning is the weaker tier. It names a column that predicts
the target strongly but is kept as a feature, so that the caller can check it is known
before the outcome. A column gets it in either of two ways:

- its single-column skill, with every row scored, is at least 0.90 (the exclusion line
  is 0.98: a column at or above it is excluded instead); or
- for a numeric column of a regression whose skill is below 0.90, the column follows
  the target's order: between at most 10% of neighbouring training rows, the target
  moves the other way, and the target does not follow its own previous value as
  closely. A steadily rising target, or a running total, does not raise it this way.

The warning excludes nothing. It asks the caller to read that column first. With
three or more classes it has a third form, for a column that tells one class from
the rest (see "Three or more classes").

For a column you know is legitimate, such as one recorded before the outcome, name it
as a feature with `roles` (see "Overriding a column's role"): it stays a feature, and
a `leak_screen_overridden` warning records the screen's verdict.

### Dates written as whole numbers

A column in which every value is a whole number that reads as a calendar date
written `YYYYMMDD`, with years from 1900 to 2100 and at least two distinct values,
is treated as a date column. It is excluded with the reason `datetime`. Under
`--no-time-order` (`time_col=False`) that exclusion is named by a
`date_column_undeclared` warning, and the split is random. The same column can be
the time column: name it with `--time-col`, and the rows are ordered by its
numbers. The rule covers a whole-number column, a float column whose only gaps
are empty cells, and text of eight digits.

Dates written this way are read only in the `YYYYMMDD` form. A day count, a `YYYYMM`
month, and a date with its hour written `YYYYMMDDHH` are not seen as dates; see Limits.
A column of codes that is misread as dates (batch numbers that happen to read as
`YYYYMMDD`) can be forced in as a numeric feature with `roles` (see "Overriding a
column's role").

**A value that is no date.** A date column often holds a value that is not a date,
such as `99991231` for an open end or `0` for none. Such a value does not switch the
rule off. The tool judges the column by its distinct values, not by its cells, so a
value that is no date counts once, however many rows hold it. The column is still a
date column when at least two distinct values read as dates and the values that are
no date are few beside them. A column in which more than about one distinct value in
ten is no date is read as a number again, and is then no longer treated as a date.

As the time column, a value that is no date stops the run with `time_column_invalid`.
The message names the value and the rows that hold it. The tool never reads such a
value as a number and never drops it on its own. To go ahead, either empty those
cells, in which case those rows are dropped as having no time value and counted in
`rows`, or write the date.

### Entities

An entity is the unit that a group of rows belongs to: a customer, a patient, a
device, or one series of a panel. Name its column with `--group-col` (or
`group_col="COLUMN"`) when one entity appears on more than one row. What happens
next depends on whether there is a time column.

- **With no time column** (`--no-time-order`), the rows of one entity stay
  together: all of an entity's rows are on one side of the holdout, and all are in
  one fold. The scheme is `grouped`. The interval on the score is drawn by
  resampling whole entities, and there is no p-value, because shuffling rows
  assumes they are independent. With fewer than 30 entities in the holdout there
  is no interval, and the reason is printed. Under the fast profile the cap keeps
  whole entities.
- **With a time column**, the split is by time as before, and each entity has its
  own previous value as a baseline for regression, in the headline and in the
  leak screen. So a series is scored against its own past, not against the
  training mean of every series.

Pass `--no-entities` (or `group_col=False`) to say that no row belongs to one
entity. Leaving the entities unsaid stops the run with `entities_undeclared`.

**The grouped holdout holds a quarter of the rows, and no more than it must.**
Entities join the holdout while it stays under a quarter of the rows. The smallest
entity that would complete the quarter is taken as well, and every entity the
holdout can spare goes back to training. So the holdout holds at least a quarter,
and less than a quarter plus one entity. For classification this is done for the
entities of each class, an entity counting with the class most of its rows hold
(see "Three or more classes" for a tie).

**Large entities.** An entity that holds a quarter or more of the rows it is drawn
among is named by a warning:

- `large_group_kept_in_training` means the smaller entities fill the quarter, so
  the entity is kept in training and is never held out. The headline does not test it.
- `large_group_is_holdout` means the smaller entities cannot fill a quarter, so this
  one entity is the holdout, and the headline rests on it alone.

### Copies of holdout rows

A holdout row has a copy when some training row has the same value in every
feature column and the same target. Columns left out of the features (an
identifier, a date, a suspected leak) play no part, so two rows that differ only
in those are copies. Under the random scheme the tool counts the holdout rows
that have a copy, and reports the count in `validation.n_holdout_copies` and
its share of the holdout in `validation.holdout_copy_share`. The count is always
reported, even below the rule.

The rule, which applies only under the random scheme:

- when more than 1% of the holdout rows, and at least 10 of them, have a copy,
  the run stops before any model is fitted, with `holdout_copies_in_training`
  (exit code `3`, and no files written);
- with `--duplicates keep` (or `duplicates="keep"`) the run goes ahead anyway,
  and the output carries one `holdout_copies_kept` warning saying the headline
  may be inflated;
- below the rule, the run goes ahead with no warning.

The default is `--duplicates error`. Which answer to the stop fits depends on
what the repeated rows are:

- **`keep`** when the repeated rows are different cases that happen to look
  alike, as in a table of a few categorical columns, such as a survey with a
  handful of answers, where many people give the same answers. The warning is
  then the honest record that the headline may be inflated.
- **`group`** when the repeated rows are one case recorded more than once.
- **Remove the rows** when the repeats are errors, such as a record loaded twice
  by a bad export and carrying no information of its own.

`--duplicates group` (`duplicates="group"`) keeps together the rows that agree in
every feature column, whatever their target, so that no combination of feature
values is on both sides of the split or in two folds of the training rows. The
target plays no part in forming those sets: two rows that agree in every feature
but differ in their target are kept together too. The sets then follow the
grouped holdout rules above, including the large-entity warnings. The count
`validation.n_rows_same_features` reports the rows that agree with another in
every feature column, and the warning `same_features_grouped` says how many there
are. It applies with no time column. Under the time-ordered scheme the rule does
not apply.

**What the headline measures under `group`.** Under `group` no combination of
feature values is on both sides of the split, so the held-out rows are combinations
the training rows do not contain. The headline then measures whether a combination
of feature values the model has not seen can be predicted. It does not measure how
well the model predicts a row like one it has already seen. On a table of a few
categorical columns, where many rows share one combination, this can give negative
skill where `keep` finds signal. Negative skill there is not evidence that the
target is unpredictable; run the table with `keep` as well and read the two together.

**A column the leak screen removes can leave copies.** Under `group`, when the leak
screen excludes a column, the rows are then grouped on the features that are left.
If one held-out row then agrees with a training row in every feature that is left,
the run stops with `holdout_copies_in_training` and names the column. There is no
threshold for this stop: one such row is enough. Remove that column from the table
and run again.

Under the time-ordered scheme the copies rule does not apply. Both fields are
`null`, and `duplicates` has no effect.

**What is detected, and what is not.** A copy is detected only when a row agrees
with another in every feature column and in the target. A copy that differs in
any feature column (an added column, a batch number, a small change to a value)
is not detected in this version, and the run treats those rows as different rows.
When you know which rows belong together, name their column with `group_col`
(`--group-col`); that is the control.

## Profiles

- `full` (default): 18 model configurations across three families (linear,
  random forest, gradient boosting), five-fold cross-validation inside the
  training rows, 1,000 resamples for the interval and p-value. With `models` it
  can also run the lasso, the single decision tree, the support vector machine
  and the neural network, or fewer families (see "Choosing the models"), and with
  `params` and `folds` other settings and another number of folds.
- `fast`: two configurations (a linear model and a single decision tree), no
  grid, 200 resamples, and a cap of 2,000 usable rows. Under the random scheme
  the 2,000 rows kept are drawn at random from the seed; under the time-ordered
  scheme they are the most recent whole timestamps whose rows together number
  at most 2,000. The rows left out are counted in `rows`. Use it to look at a
  table quickly. Under the time-ordered scheme with a wide panel, the cap can
  leave too few timestamps for the split: that raises
  `fast_profile_too_few_timestamps` when `full` would get past that point, and
  otherwise the error `full` would raise. Use `full` then.

  Under either scheme, when the cap leaves fewer than 100 rows, or fewer than
  10 of a class, the error is `fast_profile_too_few_rows`, but only when `full`
  would run past that point; otherwise the error `full` would raise is raised.
  Use `full` then.

  With an entity column and no time column (see "Entities"), the fast profile's cap
  keeps whole entities, and it always keeps an entity that holds a quarter or more
  of the usable rows. The smaller entities are taken in an order drawn from the seed.
  When an entity is larger than the cap of 2,000 rows, or the entities that must be
  kept do not fit under the cap together, the run stops with
  `fast_profile_group_too_large` and names the full profile. Use `full` then. If
  `full` would stop too, its own error is raised.

## What it measures, and what it does not

It measures how well these model families did on this table, under this
validation scheme, on rows they had not seen. It reports that against a baseline:
for classification, chance (AUC 0.5); for regression, the training mean, or the
previous value under time order. Skill is `2 × AUC − 1` for classification (with
three or more classes the AUC is the mean of each class's AUC against the rest)
and `1 − MSE ÷ baseline MSE` for regression; for regression it has no value when the
baseline's error is zero (see above).

It does not:

- prove that a target cannot be predicted when skill is low; the families may
  simply be wrong for the problem, and fewer of them run when `models` leaves
  some out;
- prove cause when skill is high;
- detect look-ahead inside your own features (a feature built from future
  information is invisible to it);
- compare classification skill with regression skill, which are on different
  scales;
- guarantee its intervals. They are approximate: they tend to be too narrow
  when the holdout is short and, under the time-ordered scheme, when errors are
  correlated in time;
- read text identifiers faithfully when loading a CSV: pandas may drop leading
  zeros. Pass a DataFrame if the types matter;
- pick the time column or the entity column for you, or guess day-first versus
  month-first dates;
- detect a copy of a row that differs in any feature column. See "Copies of holdout
  rows": the control for rows that belong together is `group_col`.

Negative skill means the models did worse than the baseline on the holdout. Read
it as no evidence of predictability, not as a finding.

These sentences are written to `limitations` on every run, in this order:

1. Predictability here means how well these model families did on this data under this validation scheme.
2. Low skill is not proof that the target cannot be predicted.
3. High skill is not proof of cause.
4. A random split is optimistic when rows are ordered in time or one entity appears on many rows.
5. Look-ahead inside the caller's own features cannot be detected.
6. Classification skill and regression skill are on different scales and are not comparable.
7. A CSV file is read with pandas' types, so text identifiers can lose leading zeros; pass a DataFrame to control the types.
8. Intervals are approximate: they tend to be too narrow when the holdout is short and, under time order, when errors are serially correlated.
9. Negative skill means the models did worse than the baseline on the holdout; read it as no evidence of predictability.

## Limits

These limits are stated plainly. Each one is something the tool does not check.

- **Day counts, `YYYYMM` and `YYYYMMDDHH` are not seen as dates.** A column of days
  counted from an origin, of months written `YYYYMM`, or of dates with the hour
  written `YYYYMMDDHH`, is read as a number. It is not excluded as a date and is not
  warned about as one. To order rows by such a column, name it with `--time-col`,
  where it is compared as the numbers it holds.
- **Period labels are not seen as dates.** A label such as a week or a quarter
  (`2024-Q1`, `2024W05`) is text the tool does not parse. It is not excluded as a
  date and is not warned about as one. As the time column it stops the run with
  `time_column_invalid`, because only ISO 8601 with the year first is read as a date.
  Convert such a column to dates first, for example the first day of each period.
- **A column of dates with more than about one distinct value in ten that is no date
  is read as a number again.** The rule for a date column counts distinct values, so
  a value that is no date, such as `99991231`, counts once however many rows hold
  it. When more than about one distinct value in ten is no date, the column is not
  treated as a date column, and its values are compared as the numbers they are.
- **Entities are questioned only by one warning.** With `group_col=False`, the only
  check on whether rows belong together is `autocorrelated_panel_target`. It is
  raised only for regression under time order, with repeated timestamps, when the
  per-timestamp mean persists from one timestamp to the next. It names the baseline
  the run used, and it tells the caller to declare `group_col` if the rows are
  several series. On a short panel it often does not fire: about half of panels of
  8 timestamps raise no warning. A panel that is not warned of may still have one
  entity's rows on both sides of the split. Name the entity column with `group_col`
  whenever one entity has more than one row.
- **A coded copy of a target with few bands is a weaker column, and is only warned about
  or named.** A regression target cut into six to eight bands, with the bands as a text
  or a numeric code, is raised with a `strong_single_column` warning. Four or fewer bands
  read like an honest column of that strength: they are not warned about, and they appear
  only in `headline.rests_on` when they lift the headline. Sixteen or more bands are
  excluded under the random scheme. Beside entities, a coarse copy can be excluded on
  some tables and only warned about on others.
- **Under time order a coded copy of a wandering target can be neither excluded nor
  warned about.** The latest rows hold band codes the earlier rows never did, so the
  screen sees no level it has learned. On such a target a coded copy of up to eight bands
  is mostly neither excluded nor warned about. It can still show in `headline.rests_on`, or
  lower the headline when the holdout's levels differ from the training rows'. Check the
  `headline` and `rests_on` before trusting the score.
- **A noisy copy of the target is not always excluded under time order.** Under time
  order a copy of the target with noise of more than about 1% of the target's spread
  is not detected as a leak, so the column can be kept as a feature. A copy with more
  than about 1% of its cells altered is named by a warning but not excluded. Read a
  `strong_single_column` warning on such a column before trusting the score.
- **A whole-number measure in a table sorted by it is taken for an identifier.** A
  column of distinct whole numbers in a table that is sorted by that column looks
  like an identifier, so it is excluded as one. Check the column's record in `columns`,
  and if it is a measure, name it as a feature with `roles` (see "Overriding a column's
  role"); without that, do not read the result as having used it.
- **A sentinel that is not far outside its column is not named.** `extreme_value`
  names a value only when it is far outside all the other values of its column. A
  sentinel such as `-999` in a column that runs from 1,000 to 100,000 is not far
  enough out, and no warning names it. It is used as it is. Where a value means
  "missing", write an empty cell instead.
- **No check looks for a column whose levels are series of their own.** A feature
  that identifies a series under another name (a column holding one value per
  series, for instance) is not recognised as an entity column. A model can learn
  each series from it, and a series can be on both sides of the split without
  any warning. Name the entity column with `group_col` instead.
- **Small tables under `duplicates="group"` give no interval.** The interval needs
  at least 30 units in the holdout, and under `duplicates="group"` each unit is a
  set of rows that agree in every feature. A table with about 30 distinct
  combinations of feature values, or fewer, gives no interval, and so may a larger
  one whose holdout holds fewer than 30 such sets. The reason is printed.
- **A copy that differs in any column is not detected.** Rows that differ in an
  added column, a batch number or a value changed by any amount are treated as
  different rows, and no copies warning is raised for them. Name the column that
  groups rows that belong together with `group_col`.
- **With three or more classes the headline is an average, and can hide classes
  that cannot be told apart.** One easy class can lift the mean while the others
  cannot be told from one another, and no warning is raised for it.
  `headline.class_scores` and the summary's `per class:` line show it only in
  part. Each class is scored against all the rest, so when the easy class is the
  commonest, two classes that cannot be told from one another still score well:
  each is easy to tell from the rest. Measured on tables with an easy class of 60%
  of the rows and two classes drawn alike: class skills of 0.39 to 0.89 for the
  two, and about nothing when they are scored against one another, which the tool
  does not report. When the easy class is rare the class scores do show it. If two
  of your classes matter against each other, profile the rows of those two alone.
- **A rare class counts as much as a common one.** Its noise shows in the
  headline's interval.
- **Class scores carry no interval.**
- **There is no upper limit on the number of classes.** Boosting fits one tree per
  class in each iteration, so the full profile's time grows with the number of
  classes.
- **A column that separates one class cleanly is warned about, not excluded,**
  whether it is honest or a leak.
- **A numeric target of 3 to 20 values needs the caller's declaration.** Under
  `task="auto"` it stops with `task_ambiguous`.
- **The override of a column's role has limits.** Of the rules that need no target,
  `roles` can overrule only the rule for dates written as whole numbers and the
  whole-number identifier rule (a nearly all-distinct text column is then refused as
  free text), and it can overrule the leak screen. It declares no kind and gives no
  column the role target, time or group. A column of codes forced in is a number to
  the models.
- **An identifier forced in can hide repeated rows.** The run goes ahead where it would
  have stopped for copies, with one `copies_rule_bypassed` warning; its headline is in
  part recall of rows the model has seen.
- **A headline from a narrowed list says less when it is low**
  (`default_family_left_out`).
- **The best headline of several calls is chosen on the holdout,** whether they
  differ in `models`, in `params` or in `folds`. The tool cannot see an earlier
  call. Compare settings inside one call.
- **A setting is run as you ask for it,** however poor: a lasso with an `alpha` of 1
  leaves every column out. Its scores on the folds say so; no warning does.
- **The support vector machine's scores are not probabilities,** each of its fits
  uses at most 5,000 rows unless you raise `svm.max_rows`, and a very large `C` can
  take hours.
- **Which columns a lasso leaves out is not a finding.** Of two that say the same it
  keeps one, and which one can turn on a few rows.
- **The network's inner tenth ignores the scheme.** Each fit holds out a tenth of
  its rows, drawn at random (within each class in a classification), under time
  order and with entities too. It decides when the fit stops and which pass's
  weights are kept; no reported score is computed on it.
- **Runs with different `models` lists are not to be compared by their
  headlines.** The best of them is chosen on the holdout. Name the families
  together in one run, where the folds choose.
- **The network alone can report far too little skill on a rare class** of about
  100 rows or fewer, never too much: its inner tenth then holds under ten of the
  class's rows. Name `linear` beside `network` on such a target.
- **Under `duplicates="group"` the network runs slowly on rows written twice**,
  often to the cap, with `not_converged`; no number is inflated.
- **One extreme target value takes the network's standardisation with it** in a
  regression; `extreme_value` and `largest_row_dominates` name it.

## Rows and columns

Every row is counted. A row is dropped only if its target is missing (or, for a
numeric target, infinite), or, under the time-ordered scheme, its time value is
missing. Each reason is counted in `rows`, and `rows.loaded` equals the four
dropped counts plus training plus holdout. Rows are not dropped for missing
feature values; those are handled inside each fold, after the split.

A profile stops with a named error rather than guessing when the table is too
small (fewer than 100 usable rows, or fewer than 10 of a class), when the task
is ambiguous, or when two feature columns would give the preprocessed matrix the
same column name. The last is `feature_name_collision`: for example a numeric
column named `colour=red` beside a categorical column `colour` with a level
`red`. The run stops before any fit, names the columns involved, and writes
nothing. A column whose numbers are written with thousands separators, such
as `1,200`, is excluded rather than read as a number, and the column record says
why.

A column of objects that hold only numbers is read as the numbers it stands
for: `Decimal` values, booleans with missing cells, or whole numbers with
missing cells. Its `dtype` still says `object`. An object column that mixes a
boolean with a number is not guessed at; it is excluded as `unsupported_type`.
Every column excluded as an unsupported type gets an `unsupported_type` warning
that names it. Whole numbers are compared exactly, so the distinct values of a
whole-number column above 2**53 stay distinct. A column of whole numbers too
large for 64 bits is excluded as a feature, with a warning; as the target it
stops the run with `task_unsupported`, and as the time column with
`time_column_invalid`. The full list of error codes is in `spec.md` section 2.4.

An identifier is excluded as a feature whatever order its rows are in. A
whole-number column is taken as an identifier when every value is distinct and
the values run one after another in the file, or when more than 95% of its values
are distinct and they fill at least half their range. So shuffling the rows, leaving
gaps, or repeating a few rows does not make an identifier a feature. Under time order
the result does not depend on the order of the rows in the file: the rows are put in
time order before anything is fitted, and the rows of one timestamp are taken in file
order.

A text target is read without the white space round its values, so `yes ` and
`yes` are the same class; `classes`, `positive_class` and `y_true` show the value
without it. A target cell that holds only white space is a missing target: its
row is dropped and counted in `dropped_missing_target`.

A target that is not numeric with three or more distinct values is a
classification of that many classes under `task="auto"`; a numeric target of 3
to 20 distinct values stops with `task_ambiguous` until the caller declares the
task. See "Three or more classes".

An object column (one whose cells are Python objects, such as `Decimal` values) is
read once, over every loaded row. So an odd cell in a row that is later dropped
for an empty cell in another column still stops the run with its named error, as
it would in a row that is kept. The infinite cells of the target and of the time
column are counted in their column records, in `n_infinite`.

A numeric feature value that is infinite, or finite but larger than 3.4028234663852886e+38
in magnitude (too large for the tree models), is read as missing. It is counted in
`n_infinite` for its column, and an `infinite_values` warning names the column.

## Numbers that are not finite

No number that is not finite is ever written, and none is written as `null`.
A `null` means "does not apply", or "cannot be computed" with the reason beside
it, and nothing else. A regression target with a value too large for squared
error (for example one cell of 1.7976931348623157e308) stops the run with
`non_finite_score`, naming the baseline, before any model is fitted. A
configuration whose prediction or fold score is not finite fails, as one that
raises does. If the chosen configuration's holdout score is not finite, the run
stops with `non_finite_score`, with no fallback to another configuration.

## Files and reproducibility

- `spec.md` is the contract: the methodology, the output schema and the errors.
- `docs/DECISIONS.md` records the reasons behind each choice.
- The same arguments and seed give the same `profile.json` and `predictions.csv`,
  apart from `meta.timing`, and apart from `meta.n_jobs` when `--n-jobs` differs.
- If scores move after a library upgrade, compare `meta.versions` in
  `profile.json` first.
