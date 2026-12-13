# Backtest report

Generated from Yahoo Finance data through **2026-12-11**. Universe: `nasdaq` (1449 tickers requested; 652 eligible in a typical month after the $1B market-cap, $5 price and data-availability filters). Finance and Real Estate stocks are excluded because revenue, margin and EV-based metrics do not describe lenders or REITs.

## Key findings

- **Headline strategy:** 11.9% vs 13.2% for the equal-weight universe and 7.2% for QQQ, from 2025-10-01 to 2026-12-11 (15 monthly cohorts, 3 with a full 12-month outcome).
- **Ranking skill:** the ML forecast's rank IC across the whole eligible universe averaged -0.072 and was positive on 13% of formation dates. The model did not add value over the equal-weight universe in this sample.
- **Rule-based screens alone:** mean rank IC +0.059.
- **Price targets:** median absolute error 28.9% vs 28.5% for a flat +8% target, so the model's targets were no more accurate than the naive baseline. 73% of realised prices landed inside the bear-bull range (nominally 80%).

## Setup

- **Formation dates:** 15 month-ends from 2025-09-30 to 2026-11-30. On each one the model is refit using only samples whose 12-month outcome was fully known by that date (minimum 6 monthly cross-sections).
- **Portfolios:** top 20 names, equal weight, held 12 months. Monthly cohorts overlap, and the strategy return is the average of all live cohorts.
- **Headline strategy (ML + screens):** stocks passing at least 2 of the 3 pillar screens (revenue growth, margin expansion, valuation), ranked by the ML forecast.
- **Price target:** price x (1 + 8% assumed median-stock return) x exp(predicted log excess return). Bear and bull cases come from 10th and 90th percentile models.
- **Costs:** none are modelled. A 12-month holding period keeps turnover low, but subtract roughly 0.1-0.3% a year for large caps.

## Strategy performance

![equity curve](equity_curve.png)

| strategy | start | end | total_return | cagr | ann_vol | sharpe_rf0 | max_drawdown |
|---|---|---|---|---|---|---|---|
| ML + screens (headline) | 2025-10-01 | 2026-12-11 | 11.9% | 9.8% | 20.6% | 0.56 | -18.4% |
| ML only | 2025-10-01 | 2026-12-11 | 12.9% | 10.7% | 21.2% | 0.58 | -18.9% |
| Screens only (no ML) | 2025-10-01 | 2026-12-11 | 19.6% | 16.1% | 20.7% | 0.82 | -17.9% |
| Equal-weight universe | 2025-10-01 | 2026-12-11 | 13.2% | 10.9% | 20.2% | 0.61 | -14.3% |
| QQQ | 2025-10-01 | 2026-12-11 | 7.2% | 6.0% | 23.2% | 0.37 | -19.9% |

Cohorts formed after 2025-11-28 have not finished their 12 months yet. Their returns run to the latest close, so the last part of the curve uses partial holding periods.

### Per-cohort returns (formation date to 12 months later, or to date)

| date | matured | end | n_universe | n_candidates | ML + screens (headline) | ML only | Screens only (no ML) | Equal-weight universe | QQQ |
|---|---|---|---|---|---|---|---|---|---|
| 2025-09-30 | True | 2026-09-30 | 632 | 316 | 32.6% | 32.6% | 49.2% | 22.2% | 23.8% |
| 2025-10-31 | True | 2026-11-02 | 641 | 322 | 23.1% | 22.5% | 15.6% | 13.5% | 8.8% |
| 2025-11-28 | True | 2026-11-30 | 640 | 326 | 15.8% | 24.3% | 15.2% | 11.7% | 6.8% |
| 2025-12-31 | False | 2026-12-11 | 643 | 324 | 12.1% | 26.3% | 0.4% | 8.2% | 4.6% |
| 2026-01-30 | False | 2026-12-11 | 646 | 328 | 13.5% | 30.0% | -8.1% | 5.6% | 3.4% |
| 2026-02-27 | False | 2026-12-11 | 643 | 325 | 8.1% | 11.8% | -4.9% | 5.5% | 5.8% |
| 2026-03-31 | False | 2026-12-11 | 642 | 321 | 2.5% | 3.8% | -1.7% | 9.7% | 11.2% |
| 2026-04-30 | False | 2026-12-11 | 672 | 338 | 0.7% | -2.4% | -6.4% | 2.0% | -3.9% |
| 2026-05-29 | False | 2026-12-11 | 679 | 341 | -2.7% | -5.7% | -6.3% | -3.8% | -13.1% |
| 2026-06-30 | False | 2026-12-11 | 690 | 350 | -17.1% | -22.9% | -1.2% | -6.2% | -12.9% |
| 2026-07-31 | False | 2026-12-11 | 678 | 340 | -11.9% | -15.5% | -7.0% | -3.9% | -6.8% |
| 2026-08-31 | False | 2026-12-11 | 678 | 342 | -9.3% | -17.8% | -10.3% | -7.1% | -10.5% |
| 2026-09-30 | False | 2026-12-11 | 672 | 327 | -8.7% | -16.6% | -8.3% | -3.5% | -13.4% |
| 2026-10-30 | False | 2026-12-11 | 660 | 329 | -6.6% | -12.5% | 0.7% | -3.5% | -7.2% |
| 2026-11-30 | False | 2026-12-11 | 652 | 324 | -1.4% | -1.8% | 0.4% | -1.9% | -2.7% |

## Does the model rank stocks correctly?

Rank information coefficient (IC) is the Spearman correlation between the forecast and the realised return across stocks on a formation date. +1 is a perfect ranking and 0 is no skill. Monthly cross-sectional ICs of 0.03-0.08 are considered useful in practice. For calibration: on pure-noise synthetic data with the same structure, this backtest produces mean ICs between about -0.05 and +0.10, so values in that range cannot be told apart from luck.

- Matured cohorts (full 12 months, n=3): mean ML IC **-0.075**, mean screens-only IC -0.029
- Immature cohorts (returns to date, n=12): mean ML IC -0.071, mean screens-only IC 0.081

| date | matured | ml_ic | composite_ic |
|---|---|---|---|
| 2025-09-30 | True | -0.060 | -0.033 |
| 2025-10-31 | True | -0.089 | -0.022 |
| 2025-11-28 | True | -0.077 | -0.031 |
| 2025-12-31 | False | -0.001 | 0.000 |
| 2026-01-30 | False | 0.019 | 0.052 |
| 2026-02-27 | False | 0.029 | 0.126 |
| 2026-03-31 | False | -0.066 | 0.115 |
| 2026-04-30 | False | -0.119 | 0.148 |
| 2026-05-29 | False | -0.133 | 0.184 |
| 2026-06-30 | False | -0.183 | 0.155 |
| 2026-07-31 | False | -0.154 | 0.079 |
| 2026-08-31 | False | -0.070 | 0.015 |
| 2026-09-30 | False | -0.070 | 0.017 |
| 2026-10-30 | False | -0.045 | -0.030 |
| 2026-11-30 | False | -0.065 | 0.107 |

ML forecast quintiles on matured cohorts (Q5 = highest forecast), as average 12m return minus the equal-weight universe:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 10.2% | 100.0% |
| Q2 | -4.7% | 0.0% |
| Q3 | -0.0% | 66.7% |
| Q4 | -6.1% | 0.0% |
| Q5 | 0.6% | 33.3% |
| Q5-Q1 | -9.6% | 0.0% |

## Price-target accuracy (matured cohorts)

Compares each 12-month target with the price actually reached. The naive baseline gives every stock the same +8% target.

| metric | all eligible stocks | ml_screened picks |
|---|---|---|
| Targets evaluated | 1913 | 60 |
| Realised price inside bear-bull range | 72.6% | 70.0% |
| Direction correct (up vs down) | 55.7% | 60.0% |
| Realised price at or above target | 50.0% | 55.0% |
| Median abs. error, model (return pts) | 28.9% | 33.3% |
| Median abs. error, naive flat target | 28.5% | 31.7% |
| Mean implied return | 5.9% | 10.8% |
| Mean realised return | 15.8% | 23.8% |

## Model versions tried

Every model version is backtested on every run, so the version kept for live picks can be compared with the ones dropped. v1 also used size, volatility and short-term price features. During development, on a partial download (about 1,160 tickers, before rate-limited requests were retried), v1 leaned mainly on size and volatility and picked a cluster of small, volatile semiconductor stocks. On this run's data its most important features are rev_growth_prev, fcf_margin, gross_margin, rev_cagr_2y, log_mcap. v2 and v3 drop those features so the model stays about company fundamentals (revenue growth, margins, valuation) plus 12-1 month momentum, and v3 adds stronger regularisation because the training sample is small. These changes were made *after* seeing v1's backtest, so v3's numbers carry some selection bias. The fair reading is the whole table, not just the best row.

| model | matured_ml_ic | immature_ml_ic | ml_screened_total | ml_only_total | screens_only_total | universe_ew_total |
|---|---|---|---|---|---|---|
| v1: all features, standard trees | -0.070 | -0.127 | -4.4% | 10.9% | 19.6% | 13.2% |
| v2: fundamentals + momentum, standard trees | -0.077 | -0.108 | 0.5% | 0.9% | 19.6% | 13.2% |
| v3 (live): fundamentals + momentum, strong regularisation | -0.075 | -0.071 | 11.9% | 12.9% | 19.6% | 13.2% |

## Which research signals worked? (whole labelled sample, no model)

Mean monthly rank IC of each raw signal against realised 12-month excess return, across every as-of date with a complete 12-month outcome (20 dates). Overlapping 12-month windows mean neighbouring months are not independent, so treat this as descriptive.

![factor IC](factor_ic.png)

| signal | mean_ic | ic_std | ic_ir | pct_dates_positive | n_dates |
|---|---|---|---|---|---|
| log_mcap | 0.045 | 0.125 | 0.363 | 50.0% | 20 |
| dist_high | 0.045 | 0.108 | 0.420 | 70.0% | 20 |
| margin_score | 0.045 | 0.104 | 0.435 | 50.0% | 20 |
| op_margin | 0.039 | 0.052 | 0.752 | 75.0% | 20 |
| d_fcf_margin | 0.036 | 0.084 | 0.425 | 50.0% | 20 |
| mom_12_1 | 0.031 | 0.090 | 0.346 | 60.0% | 20 |
| incremental_op_margin | 0.030 | 0.023 | 1.334 | 90.0% | 20 |
| ebit_ev | 0.029 | 0.054 | 0.536 | 75.0% | 20 |
| mom_6 | 0.027 | 0.073 | 0.373 | 60.0% | 20 |
| d_gross_margin | 0.022 | 0.055 | 0.401 | 60.0% | 20 |
| composite_score | 0.022 | 0.108 | 0.202 | 45.0% | 20 |
| value_score | 0.021 | 0.057 | 0.376 | 60.0% | 20 |
| book_to_market | 0.021 | 0.128 | 0.167 | 55.0% | 20 |
| sales_yield | 0.021 | 0.090 | 0.233 | 55.0% | 20 |
| earnings_yield | 0.019 | 0.040 | 0.475 | 65.0% | 20 |
| d_op_margin | 0.019 | 0.133 | 0.143 | 45.0% | 20 |
| d_net_margin | 0.012 | 0.121 | 0.096 | 45.0% | 20 |
| fcf_margin | 0.004 | 0.100 | 0.039 | 50.0% | 20 |
| vol_1y | 0.003 | 0.106 | 0.024 | 60.0% | 20 |
| fcf_yield | -0.004 | 0.053 | -0.073 | 50.0% | 20 |
| rev_growth | -0.023 | 0.131 | -0.174 | 45.0% | 20 |
| gross_margin | -0.023 | 0.114 | -0.205 | 45.0% | 20 |
| growth_score | -0.026 | 0.132 | -0.194 | 45.0% | 20 |
| rev_growth_prev | -0.041 | 0.305 | -0.133 | 16.7% | 12 |
| rev_cagr_2y | -0.053 | 0.309 | -0.170 | 25.0% | 12 |
| rev_accel | -0.079 | 0.271 | -0.290 | 75.0% | 12 |

Composite (screens-only) score quintiles over the same sample:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 12.7% | 75.0% |
| Q2 | -1.9% | 40.0% |
| Q3 | -8.6% | 15.0% |
| Q4 | -6.3% | 25.0% |
| Q5 | 4.1% | 75.0% |
| Q5-Q1 | -8.6% | 30.0% |

## What the final model leans on

Permutation importance (drop in in-sample R^2 when a feature is shuffled) for the model used for the live picks:

| feature | importance |
|---|---|
| rev_cagr_2y | 0.0106 |
| rev_growth_prev | 0.0058 |
| gross_margin | 0.0021 |
| d_fcf_margin | 0.0018 |
| fcf_margin | 0.0015 |
| op_margin | 0.0013 |
| growth_score | 0.0010 |
| margin_score | 0.0008 |
| ebit_ev | 0.0008 |
| incremental_op_margin | 0.0007 |
| d_net_margin | 0.0006 |
| composite_score | 0.0004 |

## Caveats

- **Short history.** Yahoo serves only the last four fiscal years of statements, so the point-in-time backtest starts in 2024 and only a few cohorts have a full 12-month outcome. Read the results as a sanity check, not proof of an edge.
- **Survivorship bias.** The universe is today's Nasdaq listings, so companies that delisted or went bankrupt since 2024 are missing. This flatters every strategy, including the equal-weight benchmark.
- **Restated fundamentals.** Yahoo shows the latest restated figures, not what was first reported. The 90-day reporting lag guards against look-ahead on timing, but not on revisions.
- **One market regime.** 2024-2026 was dominated by a narrow group of AI and semiconductor winners. Signals that worked or failed here may behave differently in another regime.
