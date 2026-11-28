# Backtest report

Generated from Yahoo Finance data through **2026-11-27**. Universe: `nasdaq` (1461 tickers requested; 657 eligible in a typical month after the $1B market-cap, $5 price and data-availability filters). Finance and Real Estate stocks are excluded because revenue, margin and EV-based metrics do not describe lenders or REITs.

## Key findings

- **Headline strategy:** 35.8% vs 14.9% for the equal-weight universe and 8.9% for QQQ, from 2025-10-01 to 2026-11-27 (14 monthly cohorts, 2 with a full 12-month outcome).
- **Ranking skill:** the ML forecast's rank IC across the whole eligible universe averaged -0.061 and was positive on 14% of formation dates. So the top-20 outperformance did **not** come from the model ranking the universe well. It rests on a handful of names that passed the screens, and at this sample size it cannot be told apart from luck.
- **Rule-based screens alone:** mean rank IC +0.054.
- **Price targets:** median absolute error 30.6% vs 29.8% for a flat +8% target, so the model's targets were no more accurate than the naive baseline. 72% of realised prices landed inside the bear-bull range (nominally 80%).

## Setup

- **Formation dates:** 14 month-ends from 2025-09-30 to 2026-10-30. On each one the model is refit using only samples whose 12-month outcome was fully known by that date (minimum 6 monthly cross-sections).
- **Portfolios:** top 20 names, equal weight, held 12 months. Monthly cohorts overlap, and the strategy return is the average of all live cohorts.
- **Headline strategy (ML + screens):** stocks passing at least 2 of the 3 pillar screens (revenue growth, margin expansion, valuation), ranked by the ML forecast.
- **Price target:** price x (1 + 8% assumed median-stock return) x exp(predicted log excess return). Bear and bull cases come from 10th and 90th percentile models.
- **Costs:** none are modelled. A 12-month holding period keeps turnover low, but subtract roughly 0.1-0.3% a year for large caps.

## Strategy performance

![equity curve](equity_curve.png)

| strategy | start | end | total_return | cagr | ann_vol | sharpe_rf0 | max_drawdown |
|---|---|---|---|---|---|---|---|
| ML + screens (headline) | 2025-10-01 | 2026-11-27 | 35.8% | 30.2% | 22.4% | 1.29 | -15.4% |
| ML only | 2025-10-01 | 2026-11-27 | 26.3% | 22.4% | 22.6% | 1.01 | -18.8% |
| Screens only (no ML) | 2025-10-01 | 2026-11-27 | 21.3% | 18.1% | 20.6% | 0.91 | -18.0% |
| Equal-weight universe | 2025-10-01 | 2026-11-27 | 14.9% | 12.7% | 20.2% | 0.69 | -14.2% |
| QQQ | 2025-10-01 | 2026-11-27 | 8.9% | 7.7% | 23.0% | 0.44 | -19.9% |

Cohorts formed after 2025-10-31 have not finished their 12 months yet. Their returns run to the latest close, so the last part of the curve uses partial holding periods.

### Per-cohort returns (formation date to 12 months later, or to date)

| date | matured | end | n_universe | n_candidates | ML + screens (headline) | ML only | Screens only (no ML) | Equal-weight universe | QQQ |
|---|---|---|---|---|---|---|---|---|---|
| 2025-09-30 | True | 2026-09-30 | 636 | 317 | 65.1% | 64.1% | 49.2% | 22.1% | 23.8% |
| 2025-10-31 | True | 2026-11-02 | 645 | 323 | 41.3% | 39.1% | 12.3% | 13.4% | 8.8% |
| 2025-11-28 | False | 2026-11-27 | 645 | 327 | 29.2% | 26.8% | 12.0% | 10.7% | 5.6% |
| 2025-12-31 | False | 2026-11-27 | 648 | 327 | 22.4% | 18.3% | 0.9% | 9.4% | 6.3% |
| 2026-01-30 | False | 2026-11-27 | 651 | 328 | 19.0% | 17.0% | -1.8% | 7.0% | 5.0% |
| 2026-02-27 | False | 2026-11-27 | 649 | 327 | 10.3% | 7.5% | -1.9% | 6.9% | 7.6% |
| 2026-03-31 | False | 2026-11-27 | 647 | 325 | 3.6% | 2.1% | -3.8% | 11.3% | 13.0% |
| 2026-04-30 | False | 2026-11-27 | 677 | 341 | 4.5% | -3.7% | -5.1% | 3.5% | -2.3% |
| 2026-05-29 | False | 2026-11-27 | 685 | 343 | -4.6% | -9.9% | -5.1% | -2.2% | -11.6% |
| 2026-06-30 | False | 2026-11-27 | 696 | 355 | -8.7% | -22.4% | -0.1% | -4.5% | -11.5% |
| 2026-07-31 | False | 2026-11-27 | 684 | 342 | -9.4% | -15.6% | -4.4% | -2.4% | -5.3% |
| 2026-08-31 | False | 2026-11-27 | 682 | 343 | -5.7% | -15.9% | -10.2% | -5.4% | -9.1% |
| 2026-09-30 | False | 2026-11-27 | 676 | 330 | -3.1% | -4.9% | -6.8% | -1.8% | -12.0% |
| 2026-10-30 | False | 2026-11-27 | 664 | 330 | -3.7% | -1.5% | 1.2% | -2.0% | -5.7% |

## Does the model rank stocks correctly?

Rank information coefficient (IC) is the Spearman correlation between the forecast and the realised return across stocks on a formation date. +1 is a perfect ranking and 0 is no skill. Monthly cross-sectional ICs of 0.03-0.08 are considered useful in practice. For calibration: on pure-noise synthetic data with the same structure, this backtest produces mean ICs between about -0.05 and +0.10, so values in that range cannot be told apart from luck.

- Matured cohorts (full 12 months, n=2): mean ML IC **-0.070**, mean screens-only IC -0.025
- Immature cohorts (returns to date, n=12): mean ML IC -0.060, mean screens-only IC 0.067

| date | matured | ml_ic | composite_ic |
|---|---|---|---|
| 2025-09-30 | True | -0.055 | -0.031 |
| 2025-10-31 | True | -0.084 | -0.019 |
| 2025-11-28 | False | -0.066 | -0.012 |
| 2025-12-31 | False | -0.028 | 0.012 |
| 2026-01-30 | False | -0.004 | 0.061 |
| 2026-02-27 | False | 0.003 | 0.139 |
| 2026-03-31 | False | -0.084 | 0.105 |
| 2026-04-30 | False | -0.122 | 0.142 |
| 2026-05-29 | False | -0.142 | 0.173 |
| 2026-06-30 | False | -0.122 | 0.151 |
| 2026-07-31 | False | -0.106 | 0.066 |
| 2026-08-31 | False | -0.040 | 0.002 |
| 2026-09-30 | False | -0.018 | 0.019 |
| 2026-10-30 | False | 0.015 | -0.051 |

ML forecast quintiles on matured cohorts (Q5 = highest forecast), as average 12m return minus the equal-weight universe:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 11.6% | 100.0% |
| Q2 | -3.7% | 0.0% |
| Q3 | -4.5% | 0.0% |
| Q4 | -9.2% | 0.0% |
| Q5 | 5.9% | 100.0% |
| Q5-Q1 | -5.7% | 0.0% |

## Price-target accuracy (matured cohorts)

Compares each 12-month target with the price actually reached. The naive baseline gives every stock the same +8% target.

| metric | all eligible stocks | ml_screened picks |
|---|---|---|
| Targets evaluated | 1281 | 40 |
| Realised price inside bear-bull range | 71.6% | 72.5% |
| Direction correct (up vs down) | 54.6% | 72.5% |
| Realised price at or above target | 50.0% | 67.5% |
| Median abs. error, model (return pts) | 30.6% | 36.3% |
| Median abs. error, naive flat target | 29.8% | 37.6% |
| Mean implied return | 5.7% | 10.7% |
| Mean realised return | 17.7% | 53.2% |

## Model versions tried

Every model version is backtested on every run, so the version kept for live picks can be compared with the ones dropped. v1 also used size, volatility and short-term price features. During development, on a partial download (about 1,160 tickers, before rate-limited requests were retried), v1 leaned mainly on size and volatility and picked a cluster of small, volatile semiconductor stocks. On this run's data its most important features are gross_margin, rev_growth_prev, log_mcap, rev_cagr_2y, fcf_margin. v2 and v3 drop those features so the model stays about company fundamentals (revenue growth, margins, valuation) plus 12-1 month momentum, and v3 adds stronger regularisation because the training sample is small. These changes were made *after* seeing v1's backtest, so v3's numbers carry some selection bias. The fair reading is the whole table, not just the best row.

| model | matured_ml_ic | immature_ml_ic | ml_screened_total | ml_only_total | screens_only_total | universe_ew_total |
|---|---|---|---|---|---|---|
| v1: all features, standard trees | -0.063 | -0.138 | 14.7% | 20.3% | 21.3% | 14.9% |
| v2: fundamentals + momentum, standard trees | -0.078 | -0.118 | 19.4% | 13.6% | 21.3% | 14.9% |
| v3 (live): fundamentals + momentum, strong regularisation | -0.070 | -0.060 | 35.8% | 26.3% | 21.3% | 14.9% |

## Which research signals worked? (whole labelled sample, no model)

Mean monthly rank IC of each raw signal against realised 12-month excess return, across every as-of date with a complete 12-month outcome (19 dates). Overlapping 12-month windows mean neighbouring months are not independent, so treat this as descriptive.

![factor IC](factor_ic.png)

| signal | mean_ic | ic_std | ic_ir | pct_dates_positive | n_dates |
|---|---|---|---|---|---|
| log_mcap | 0.052 | 0.127 | 0.411 | 52.6% | 19 |
| margin_score | 0.051 | 0.101 | 0.502 | 52.6% | 19 |
| op_margin | 0.038 | 0.053 | 0.706 | 73.7% | 19 |
| d_fcf_margin | 0.037 | 0.078 | 0.471 | 52.6% | 19 |
| dist_high | 0.037 | 0.108 | 0.340 | 68.4% | 19 |
| d_gross_margin | 0.036 | 0.056 | 0.640 | 68.4% | 19 |
| incremental_op_margin | 0.033 | 0.023 | 1.430 | 89.5% | 19 |
| mom_12_1 | 0.030 | 0.088 | 0.339 | 63.2% | 19 |
| ebit_ev | 0.028 | 0.052 | 0.538 | 73.7% | 19 |
| composite_score | 0.025 | 0.105 | 0.238 | 47.4% | 19 |
| d_op_margin | 0.023 | 0.128 | 0.180 | 47.4% | 19 |
| mom_6 | 0.021 | 0.073 | 0.286 | 57.9% | 19 |
| earnings_yield | 0.021 | 0.040 | 0.524 | 73.7% | 19 |
| value_score | 0.020 | 0.054 | 0.369 | 57.9% | 19 |
| sales_yield | 0.017 | 0.089 | 0.192 | 52.6% | 19 |
| book_to_market | 0.017 | 0.127 | 0.131 | 52.6% | 19 |
| d_net_margin | 0.016 | 0.116 | 0.142 | 52.6% | 19 |
| vol_1y | 0.010 | 0.104 | 0.096 | 63.2% | 19 |
| fcf_margin | 0.007 | 0.099 | 0.070 | 52.6% | 19 |
| fcf_yield | -0.005 | 0.045 | -0.110 | 47.4% | 19 |
| rev_growth | -0.022 | 0.125 | -0.176 | 47.4% | 19 |
| gross_margin | -0.023 | 0.114 | -0.202 | 47.4% | 19 |
| growth_score | -0.026 | 0.127 | -0.201 | 47.4% | 19 |
| rev_accel | -0.026 | 0.185 | -0.140 | 80.0% | 10 |
| rev_cagr_2y | -0.134 | 0.137 | -0.977 | 10.0% | 10 |
| rev_growth_prev | -0.135 | 0.105 | -1.287 | 10.0% | 10 |

Composite (screens-only) score quintiles over the same sample:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 13.1% | 73.7% |
| Q2 | -2.1% | 36.8% |
| Q3 | -9.1% | 15.8% |
| Q4 | -5.9% | 26.3% |
| Q5 | 3.9% | 78.9% |
| Q5-Q1 | -9.2% | 36.8% |

## What the final model leans on

Permutation importance (drop in in-sample R^2 when a feature is shuffled) for the model used for the live picks:

| feature | importance |
|---|---|
| rev_cagr_2y | 0.0098 |
| rev_growth_prev | 0.0046 |
| d_fcf_margin | 0.0023 |
| ebit_ev | 0.0018 |
| fcf_margin | 0.0017 |
| growth_score | 0.0013 |
| gross_margin | 0.0010 |
| composite_score | 0.0008 |
| op_margin | 0.0006 |
| rev_growth | 0.0006 |
| d_net_margin | 0.0005 |
| margin_score | 0.0004 |

## Caveats

- **Short history.** Yahoo serves only the last four fiscal years of statements, so the point-in-time backtest starts in 2024 and only a few cohorts have a full 12-month outcome. Read the results as a sanity check, not proof of an edge.
- **Survivorship bias.** The universe is today's Nasdaq listings, so companies that delisted or went bankrupt since 2024 are missing. This flatters every strategy, including the equal-weight benchmark.
- **Restated fundamentals.** Yahoo shows the latest restated figures, not what was first reported. The 90-day reporting lag guards against look-ahead on timing, but not on revisions.
- **One market regime.** 2024-2026 was dominated by a narrow group of AI and semiconductor winners. Signals that worked or failed here may behave differently in another regime.
