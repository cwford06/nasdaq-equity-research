# Backtest report

Generated from Yahoo Finance data through **2026-12-04**. Universe: `nasdaq` (1455 tickers requested; 654 eligible in a typical month after the $1B market-cap, $5 price and data-availability filters). Finance and Real Estate stocks are excluded because revenue, margin and EV-based metrics do not describe lenders or REITs.

## Key findings

- **Headline strategy:** 20.9% vs 17.1% for the equal-weight universe and 9.5% for QQQ, from 2025-10-01 to 2026-12-04 (15 monthly cohorts, 3 with a full 12-month outcome).
- **Ranking skill:** the ML forecast's rank IC across the whole eligible universe averaged -0.067 and was positive on 13% of formation dates. So the top-20 outperformance did **not** come from the model ranking the universe well. It rests on a handful of names that passed the screens, and at this sample size it cannot be told apart from luck.
- **Rule-based screens alone:** mean rank IC +0.040.
- **Price targets:** median absolute error 28.8% vs 28.4% for a flat +8% target, so the model's targets were no more accurate than the naive baseline. 72% of realised prices landed inside the bear-bull range (nominally 80%).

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
| ML + screens (headline) | 2025-10-01 | 2026-12-04 | 20.9% | 17.5% | 19.2% | 0.93 | -15.2% |
| ML only | 2025-10-01 | 2026-12-04 | 14.4% | 12.1% | 19.7% | 0.68 | -18.7% |
| Screens only (no ML) | 2025-10-01 | 2026-12-04 | 21.4% | 17.9% | 20.3% | 0.91 | -18.3% |
| Equal-weight universe | 2025-10-01 | 2026-12-04 | 17.1% | 14.4% | 20.1% | 0.77 | -14.4% |
| QQQ | 2025-10-01 | 2026-12-04 | 9.5% | 8.0% | 23.1% | 0.45 | -19.9% |

Cohorts formed after 2025-11-28 have not finished their 12 months yet. Their returns run to the latest close, so the last part of the curve uses partial holding periods.

### Per-cohort returns (formation date to 12 months later, or to date)

| date | matured | end | n_universe | n_candidates | ML + screens (headline) | ML only | Screens only (no ML) | Equal-weight universe | QQQ |
|---|---|---|---|---|---|---|---|---|---|
| 2025-09-30 | True | 2026-09-30 | 634 | 315 | 40.7% | 40.7% | 50.6% | 22.1% | 23.8% |
| 2025-10-31 | True | 2026-11-02 | 643 | 320 | 31.2% | 28.1% | 12.3% | 13.4% | 8.8% |
| 2025-11-28 | True | 2026-11-30 | 643 | 326 | 22.4% | 21.6% | 13.4% | 11.4% | 6.8% |
| 2025-12-31 | False | 2026-12-04 | 646 | 323 | 22.7% | 20.3% | 1.8% | 12.0% | 6.9% |
| 2026-01-30 | False | 2026-12-04 | 649 | 325 | 20.5% | 20.1% | -2.2% | 9.5% | 5.6% |
| 2026-02-27 | False | 2026-12-04 | 647 | 325 | 13.0% | 8.7% | -1.2% | 9.2% | 8.1% |
| 2026-03-31 | False | 2026-12-04 | 645 | 323 | 1.4% | -1.1% | -3.9% | 13.6% | 13.6% |
| 2026-04-30 | False | 2026-12-04 | 675 | 342 | -0.5% | -1.4% | -5.3% | 5.6% | -1.8% |
| 2026-05-29 | False | 2026-12-04 | 682 | 342 | -4.7% | -9.6% | -5.7% | -0.5% | -11.2% |
| 2026-06-30 | False | 2026-12-04 | 693 | 352 | -8.3% | -24.3% | -0.6% | -3.0% | -11.0% |
| 2026-07-31 | False | 2026-12-04 | 681 | 342 | -3.9% | -11.2% | -4.5% | -0.5% | -4.8% |
| 2026-08-31 | False | 2026-12-04 | 680 | 344 | -4.9% | -14.4% | -12.2% | -3.8% | -8.6% |
| 2026-09-30 | False | 2026-12-04 | 674 | 331 | -1.1% | -7.6% | -7.0% | -0.1% | -11.5% |
| 2026-10-30 | False | 2026-12-04 | 662 | 331 | -0.6% | -5.0% | 1.0% | -0.1% | -5.2% |
| 2026-11-30 | False | 2026-12-04 | 654 | 328 | 2.4% | 2.6% | 2.2% | 1.6% | -0.6% |

## Does the model rank stocks correctly?

Rank information coefficient (IC) is the Spearman correlation between the forecast and the realised return across stocks on a formation date. +1 is a perfect ranking and 0 is no skill. Monthly cross-sectional ICs of 0.03-0.08 are considered useful in practice. For calibration: on pure-noise synthetic data with the same structure, this backtest produces mean ICs between about -0.05 and +0.10, so values in that range cannot be told apart from luck.

- Matured cohorts (full 12 months, n=3): mean ML IC **-0.071**, mean screens-only IC -0.025
- Immature cohorts (returns to date, n=12): mean ML IC -0.066, mean screens-only IC 0.056

| date | matured | ml_ic | composite_ic |
|---|---|---|---|
| 2025-09-30 | True | -0.056 | -0.030 |
| 2025-10-31 | True | -0.088 | -0.019 |
| 2025-11-28 | True | -0.069 | -0.026 |
| 2025-12-31 | False | -0.007 | -0.004 |
| 2026-01-30 | False | 0.005 | 0.038 |
| 2026-02-27 | False | 0.009 | 0.114 |
| 2026-03-31 | False | -0.079 | 0.100 |
| 2026-04-30 | False | -0.138 | 0.139 |
| 2026-05-29 | False | -0.171 | 0.171 |
| 2026-06-30 | False | -0.155 | 0.142 |
| 2026-07-31 | False | -0.125 | 0.055 |
| 2026-08-31 | False | -0.048 | -0.014 |
| 2026-09-30 | False | -0.043 | -0.007 |
| 2026-10-30 | False | -0.013 | -0.076 |
| 2026-11-30 | False | -0.028 | 0.012 |

ML forecast quintiles on matured cohorts (Q5 = highest forecast), as average 12m return minus the equal-weight universe:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 11.6% | 100.0% |
| Q2 | -3.4% | 0.0% |
| Q3 | -4.8% | 0.0% |
| Q4 | -5.1% | 0.0% |
| Q5 | 1.7% | 100.0% |
| Q5-Q1 | -9.9% | 0.0% |

## Price-target accuracy (matured cohorts)

Compares each 12-month target with the price actually reached. The naive baseline gives every stock the same +8% target.

| metric | all eligible stocks | ml_screened picks |
|---|---|---|
| Targets evaluated | 1920 | 60 |
| Realised price inside bear-bull range | 71.9% | 63.3% |
| Direction correct (up vs down) | 55.5% | 63.3% |
| Realised price at or above target | 50.1% | 60.0% |
| Median abs. error, model (return pts) | 28.8% | 34.2% |
| Median abs. error, naive flat target | 28.4% | 33.5% |
| Mean implied return | 5.8% | 10.7% |
| Mean realised return | 15.6% | 31.4% |

## Model versions tried

Every model version is backtested on every run, so the version kept for live picks can be compared with the ones dropped. v1 also used size, volatility and short-term price features. During development, on a partial download (about 1,160 tickers, before rate-limited requests were retried), v1 leaned mainly on size and volatility and picked a cluster of small, volatile semiconductor stocks. On this run's data its most important features are rev_cagr_2y, rev_growth_prev, gross_margin, log_mcap, fcf_margin. v2 and v3 drop those features so the model stays about company fundamentals (revenue growth, margins, valuation) plus 12-1 month momentum, and v3 adds stronger regularisation because the training sample is small. These changes were made *after* seeing v1's backtest, so v3's numbers carry some selection bias. The fair reading is the whole table, not just the best row.

| model | matured_ml_ic | immature_ml_ic | ml_screened_total | ml_only_total | screens_only_total | universe_ew_total |
|---|---|---|---|---|---|---|
| v1: all features, standard trees | -0.070 | -0.130 | 3.3% | 6.6% | 21.4% | 17.1% |
| v2: fundamentals + momentum, standard trees | -0.084 | -0.105 | 15.4% | 2.5% | 21.4% | 17.1% |
| v3 (live): fundamentals + momentum, strong regularisation | -0.071 | -0.066 | 20.9% | 14.4% | 21.4% | 17.1% |

## Which research signals worked? (whole labelled sample, no model)

Mean monthly rank IC of each raw signal against realised 12-month excess return, across every as-of date with a complete 12-month outcome (20 dates). Overlapping 12-month windows mean neighbouring months are not independent, so treat this as descriptive.

![factor IC](factor_ic.png)

| signal | mean_ic | ic_std | ic_ir | pct_dates_positive | n_dates |
|---|---|---|---|---|---|
| log_mcap | 0.047 | 0.125 | 0.376 | 50.0% | 20 |
| margin_score | 0.047 | 0.102 | 0.459 | 55.0% | 20 |
| dist_high | 0.045 | 0.109 | 0.411 | 70.0% | 20 |
| op_margin | 0.039 | 0.052 | 0.746 | 75.0% | 20 |
| d_fcf_margin | 0.035 | 0.079 | 0.447 | 55.0% | 20 |
| d_gross_margin | 0.032 | 0.060 | 0.532 | 65.0% | 20 |
| incremental_op_margin | 0.032 | 0.022 | 1.406 | 90.0% | 20 |
| ebit_ev | 0.031 | 0.053 | 0.575 | 75.0% | 20 |
| mom_12_1 | 0.029 | 0.089 | 0.327 | 60.0% | 20 |
| mom_6 | 0.026 | 0.074 | 0.351 | 60.0% | 20 |
| composite_score | 0.024 | 0.106 | 0.228 | 45.0% | 20 |
| value_score | 0.023 | 0.055 | 0.417 | 60.0% | 20 |
| sales_yield | 0.021 | 0.087 | 0.242 | 55.0% | 20 |
| book_to_market | 0.021 | 0.126 | 0.166 | 55.0% | 20 |
| earnings_yield | 0.021 | 0.040 | 0.522 | 70.0% | 20 |
| d_op_margin | 0.018 | 0.128 | 0.140 | 45.0% | 20 |
| d_net_margin | 0.010 | 0.117 | 0.089 | 50.0% | 20 |
| fcf_margin | 0.008 | 0.100 | 0.076 | 55.0% | 20 |
| vol_1y | 0.002 | 0.107 | 0.016 | 60.0% | 20 |
| fcf_yield | -0.000 | 0.052 | -0.007 | 50.0% | 20 |
| rev_growth | -0.025 | 0.127 | -0.197 | 45.0% | 20 |
| gross_margin | -0.025 | 0.110 | -0.230 | 45.0% | 20 |
| growth_score | -0.027 | 0.128 | -0.214 | 45.0% | 20 |
| rev_growth_prev | -0.043 | 0.301 | -0.142 | 16.7% | 12 |
| rev_cagr_2y | -0.051 | 0.308 | -0.164 | 25.0% | 12 |
| rev_accel | -0.070 | 0.263 | -0.266 | 75.0% | 12 |

Composite (screens-only) score quintiles over the same sample:

| quintile | mean_return_vs_universe | pct_dates_beating_universe |
|---|---|---|
| Q1 | 13.1% | 75.0% |
| Q2 | -2.2% | 40.0% |
| Q3 | -9.1% | 15.0% |
| Q4 | -5.3% | 25.0% |
| Q5 | 3.5% | 75.0% |
| Q5-Q1 | -9.6% | 35.0% |

## What the final model leans on

Permutation importance (drop in in-sample R^2 when a feature is shuffled) for the model used for the live picks:

| feature | importance |
|---|---|
| rev_cagr_2y | 0.0109 |
| rev_growth_prev | 0.0049 |
| ebit_ev | 0.0015 |
| margin_score | 0.0014 |
| gross_margin | 0.0013 |
| growth_score | 0.0013 |
| d_fcf_margin | 0.0011 |
| fcf_margin | 0.0010 |
| op_margin | 0.0010 |
| composite_score | 0.0007 |
| incremental_op_margin | 0.0005 |
| d_net_margin | 0.0004 |

## Caveats

- **Short history.** Yahoo serves only the last four fiscal years of statements, so the point-in-time backtest starts in 2024 and only a few cohorts have a full 12-month outcome. Read the results as a sanity check, not proof of an edge.
- **Survivorship bias.** The universe is today's Nasdaq listings, so companies that delisted or went bankrupt since 2024 are missing. This flatters every strategy, including the equal-weight benchmark.
- **Restated fundamentals.** Yahoo shows the latest restated figures, not what was first reported. The 90-day reporting lag guards against look-ahead on timing, but not on revisions.
- **One market regime.** 2024-2026 was dominated by a narrow group of AI and semiconductor winners. Signals that worked or failed here may behave differently in another regime.
