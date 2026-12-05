# How many Building permit applications will arrive next week?

For **December 22–28, 2025**, the frozen XGBoost model predicted **97.6 Building permit applications** using data through December 21. **94 applications** arrived. All forecasts in this report come from historical backtests. A live estimate requires intake data through the latest complete Sunday.

## What is a typical week?

Weekly Building application volume in the 2020–2023 training period had a median of **112** and a mean of **111.6**. In the 2025 backtest, the median was **107** and the mean was **109.2**.

## How close were the forecasts?

Across all 52 final-test weeks, the average absolute miss was **13.17 applications**. Half of the absolute errors were at or below **11.3**, and the 90th percentile was **24.1** (linear interpolation). In **11 of 52** weeks, the absolute error exceeded 20% of actual volume. The model had **12.06% WAPE** and mean actual-minus-predicted bias of **+0.13 applications per week**. The small average bias can mask large misses in either direction.

| Historical example | Forecast origin Sunday | Target week | Forecast | Actual | Actual − forecast |
|---|---|---|---:|---:|---:|
| Latest evaluated week | 2025-12-21 | 2025-12-22 to 2025-12-28 | 97.6 | 94 | -3.6 |
| Normal volume (nearest to training median) | 2025-11-16 | 2025-11-17 to 2025-11-23 | 101.5 | 112 | +10.5 |
| Peak volume and largest underprediction | 2025-06-22 | 2025-06-23 to 2025-06-29 | 103.9 | 141 | +37.1 |
| Low volume and largest overprediction | 2025-11-09 | 2025-11-10 to 2025-11-16 | 121.9 | 74 | -47.9 |

[All 52 weeks with both baselines](final_weekly_predictions.md) · [Actual-versus-predicted figure](final_actual_vs_predicted.png)

## What this means for workload planning

Use the weekly forecast as a starting point for intake planning. Check it against known holidays, closures, and unusual intake events. Review local capacity for busy weeks and revisit workload plans as actual receipts arrive. The two weeks at or above the frozen peak threshold of **138 applications** were both underpredicted. XGBoost peak MAE was **29.62**, compared with **26.00** for Naive and **27.50** for Seasonal Naive. The largest shortfall was **37.1 applications** and the largest overprediction was **47.9 applications**. The two peak weeks provide limited evidence for planning around unusually high volume.

Weekly application counts measure intake. Workload and staffing decisions also require case complexity, open work, available capacity, and labor hours. The retrospective snapshot can include backfills or revisions to dates and counts. One final year provides limited evidence about future performance, and the observed error percentiles describe that year rather than defining forecast bounds.

## Final model comparison

| Model | MAE | WAPE | Bias | Peak MAE | Peak bias | Peak weeks underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| Naive (previous week) | 20.02 | 18.32% | +0.37 | 26.00 | +26.00 | 100% |
| Seasonal Naive (52 weeks earlier) | 17.73 | 16.23% | +4.15 | 27.50 | +27.50 | 100% |
| XGBoost (Feature Set A) | 13.17 | 12.06% | +0.13 | 29.62 | +29.62 | 100% |

Against Seasonal Naive, XGBoost reduced MAE by **3.12% in 2024 development** and **25.71% in the 2025 final test**. Future periods may show a different gain. In the final test, XGBoost reduced MAE by **34.20%** versus Naive. Both baselines had lower error on the two qualifying peak weeks. MAE and bias are in applications per week. WAPE is total absolute error divided by total actual applications. Metrics use the original unrounded, nonnegative forecasts.

## Evaluation design and provenance

The one-time backtest covered Sunday week endings **2025-01-05 through 2025-12-28**. It counted every valid Building application by intake date in complete Monday–Sunday weeks. The locked XGBoost Feature Set A configuration used only prior complete weeks for lags and rolling means, and refit each week on an expanding training window. The previous-week and fixed 52-week baselines used the same 52 forecast dates. Model selection used the 2024 development backtest.

Previously published aggregates included **2,305 Building applications** from **2025-01-01 through 2025-06-01** and **31,052 Building applications** from **2020-01-01 through 2025-06-01**, inclusive. Phase 0 also reported **1,091 complete weeks** from **2006-01-02 through 2026-11-29**, with **130,938 Building applications** (mean **120.02**, median **118** per week) and **144,350 applications across all permit types** (mean **132.31**, median **131** per week). Both audit series had **zero empty weeks**. The published aggregates cover part or all of the protected period. The development model-selection procedure used the 2024 rolling backtest and did not use these published aggregates. Phase 1 week-level EDA stopped at **2024-12-29**. [Phase 0 audit](../../audit/phase0_audit.md)

The local one-time attempt receipt and predictions are preserved. The provenance records the authorization, source fingerprints, methodology commit, and software versions measured during report generation. The saved evaluation metrics and receipt contain no evaluation-time runtime version record. The methodology commit pins the evaluation dependencies. [Pinned requirements](../../requirements.txt)

[Final metrics](final_evaluation_metrics.json) · [Evaluation provenance](final_evaluation_provenance.json) · [Executed final notebook](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase4_final_evaluation.ipynb)
