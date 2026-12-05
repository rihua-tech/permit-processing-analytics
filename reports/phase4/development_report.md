# Phase 4 forecasting development report

**Status:** Historical 2024 development backtest only. These are not final-test results or live forecasts.

## Business findings

The 2020–2023 initial training period averaged **111.6** Building applications per complete week, with a median of **112**. Weekly volume varied materially (standard deviation **22.8**, range **58–253**), and no zero-count training or development weeks were found.

Volume was not constant over time: the weekly mean was **120.6** in 2021, fell to **97.0** in 2023, and was **105.1** in the development year. Across 2020-2024, weeks starting in month **3** had the highest average volume (**122.0**), while month **11** had the lowest (**93.0**). The highest observed week ended **2021-03-14** with **253** applications. These are descriptive patterns, not causal or established concept-drift findings.

The selected development model was **xgboost_A__conservative**. Across all 52 rolling 2024 forecasts it achieved MAE **16.84** applications and WAPE **16.03%**. Mean bias, defined as actual minus predicted, was **+1.48** applications, so the model underestimated volume on average.

For the historical week **2024-12-23 through 2024-12-29**, the forecast made from prior complete weeks was **98.5** applications versus **75** observed. This is a development-backtest example, not a current forecast.

Median absolute error was **13.4 applications** and the 90th percentile was **31.2 applications** (linear interpolation). In **15 of 52 weeks**, absolute percentage error (absolute error divided by actual volume) exceeded 20%. The **3.12%** MAE improvement over Seasonal Naive is modest and does not establish a robust forecasting advantage.

Only **2 of 52** development weeks reached the training-only peak threshold of **138 applications** (90th percentile, higher observed training count). XGBoost underpredicted **2** of those weeks and had peak MAE **46.84**, versus **30.5** for Naive. This is a small sample for assessing peak performance. Overprediction is also a risk in low-volume weeks. For Thanksgiving week ending **2024-12-01**, XGBoost predicted **121.0** applications and **44** arrived. Use the forecast as a starting point for intake planning and check it against known holidays and workload changes before making operational decisions.

## Model comparison

| Candidate | Feature set | MAE | WAPE | Bias | Peak MAE | vs Naive | vs Seasonal |
|---|---:|---:|---:|---:|---:|---:|---:|
| xgboost_A__conservative | A | 16.843 | 16.03% | +1.476 | 46.839 | +15.95% | +3.12% |
| xgboost_A_plus_B__conservative | A+B | 17.025 | 16.20% | +1.528 | 49.934 | +15.04% | +2.07% |
| xgboost_B__conservative | B | 17.105 | 16.28% | -5.826 | 51.485 | +14.64% | +1.61% |
| xgboost_B__moderate | B | 17.210 | 16.38% | -6.255 | 51.450 | +14.12% | +1.01% |
| seasonal_naive | — | 17.385 | 16.54% | +7.885 | 52.500 | +13.24% | +0.00% |
| xgboost_A__moderate | A | 17.421 | 16.58% | +1.190 | 47.487 | +13.06% | -0.21% |
| xgboost_A_plus_B__moderate | A+B | 17.831 | 16.97% | +1.125 | 50.473 | +11.02% | -2.57% |
| naive | — | 20.038 | 19.07% | +0.000 | 30.500 | +0.00% | -15.27% |

Positive improvement means lower MAE than the named baseline. Predictions were clipped at zero and remained unrounded for every metric.

## Representative development predictions

| Example | Week (Monday–Sunday) | Forecast | Actual | Actual − forecast |
|---|---|---:|---:|---:|
| Normal volume | 2024-06-24 to 2024-06-30 | 102.7 | 112 | +9.3 |
| Highest actual volume | 2024-11-11 to 2024-11-17 | 115.4 | 173 | +57.6 |
| Latest development week | 2024-12-23 to 2024-12-29 | 98.5 | 75 | -23.5 |

## Selected configuration and validation

- Population: every valid Building application by `AppliedDate`, regardless of issuance.
- Weeks: complete Monday–Sunday weeks assigned by Sunday ending date.
- Validation: 52 next-week forecasts ending 2024-01-07 through 2024-12-29; XGBoost refit weekly on an expanding window beginning 2020-01-12.
- Selected feature set: **A**; XGBoost configuration: **conservative**.
- Selection rule: lowest development MAE; exact ties favor the simpler model.
- Feature construction: lags and rolling means exclude the target week; calendar values describe the target week.

## Limitations and protected-test status

The source is a later administrative snapshot and may include backfills or revisions. Weekly counts do not describe application complexity, work hours, processing capacity, or causal demand drivers. One development year provides limited evidence about stability, especially for peaks and holidays. The fixed 52-week seasonal lag can shift calendar holidays between weeks.

### Prior descriptive exposure

Previously published aggregates included **2,305 Building applications** from **2025-01-01 through 2025-06-01** and **31,052 Building applications** from **2020-01-01 through 2025-06-01**, inclusive. Phase 0 also reported **1,091 complete weeks** from **2006-01-02 through 2026-11-29**, with **130,938 Building applications** (mean **120.02**, median **118** per week) and **144,350 applications across all permit types** (mean **132.31**, median **131** per week). Both audit series had **zero empty weeks**. The published aggregates cover part or all of the protected period. The development model-selection procedure used the 2024 rolling backtest and did not use these published aggregates. Phase 1 week-level EDA stopped at **2024-12-29**. [Phase 0 audit](../../audit/phase0_audit.md)

The selected design is frozen in `configs/forecasting.yaml`, but the protected 2025 backtest has not been authorized or executed.

## Verdict

**READY FOR FINAL EVALUATION**
