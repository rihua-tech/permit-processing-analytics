# Seattle Building Permit Analytics

Processing Time Prediction & Workload Forecasting

Business Decision Brief · December 2026

Historical analysis only. Operational use requires further validation.

## Permit processing time

**60.0 days** actual median · **49.3 days** median of model predictions

2024 H2 holdout medians across evaluable permits.

### Study 2 mean absolute error (days)

| Model | MAE |
|---|---:|
| Global Median | 79.7 |
| Permit-Type Median | 65.8 |
| XGBoost | 56.6 |

**14.0% lower MAE** than Permit-Type Median. **46.5%** of predictions within 30 days.

## Weekly application volume

**97.6 applications** forecast · **94 applications** actual

December 22-28, 2025 backtest. The 2020-2023 median was 112 applications per week.

### 2025 backtest MAE (applications/week)

| Model | MAE |
|---|---:|
| Naive | 20.0 |
| Seasonal Naive | 17.7 |
| XGBoost | 13.2 |

**12.1% WAPE** across 52 weeks. MAE vs. Seasonal Naive fell **3.1%** in 2024 development
and **25.7%** in the 2025 final backtest.

## 2024 H2 permit types

| Permit type | Evaluable permits | Middle 50% (days) | Actual median (days) | Model MAE (days) |
|---|---:|---:|---:|---:|
| Addition/Alteration | 1,868 | 2.0-101.2 | 40.0 | 52.9 |
| New | 473 | 134.0-249.0 | 190.0 | 75.8 |
| Tenant Improvement | 78 | 19.5-53.0 | 34.0 | 25.4 |

Ranges show past durations. Individual prediction intervals require separate analysis. The table
omits Change of Use Only (9) and Temporary (30) due to small samples. Permit-Type Median had
lower MAE for Temporary and Tenant Improvement.

## Business Takeaways

**Use for.** Broad applicant expectations and routine intake planning.

**Not for.** Individual issuance deadlines, reliable peak-week prediction, or staffing decisions based on application counts alone.

## Key Limitations

**Research design.** We designed Study 2 after seeing Study 1's protected 2025 H1 results and
category errors. We evaluated it once on a different period, 2024 H2. Earlier descriptive
summaries already included holdout data.

**Data reliability.** In 2024 H2, 2,458 of 2,777 applications (88.5%) had valid issuance within
18 months. Intake-time permit type, class, ZIP, and estimated cost are unverified (retrospective,
field-availability assumption). Shuffling `EstProjectCost` raised MAE the most (20.8 days),
showing model reliance without establishing cause.

**Forecast reliability.** Only two weeks qualified as peaks. XGBoost underpredicted both,
and both baselines had lower peak-week MAE.

[Permit-type results](study2/business_insights.md) ·
[Study 2 report](study2/final_report.md) ·
[Study 2 amendment](../docs/study2_amendment.md#4-temporal-validation-and-prior-exposure) ·
[Forecasting report](phase4/final_report.md) ·
[Project repository](https://github.com/rihua-tech/permit-processing-analytics)
