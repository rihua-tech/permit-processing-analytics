# Seattle Building Permit Analytics

How long should applicants plan for a building permit, and how many new applications should the intake team expect next week? This project uses Seattle permit records to answer both questions with historical baselines and XGBoost.

[**Download the one-page Business Decision Brief (PDF)**](reports/decision_brief.pdf) · [Markdown brief](reports/decision_brief.md)

## Business Questions & Answers

### Q1. How long will a building permit take to be issued?

**60.0 days was the actual median, and 49.3 days was the median of model predictions.** These summarize the 2024 H2 holdout among Building permits issued within 18 calendar months. XGBoost achieved **14.0% lower mean absolute error (MAE)** than Permit-Type Median, and **46.5%** of its predictions were within 30 days of the actual duration.

| Permit type | Evaluable permits | Middle 50% (days) | Actual median (days) | Model MAE (days) |
|---|---:|---:|---:|---:|
| Addition/Alteration | 1,868 | 2.0–101.2 | 40.0 | 52.9 |
| New | 473 | 134.0–249.0 | 190.0 | 75.8 |
| Tenant Improvement | 78 | 19.5–53.0 | 34.0 | 25.4 |

The middle 50% represents the historical interquartile range of observed processing times among evaluable permits, not a model prediction interval.

### Q2. How many new building permit applications will be received next week?

**97.6 applications forecast, 94 received** in the December 22–28, 2025 historical backtest week. The 2020–2023 weekly median was **112 applications**. Across 52 weeks of historical backtesting in 2025, the model missed by **13.2 applications per week** on average and achieved **25.7% lower MAE** than Seasonal Naive. A live forecast would require current intake data and separate validation.

## Model Performance

MAE is the average absolute miss. WAPE expresses total absolute error as a percentage of actual volume.

| Time to issuance · 2024 H2 holdout | MAE (days) |
|---|---:|
| Global Historical Median | 79.7 |
| Permit-Type Median | 65.8 |
| XGBoost | **56.6** |

| Weekly intake · 2025 backtest | MAE (applications/week) | WAPE |
|---|---:|---:|
| Naive | 20.0 | 18.3% |
| Seasonal Naive | 17.7 | 16.2% |
| XGBoost | **13.2** | **12.1%** |

Study 1 kept the Global Historical Median after calendar and workload models failed to beat it in development. Its protected 2025 H1 test yielded 69.9 days MAE and −0.120 R². Study 2’s improvement is measured against baselines scored on its own holdout. For forecasting, the gain over Seasonal Naive was 3.1% in 2024 development, smaller than in the final backtest.

## Business Insights & Recommendations

**Set broad applicant expectations using observed permit-type ranges.** These describe historical variation. Individual prediction intervals require separate analysis. Permit-Type Median had lower MAE for Temporary and Tenant Improvement. Change of Use Only (9) and Temporary (30) had too few evaluable permits for firm conclusions.

![Actual and predicted median processing time by permit type](reports/study2/business_actual_vs_predicted_by_permit_type.png)

**Use weekly forecasts to plan routine intake.** Check holidays and unusual demand before acting. Use case details for individual scheduling and capacity data for staffing. The backtest provides limited evidence about peaks.

![Actual and predicted weekly Building applications in the 2025 backtest](reports/phase4/final_actual_vs_predicted.png)

**Verify cost data before operational use.** Shuffling estimated project cost increased Study 2 MAE the most (20.8 days). Permutation importance measures model reliance. It cannot establish causation or isolate a feature’s contribution to the gain over a baseline.

![Study 2 holdout permutation importance measured by the increase in MAE](reports/study2/holdout_permutation_importance.png)

## Data & Methodology

The Seattle snapshot contains 194,564 records. The observation cutoff was December 1, 2026. Regression used chronological splits and admitted training labels only when the 18-month observation window ended before the prediction date. Forecasting counted Building applications in complete Monday–Sunday weeks regardless of later issuance. Model selection used the 2024 rolling backtest, with 2025 reserved for final scoring. [Data provenance](data/README.md) · [Locked analysis plan](analysis_plan.md)

## Technical Skills

- **Python and pandas** for snapshot auditing, date validation, and historical workload features.
- **scikit-learn and XGBoost** for regression, lag-based forecasting, baseline comparisons, and error diagnostics.
- **Matplotlib, Jupyter, pytest, Ruff, and GitHub Actions** for reporting and reproducible quality checks.

## Key Limitations

- **Research design.** Study 2 was designed after Study 1’s protected 2025 H1 results and category errors were known. It ran once on a different period, the retrospective 2024 H2 holdout, with prior descriptive exposure. Earlier aggregate counts also overlapped the forecasting backtest. [Study 2 amendment](docs/study2_amendment.md#4-temporal-validation-and-prior-exposure) · [Forecast evaluation design](reports/phase4/final_report.md#evaluation-design-and-provenance)
- **Regression coverage and inputs.** Only 2,458 of 2,777 holdout applications (88.5%) received valid issuance within 18 months. The model cannot estimate issuance probability. Elapsed time can include applicant waiting. Historical intake values for permit type, class, ZIP, and estimated cost are unverified and may reflect later revisions. Study 2 uses a retrospective, field-availability assumption.
- **Peak-week evidence.** Both qualifying peak weeks were underpredicted, and both baselines had lower peak-week MAE. One final year and two peak weeks offer limited evidence for surge planning.

## Reports & Notebooks

Start with the two executed notebooks. Both display saved results and figures.

- [Permit processing time](notebooks/01_permit_processing_time.ipynb) · [EDA report](reports/phase1_cleaning_eda_report.md) · [Study 1 report](reports/phase3_regression_report.md) · [Study 2 holdout](reports/study2/final_report.md) · [Permit-type insights](reports/study2/business_insights.md)
- [Weekly workload forecasting](notebooks/02_weekly_workload_forecasting.ipynb) · [Final report](reports/phase4/final_report.md) · [Weekly predictions](reports/phase4/final_weekly_predictions.md) · [Provenance](reports/phase4/final_evaluation_provenance.json)

## Reproducibility & Project Structure

The saved results and consolidated notebooks can be viewed without the raw data. For local development reproduction, use the fingerprint-verified snapshot and fresh ignored scratch paths. Protected evaluations are consumed. [Reproduction guide and notebook history](docs/reproduction.md)

[`src/`](src/) and [`tests/`](tests/) hold the implementation and checks. [`configs/`](configs/) and [`audit/`](audit/) record the approved methods and input checks. [`reports/`](reports/) holds saved results, and [`notebooks/`](notebooks/) holds the two executed walkthroughs.

## License

The project uses the [MIT License](LICENSE). The City of Seattle lists the dataset as Public Domain. [Data source and licensing](data/README.md#licensing-and-version-limits)
