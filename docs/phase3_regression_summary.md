# Phase 3 regression summary

Phase 3 addresses calendar days from acceptance to issuance for Seattle Building permit
applications with valid issuance within 18 calendar months. The studies use the same strict
training maturity rule. They differ in predictors, selection folds, and holdout dates.

## Direct business answer

Study 2 provides a rough retrospective estimate for building permits with valid issuance within
18 calendar months. For 2,458 evaluable permits in the 2024 H2 holdout, predictions averaged
**78.4 calendar days**, about **17% lower** than the actual mean of **94.5 days**. Predicted and
actual medians were **49.3** and **60.0 days**, respectively. Mean absolute error was **56.6 days**,
and 46.5% of predictions came within 30 days of actual duration.

Long-duration cases drove an average underprediction of about 25 days for Addition/Alteration.
Estimates were above actual duration for 68% of New permits and 80% of Temporary permits. For
New permits, individual errors can be substantial in either direction. Absolute-error training
favors a conditional median over a conditional mean and does not guarantee unbiased predictions.
Use observed duration distributions for aggregate planning. Sums of median-oriented predictions
can misstate total elapsed time, and staffing decisions require separate data on labor and capacity.

Of the 2,777 applications, 319 (11.49%) had no valid issuance within 18 calendar months. This
includes about 21% of New and 36% of Temporary applications. Excluded cases may include later
issuances. The Change of Use Only and Temporary findings are based on small samples of 9 and 30
evaluable permits, respectively. The full report includes the observed distributions and coverage.
[Business-insights report](../reports/study2/business_insights.md) · [Aggregate summary](../reports/study2/business_summary.json)

| Study | Development result | Protected evaluation |
|---|---|---|
| Study 1, approved primary Feature Set A study | Global Historical Median won the three-fold selection with 86.788 days mean MAE. | The one-time 2025 H1 test returned 69.867 days MAE, 103.320 days RMSE, and −0.120 R² for a 49-day constant. Coverage was 2,071 of 2,305 applications (89.85%). |
| Study 2, **retrospective, field-availability assumption** | Attribute-enhanced XGBoost with absolute error, depth 3, and raw-day targets won the two-fold selection with 65.304 days mean MAE. Permit-Type Median averaged 71.758 days and Global Median averaged 89.825 days. | The one-time 2024 H2 holdout returned 56.599 days MAE, 88.694 days RMSE, and 0.303 R² for the selected model. Coverage was 2,458 of 2,777 applications (88.51%). |

## What the comparison shows

Within the Study 2 holdout, grouping the median by permit type lowered MAE from 79.740 to
65.811 days, a 13.928-day (17.47%) reduction. The selected model lowered it another 9.212 days
(14.00% relative to Permit-Type Median). Across both steps the reduction was 23.140 days
(29.02% relative to Global Median). The reductions in days add. The percentages use different
reference MAEs.

The Study 2 development comparisons of Set A and enhanced attributes use matched 2022 folds.
The Set A absolute-error references are Study 2 diagnostic fits. The squared-error and
original estimator comparison scores reuse the frozen Study 1 fold-level outputs. The Study 2
holdout compared only the selected model and the two prespecified baselines. Neither those
development comparisons nor the two studies' different holdout periods establish a
head-to-head holdout comparison of their feature sets.

For retrospective planning, retain the permit-type baseline as a transparent reference.
The incremental gain of the selected model supports evaluating its use with verified intake
values. Category results are uneven, with weaker selected-model MAE than Permit-Type Median
for Temporary and Tenant Improvment. Conditional coverage, long-tailed errors, prior
descriptive exposure, and uncertain historical field availability limit operational use.

## Records and review

- Study 1 is approved and frozen at `756571eb7163750684786aa7356c00aeda45842c`. See the
  [Study 1 report](../reports/phase3_regression_report.md).
- Study 2 development is recorded at `773a7d977928943521386be131f79d0744dd5cdb`. See the
  [development report](../reports/study2/development_report.md) and
  [frozen model selection](../reports/study2/model_selection.json).
- The separate 2024 H2 authorization covered one evaluation and post-selection permutation
  diagnostic scoring. See the [Study 2 final report](../reports/study2/final_report.md),
  [holdout metrics](../reports/study2/holdout_metrics.json), and
  [executed holdout notebook](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/study2_final_evaluation.ipynb). The notebook displays
  the business figure and links to the companion report and aggregate summary.
- Phase 3 passed independent final review and received Project Owner approval. The authorized
  Study 1 2025 H1 and Study 2 2024 H2 evaluations are consumed. The Project Owner subsequently
  authorized one Phase 4 protected 2025 forecasting backtest under Issue #5. That backtest is
  complete and approved, and its authorization is consumed.
  [Phase 4 final report](../reports/phase4/final_report.md)
