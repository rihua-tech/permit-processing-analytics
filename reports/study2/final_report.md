# Study 2 retrospective holdout results

**retrospective, field-availability assumption**

## Selection and cohort

The frozen development selection was attribute-enhanced XGBoost with the absolute-error objective, depth 3, and raw-day targets. Selection used 2022 H1 and H2 development MAE. The Project Owner separately authorized one 2024 H2 evaluation and post-selection permutation diagnostics after independent review.

The scoring window was July 1 through December 31, 2024. Strict 18-calendar-month training maturity at July 1, 2024 limited training to applications through December 31, 2022. Training had 15,964 qualifying labels from 18,189 applications. The holdout scored 2,458 qualifying labels from 2,777 applications (88.51%). Coverage counts valid issuance within the inclusive 18-calendar-month window.

## Development and holdout metrics

*retrospective, field-availability assumption*

| Model | 2022 development mean MAE | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|---:|
| Global Median | 89.825 | 79.740 | 115.997 | -0.191 |
| Permit-Type Median | 71.758 | 65.811 | 99.535 | 0.123 |
| Selected XGBoost | 65.304 | 56.599 | 88.694 | 0.303 |

MAE and RMSE are in calendar days. Development MAE is the equal-weight average of the two folds. Holdout is a separate cohort with a later training window.

| Holdout comparison | Reference | MAE reduction (days) | Relative reduction |
|---|---|---:|---:|
| Permit-Type Median | Global Median | 13.928 | 17.47% |
| Selected XGBoost | Permit-Type Median | 9.212 | 14.00% |
| Selected XGBoost | Global Median | 23.140 | 29.02% |

Permit type alone accounts for the first improvement. The ML gain beyond the strongest baseline is the second comparison. Their day reductions add to the total gain over Global Median. The percentages have different denominators.

The matched Set A feature comparisons and the squared-error versus absolute-error comparisons are descriptive development results. The two Set A absolute-error references were diagnostic fits made in Study 2. The frozen Study 1 comparison scores come from the original model and objective grid. No matched Set A model was scored on the Study 2 holdout.

## Permit-category performance

*retrospective, field-availability assumption*

| Permit category | Applications | Labels | Coverage | Global MAE | Type MAE | XGBoost MAE | XGBoost RMSE | XGBoost R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Addition/Alteration | 2,033 | 1,868 | 91.88% | 62.202 | 62.437 | 52.942 | 87.609 | 0.048 |
| Change of Use Only - No Construction | 11 | 9 | 81.82% | 69.667 | 70.222 | 65.730 | 86.038 | -0.022 |
| New | 602 | 473 | 78.57% | 160.304 | 88.066 | 75.777 | 99.521 | 0.132 |
| Temporary | 47 | 30 | 63.83% | 40.700 | 30.833 | 60.242 | 68.904 | -1.473 |
| Tenant Improvment | 84 | 78 | 92.86% | 27.359 | 24.615 | 25.442 | 36.707 | -0.091 |

The selected model lowered MAE relative to both baselines for Addition/Alteration, New, and Change of Use Only. Permit-Type Median still had lower MAE for Temporary and Tenant Improvment (the source spelling). Temporary and Change of Use Only have small labeled samples, and coverage varies by category. These slices support review of uneven performance. They do not authorize a category-specific model switch.

## Residual analysis

*retrospective, field-availability assumption*

Residual is actual minus predicted calendar days. Positive residuals indicate underprediction.

| Model | Mean residual | Median residual | Under | Over | Exact | P90 absolute error |
|---|---:|---:|---:|---:|---:|---:|
| Global Median | +46.487 | +12.000 | 1,338 | 1,111 | 9 | 194.000 |
| Permit-Type Median | +27.297 | +1.000 | 1,240 | 1,201 | 17 | 167.000 |
| Selected XGBoost | +16.059 | -3.465 | 1,099 | 1,358 | 1 | 135.868 |

The selected model overpredicted more often than it underpredicted, but the positive mean residual shows that long underpredictions outweighed those overpredictions in days. The 90th percentile absolute error is still about 136 days. A point estimate is not a reliable promise for an individual applicant.

## Post-selection permutation importance

*retrospective, field-availability assumption*

Each of the 12 original predictors was permuted separately before fixed preprocessing, with 10 repeats and seed 20261203. Values are changes in MAE from the unpermuted holdout score. Standard deviations describe variation across repeats, not confidence intervals.

| Predictor | Mean MAE increase (days) | SD (days) |
|---|---:|---:|
| EstProjectCost | 20.771 | 0.593 |
| PermitTypeDesc | 12.416 | 0.678 |
| PermitClass | 1.418 | 0.128 |
| OriginalZip | 0.681 | 0.074 |
| applications_prior_7d | 0.079 | 0.041 |
| applications_prior_30d | 0.030 | 0.031 |
| application_month | 0.028 | 0.012 |
| issuances_prior_30d | 0.025 | 0.021 |
| application_day_of_week | 0.009 | 0.014 |
| applications_prior_90d | 0.006 | 0.007 |
| application_quarter | -0.001 | 0.003 |
| issuances_prior_90d | -0.003 | 0.004 |

Estimated cost and permit subtype had the largest measured importance for this fitted model. Correlated predictors can mask or redistribute apparent importance. The results describe reliance on snapshot values and cannot establish causation or historical availability at intake. This diagnostic did not change model selection.

## Business interpretation and limitations

Use Permit-Type Median as a transparent retrospective benchmark. The selected model demonstrates incremental accuracy for the labeled cohort, especially for New and Addition/Alteration permits, and merits review for planning use. Before operational use, verify which attribute values actually exist at intake and validate the model with those values. Review error by permit category and retain human judgment for long or atypical cases.

The target describes time to issuance conditional on valid issuance within 18 months. It does not estimate issuance probability or durations for applications without qualifying labels. The 2024 H2 period had prior pooled descriptive exposure. Historical values may reflect revisions or backfills, and zero cost may mean not collected. The consumed Study 1 2025 H1 test supplied no Study 2 scores. The two studies' holdout MAEs are from different cohorts and are not a head-to-head comparison.

## Provenance and figures

- Frozen development specification: `attribute_enhanced__xgboost_absolute_error__depth_3__raw`.
- Holdout attempt started at `2026-12-04T21:19:59.899276+00:00`.
- Selection SHA-256: `16aaa9abab47b530c78a5f2ca26af41e75544bcd75a1699f40312a9cd08b12ff`.
- Aggregate holdout metrics SHA-256: `e6becad49e85ddc63bc3a068e23e66e56ad782dd9127937b7a99d686f868ff5a`.
- Local prediction SHA-256: `d821f0f0c45c06ca95d4a540b09340005a7d71d5ca1760f06749092af44a391d`.
- [holdout_category_mae.png](holdout_category_mae.png)
- [holdout_residuals.png](holdout_residuals.png)
- [holdout_permutation_importance.png](holdout_permutation_importance.png)
