# Phase 3 Regression Report

## Review status

**Phase 3 Step B is ready for final technical review.** The independent Step A review approved
Historical Median on raw days. The project owner separately authorized one protected evaluation
on 2026-12-04. That evaluation completed once under the approved specification.

## Scope and target

The business question is: at the date SDCI accepts a complete Building application, how many
calendar days will elapse before issuance, conditional on a valid issuance within 18 calendar
months? The ML candidates use the eight approved Feature Set A predictors. Historical Median
uses only qualifying training labels. Permit category is reserved for evaluation grouping.

## Development comparison

| Candidate | 2022 H1 MAE | 2022 H2 MAE | 2023 H1 MAE | Mean MAE | MAE population standard deviation | Mean fold-level relative MAE improvement (%) | Relative improvement between mean MAEs (%) | Mean RMSE | Mean R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_median__global_median__raw | 88.930 | 90.720 | 80.713 | 86.788 | 4.357 | 0.000 | 0.000 | 133.414 | -0.252 |
| random_forest__depth_none_leaf_10__log1p | 93.241 | 92.670 | 84.987 | 90.299 | 3.764 | -4.098 | -4.046 | 141.627 | -0.412 |
| random_forest__depth_12_leaf_5__log1p | 93.334 | 92.732 | 84.995 | 90.353 | 3.797 | -4.158 | -4.109 | 141.732 | -0.414 |
| xgboost__depth_5__log1p | 93.224 | 92.666 | 85.377 | 90.422 | 3.575 | -4.251 | -4.188 | 141.453 | -0.408 |
| ridge__alpha_10__log1p | 92.708 | 93.710 | 84.888 | 90.435 | 3.944 | -4.239 | -4.203 | 141.906 | -0.417 |
| ridge__alpha_1__log1p | 92.945 | 93.829 | 84.872 | 90.548 | 4.030 | -4.365 | -4.333 | 142.063 | -0.420 |
| xgboost__depth_3__log1p | 93.241 | 92.474 | 86.149 | 90.621 | 3.178 | -4.506 | -4.417 | 141.894 | -0.418 |
| random_forest__depth_none_leaf_10__raw | 92.782 | 94.656 | 85.488 | 90.975 | 3.955 | -4.862 | -4.825 | 120.280 | -0.018 |
| random_forest__depth_12_leaf_5__raw | 92.996 | 94.554 | 85.532 | 91.027 | 3.937 | -4.923 | -4.885 | 120.192 | -0.016 |
| xgboost__depth_5__raw | 93.974 | 95.060 | 84.990 | 91.341 | 4.513 | -5.252 | -5.247 | 121.320 | -0.036 |
| ridge__alpha_10__raw | 93.836 | 92.154 | 89.953 | 91.981 | 1.590 | -6.182 | -5.984 | 121.149 | -0.033 |
| xgboost__depth_3__raw | 94.693 | 95.686 | 85.742 | 92.041 | 4.472 | -6.062 | -6.053 | 121.396 | -0.037 |
| ridge__alpha_1__raw | 94.078 | 91.998 | 90.048 | 92.041 | 1.645 | -6.255 | -6.054 | 121.650 | -0.041 |

The selected candidate is `historical_median__global_median__raw` with mean development MAE
**86.788 days** and a
3.512-day lead over runner-up `random_forest__depth_none_leaf_10__log1p`. Its fold MAE population
standard deviation is 4.357 days.

For the best ML candidate, the **mean fold-level relative MAE improvement** was
-4.098%. This averages
the percentage improvement against each fold's baseline. The **relative improvement between mean
MAEs** was -4.046%.
This compares the two arithmetic mean MAEs using the mean baseline MAE as the denominator.

## Selected-candidate fold metrics

| Fold | MAE (days) | RMSE (days) | R² | Improvement vs. fold baseline |
|---|---:|---:|---:|---:|
| 2022_h1 | 88.930 | 136.681 | -0.270 | 0.000% |
| 2022_h2 | 90.720 | 137.716 | -0.273 | 0.000% |
| 2023_h1 | 80.713 | 125.846 | -0.213 | 0.000% |

Among ML candidates, **log1p** produced the lower best mean MAE at
90.299 days versus
90.975 days for the
other target scale.

Historical Median predicts a constant within each fold, so conventional feature importance is
inapplicable. Any optional ML feature importance would be diagnostic analysis of a non-selected
model. All ML candidates underperformed Historical Median on mean development MAE. Every
raw-scale ML candidate had lower mean RMSE and higher mean R² than both its matched log-scale
candidate and Historical Median. Weak feature signal and differences between training losses and
the MAE selection metric are plausible explanations for the MAE ranking. The comparisons do not
establish a cause.

## Full candidate fold metrics

| Candidate | Fold | MAE (days) | RMSE (days) | R² | Improvement vs. fold baseline |
|---|---|---:|---:|---:|---:|
| historical_median__global_median__raw | 2022_h1 | 88.930 | 136.681 | -0.270 | 0.000% |
| historical_median__global_median__raw | 2022_h2 | 90.720 | 137.716 | -0.273 | 0.000% |
| historical_median__global_median__raw | 2023_h1 | 80.713 | 125.846 | -0.213 | 0.000% |
| random_forest__depth_none_leaf_10__log1p | 2022_h1 | 93.241 | 146.321 | -0.455 | -4.847% |
| random_forest__depth_none_leaf_10__log1p | 2022_h2 | 92.670 | 143.424 | -0.381 | -2.150% |
| random_forest__depth_none_leaf_10__log1p | 2023_h1 | 84.987 | 135.136 | -0.398 | -5.296% |
| random_forest__depth_12_leaf_5__log1p | 2022_h1 | 93.334 | 146.495 | -0.459 | -4.951% |
| random_forest__depth_12_leaf_5__log1p | 2022_h2 | 92.732 | 143.527 | -0.383 | -2.218% |
| random_forest__depth_12_leaf_5__log1p | 2023_h1 | 84.995 | 135.173 | -0.399 | -5.305% |
| xgboost__depth_5__log1p | 2022_h1 | 93.224 | 145.339 | -0.436 | -4.828% |
| xgboost__depth_5__log1p | 2022_h2 | 92.666 | 143.279 | -0.378 | -2.145% |
| xgboost__depth_5__log1p | 2023_h1 | 85.377 | 135.741 | -0.411 | -5.779% |
| ridge__alpha_10__log1p | 2022_h1 | 92.708 | 144.621 | -0.422 | -4.248% |
| ridge__alpha_10__log1p | 2022_h2 | 93.710 | 145.971 | -0.430 | -3.296% |
| ridge__alpha_10__log1p | 2023_h1 | 84.888 | 135.125 | -0.398 | -5.173% |
| ridge__alpha_1__log1p | 2022_h1 | 92.945 | 144.873 | -0.427 | -4.514% |
| ridge__alpha_1__log1p | 2022_h2 | 93.829 | 146.229 | -0.435 | -3.427% |
| ridge__alpha_1__log1p | 2023_h1 | 84.872 | 135.088 | -0.397 | -5.153% |
| xgboost__depth_3__log1p | 2022_h1 | 93.241 | 145.504 | -0.439 | -4.847% |
| xgboost__depth_3__log1p | 2022_h2 | 92.474 | 143.105 | -0.375 | -1.934% |
| xgboost__depth_3__log1p | 2023_h1 | 86.149 | 137.074 | -0.439 | -6.736% |
| random_forest__depth_none_leaf_10__raw | 2022_h1 | 92.782 | 123.239 | -0.032 | -4.331% |
| random_forest__depth_none_leaf_10__raw | 2022_h2 | 94.656 | 122.873 | -0.013 | -4.339% |
| random_forest__depth_none_leaf_10__raw | 2023_h1 | 85.488 | 114.728 | -0.008 | -5.916% |
| random_forest__depth_12_leaf_5__raw | 2022_h1 | 92.996 | 123.230 | -0.032 | -4.571% |
| random_forest__depth_12_leaf_5__raw | 2022_h2 | 94.554 | 122.742 | -0.011 | -4.226% |
| random_forest__depth_12_leaf_5__raw | 2023_h1 | 85.532 | 114.603 | -0.006 | -5.970% |
| xgboost__depth_5__raw | 2022_h1 | 93.974 | 124.899 | -0.060 | -5.671% |
| xgboost__depth_5__raw | 2022_h2 | 95.060 | 123.528 | -0.024 | -4.784% |
| xgboost__depth_5__raw | 2023_h1 | 84.990 | 115.534 | -0.022 | -5.300% |
| ridge__alpha_10__raw | 2022_h1 | 93.836 | 123.980 | -0.045 | -5.516% |
| ridge__alpha_10__raw | 2022_h2 | 92.154 | 124.156 | -0.035 | -1.581% |
| ridge__alpha_10__raw | 2023_h1 | 89.953 | 115.312 | -0.018 | -11.449% |
| xgboost__depth_3__raw | 2022_h1 | 94.693 | 124.998 | -0.062 | -6.480% |
| xgboost__depth_3__raw | 2022_h2 | 95.686 | 122.815 | -0.012 | -5.475% |
| xgboost__depth_3__raw | 2023_h1 | 85.742 | 116.374 | -0.037 | -6.231% |
| ridge__alpha_1__raw | 2022_h1 | 94.078 | 124.662 | -0.056 | -5.788% |
| ridge__alpha_1__raw | 2022_h2 | 91.998 | 124.936 | -0.048 | -1.409% |
| ridge__alpha_1__raw | 2023_h1 | 90.048 | 115.353 | -0.019 | -11.566% |

## Leakage prevention and reproducibility

- Training eligibility uses `AppliedDate + 18 calendar months < T`; valid issuance on the
  anniversary remains an inclusive label.
- Every training issuance precedes its prediction origin, and training and evaluation masks do
  not overlap.
- Ridge encoding and scaling are fitted inside each training-fold pipeline. Tree models use the
  approved integer predictors without scaling.
- All candidates use identical fold labels. Metrics are calculated on unrounded calendar-day
  predictions after finite-value validation and clipping only at zero.
- Phase 2 artifacts and the original snapshot matched their approved SHA-256 fingerprints.
- The approved metadata may contain protected outcomes. The development workflow excludes those
  outcomes from training and evaluation arrays and metrics.
- The three development folds contain 2,510/2,740, 5,132/2,525, and 8,026/2,356
  training/evaluation labels respectively.

## Development limitations

The regression estimates duration conditional on issuance within 18 calendar months. The
snapshot may include historical revisions, and elapsed issuance time can include time spent
awaiting applicant action. The candidate configuration and hashes are available. Version-control
evidence cannot independently establish that the configuration predates every development
evaluation.

## Protected final evaluation

Final training used origin 2025-01-01 and strict eligibility
`AppliedDate + 18 calendar months < T`. The latest eligible application was
2023-06-30. The median of the 18,320
qualifying labels from 20,855 eligible applications was
**49 calendar days**.

The test covers applications from 2025-01-01 through
2025-06-01, inclusive. Valid issuance by the inclusive 18-calendar-month
anniversary provided **2,071** labels out of **2,305**
applications, or **89.85% coverage**.

| Metric | Mean across development folds | Protected final test |
|---|---:|---:|
| MAE (calendar days) | 86.788 | **69.867** |
| RMSE (calendar days) | 133.414 | 103.320 |
| R² | -0.252 | -0.120 |

The selected model and Historical Median baseline are the same fitted predictor, so their
metrics are identical and relative MAE improvement is **0.000%**. Final MAE was
**16.920 days lower** than mean development
MAE. This is a descriptive comparison across cohorts and training windows. It does not establish
concept drift or identify a cause.

### Error distribution and direction

Signed error is **actual minus predicted days**. Positive values are underpredictions.
Mean signed error was **+33.875 calendar days**.

| Direction | Qualifying labels | Share |
|---|---:|---:|
| Underpredicted | 1,059 | 51.13% |
| Overpredicted | 1,001 | 48.33% |
| Exact | 11 | 0.53% |

| Absolute error statistic | Calendar days |
|---|---:|
| Median | 48.0 |
| 75th percentile | 77.0 |
| 90th percentile | 169.0 |
| 95th percentile | 237.0 |
| Maximum | 495.0 |

### Errors by permit category

Category is used for evaluation grouping. Counts and coverage include all applications in the
category. Error metrics use qualifying labels. Undefined metrics appear as N/A and are stored
as JSON null. Category names follow the source.

| Permit category | Applications | Qualifying labels | Coverage | MAE (days) | RMSE (days) | R² |
|---|---:|---:|---:|---:|---:|---:|
| Addition/Alteration | 1,830 | 1,679 | 91.75% | 57.582 | 87.221 | -0.033 |
| Change of Use Only - No Construction | 10 | 7 | 70.00% | 49.857 | 60.442 | -0.092 |
| New | 393 | 319 | 81.17% | 142.486 | 169.005 | -1.934 |
| Temporary | 13 | 11 | 84.62% | 15.909 | 20.170 | -0.367 |
| Tenant Improvment | 59 | 55 | 93.22% | 37.036 | 59.321 | -0.001 |

### Business interpretation

The fitted median gives planners a single historical reference point for applications that
issue within the window. A 49-day prediction for every case has limited value for individual
decisions. Underprediction and overprediction occurred at similar rates, but the long issuance
times produced larger misses and a positive mean signed error. Half of absolute errors were at
most 48 days, and one in ten exceeded 169 days.

Addition/Alteration accounts for most qualifying labels, so its performance has the largest
influence on overall MAE. New permits had more than twice its MAE and lower label coverage.
Change of Use and Temporary had only 7 and 11 qualifying labels. Those error estimates can move
substantially with a few cases. Differences in category coverage also limit direct comparisons.

The target is elapsed calendar days from accepted application to valid issuance within the
inclusive 18-month window. The 234 applications without a qualifying label contribute to
coverage only. The model does not estimate their durations or the probability of issuance.
The snapshot may contain later revisions, and issuance times can include applicant waiting.
Conventional feature importance is **Not Applicable** because the selected model uses no
predictors. Feature Set B remains an optional retrospective experiment and has not been executed.

### Evaluation provenance

The evaluator reconciled the final cohort with the approved Phase 2 split before fitting.
The local authorization and attempt receipt, together with the saved aggregate results, are
consistent with one completed evaluation. The local records are editable and do not constitute
an immutable external audit log. The aggregate JSON records approval, run status, software
versions, input fingerprints, and the digest of the Git-ignored predictions.
The frozen Step A selection file retains its original review status as part of
the authorized byte sequence. The Step B status is recorded in the [final metrics JSON](phase3_final_test_metrics.json).

| Authorized artifact | SHA-256 |
|---|---|
| Frozen selection | `23ac08537a0e4833778ce5710cedb256eb45a9e9b4eb3d4ec195ae71e55b00f6` |
| Regression configuration | `5c1524e468c646843b8802a4ad84f908a60299694ec3512d16413b58aff78f0c` |

### Error-analysis figures

1. [Actual time to issuance](figures/phase3_final_actual_durations.png) places the fitted median
   against the labeled cohort's distribution.
2. [Absolute error distribution](figures/phase3_final_absolute_error.png) shows the share of
   cases within any given error threshold.
3. [MAE by permit category](figures/phase3_final_category_mae.png) shows both errors and
   qualifying sample sizes.
