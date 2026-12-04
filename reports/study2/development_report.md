# Study 2 permit attributes development results

**retrospective, field-availability assumption**

**Selected specification: xgboost absolute error / depth 3 / raw**, with 65.304 days mean MAE. The strongest baseline was Permit-Type Median at 71.758 days. It improved mean MAE by 8.99% against the strongest baseline and won both folds.

The question is whether snapshot permit attributes help estimate calendar days to issuance for Building applications with valid issuance within the inclusive 18-month window. The two selection folds cover 2022 H1 and H2. The frozen Study 1 Set A Ridge check reproduced MAE 94.077635726851 days, a difference of 0 days against the 1e-6-day absolute tolerance.

## Development model comparison

*retrospective, field-availability assumption*

MAE and RMSE are in calendar days. Mean MAE weights the two folds equally. The Set A absolute-error variants support the objective comparison and are ineligible for selection.

| Candidate | H1 MAE | H1 RMSE | H1 R² | H2 MAE | H2 RMSE | H2 R² | Mean MAE | Qualifies |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| xgboost absolute error / depth 3 / raw | 66.116 | 105.809 | 0.239 | 64.492 | 103.668 | 0.279 | 65.304 | Yes |
| xgboost absolute error / depth 5 / raw | 66.493 | 105.375 | 0.245 | 64.491 | 103.743 | 0.278 | 65.492 | Yes |
| random forest / depth none leaf 10 / log1p | 67.610 | 111.552 | 0.154 | 66.067 | 108.981 | 0.203 | 66.839 | Yes |
| random forest / depth 12 leaf 5 / log1p | 67.868 | 111.576 | 0.154 | 65.867 | 108.518 | 0.210 | 66.868 | Yes |
| xgboost squared error / depth 3 / log1p | 68.854 | 113.356 | 0.126 | 66.363 | 108.768 | 0.206 | 67.608 | Yes |
| xgboost squared error / depth 5 / log1p | 68.957 | 114.405 | 0.110 | 66.642 | 109.020 | 0.202 | 67.799 | Yes |
| xgboost squared error / depth 3 / raw | 69.311 | 101.542 | 0.299 | 68.049 | 98.491 | 0.349 | 68.680 | Yes |
| random forest / depth none leaf 10 / raw | 69.915 | 101.589 | 0.298 | 68.358 | 98.592 | 0.348 | 69.137 | Yes |
| ridge / alpha 10 / raw | 70.676 | 100.801 | 0.309 | 67.787 | 98.952 | 0.343 | 69.231 | Yes |
| ridge / alpha 1 / raw | 70.843 | 101.477 | 0.300 | 67.977 | 98.925 | 0.343 | 69.410 | Yes |
| random forest / depth 12 leaf 5 / raw | 70.521 | 101.625 | 0.298 | 68.505 | 98.696 | 0.346 | 69.513 | Yes |
| xgboost squared error / depth 5 / raw | 70.325 | 102.571 | 0.285 | 69.439 | 99.267 | 0.339 | 69.882 | Yes |
| Permit-Type Median | 72.036 | 112.598 | 0.138 | 71.480 | 113.157 | 0.141 | 71.758 | Baseline |
| ridge / alpha 10 / log1p | 76.285 | 137.430 | -0.284 | 71.598 | 120.884 | 0.019 | 73.941 | No |
| ridge / alpha 1 / log1p | 77.468 | 141.598 | -0.363 | 71.595 | 121.384 | 0.011 | 74.532 | No |
| Global Median | 88.930 | 136.681 | -0.270 | 90.720 | 137.716 | -0.273 | 89.825 | Baseline |
| xgboost absolute error / depth 5 / raw (Set A) | 91.403 | 138.029 | -0.295 | 90.746 | 133.985 | -0.205 | 91.074 | Diagnostic only |
| xgboost absolute error / depth 3 / raw (Set A) | 91.646 | 139.318 | -0.319 | 90.991 | 134.286 | -0.210 | 91.318 | Diagnostic only |

## Matched feature comparisons

*retrospective, field-availability assumption*

Each pair uses the same development rows, estimator configuration, objective, and target scale. Reference is Set A and alternative is attribute-enhanced. The original Set A scores are frozen Study 1 fold results. Positive gains denote lower MAE, in days.

| Comparison | Reference MAE | Alternative MAE | H1 gain | H2 gain | Mean gain | Relative gain |
|---|---:|---:|---:|---:|---:|---:|
| ridge / alpha 1 / raw | 93.038 | 69.410 | +23.235 | +24.021 | +23.628 | 25.40% |
| ridge / alpha 1 / log1p | 93.387 | 74.532 | +15.477 | +22.234 | +18.855 | 20.19% |
| ridge / alpha 10 / raw | 92.995 | 69.231 | +23.160 | +24.367 | +23.763 | 25.55% |
| ridge / alpha 10 / log1p | 93.209 | 73.941 | +16.424 | +22.112 | +19.268 | 20.67% |
| random forest / depth 12 leaf 5 / raw | 93.775 | 69.513 | +22.475 | +26.048 | +24.261 | 25.87% |
| random forest / depth 12 leaf 5 / log1p | 93.033 | 66.868 | +25.465 | +26.864 | +26.165 | 28.12% |
| random forest / depth none leaf 10 / raw | 93.719 | 69.137 | +22.866 | +26.298 | +24.582 | 26.23% |
| random forest / depth none leaf 10 / log1p | 92.955 | 66.839 | +25.631 | +26.603 | +26.117 | 28.10% |
| xgboost squared error / depth 3 / raw | 95.190 | 68.680 | +25.382 | +27.637 | +26.510 | 27.85% |
| xgboost squared error / depth 3 / log1p | 92.857 | 67.608 | +24.387 | +26.111 | +25.249 | 27.19% |
| xgboost squared error / depth 5 / raw | 94.517 | 69.882 | +23.648 | +25.621 | +24.635 | 26.06% |
| xgboost squared error / depth 5 / log1p | 92.945 | 67.799 | +24.267 | +26.024 | +25.146 | 27.05% |
| xgboost absolute error / depth 3 / raw | 91.318 | 65.304 | +25.530 | +26.498 | +26.014 | 28.49% |
| xgboost absolute error / depth 5 / raw | 91.074 | 65.492 | +24.910 | +26.255 | +25.582 | 28.09% |

## Squared-error versus absolute-error comparisons

*retrospective, field-availability assumption*

Reference is squared error and alternative is absolute error, both with raw-day targets. Pairs match the feature set, fold, and XGBoost configuration.

| Comparison | Reference MAE | Alternative MAE | H1 gain | H2 gain | Mean gain | Relative gain |
|---|---:|---:|---:|---:|---:|---:|
| set a / depth 3 | 95.190 | 91.318 | +3.047 | +4.696 | +3.871 | 4.07% |
| attribute enhanced / depth 3 | 68.680 | 65.304 | +3.194 | +3.557 | +3.376 | 4.92% |
| set a / depth 5 | 94.517 | 91.074 | +2.571 | +4.314 | +3.442 | 3.64% |
| attribute enhanced / depth 5 | 69.882 | 65.492 | +3.832 | +4.948 | +4.390 | 6.28% |

## Interpretation and limits

Global Median averaged 89.825 days MAE and Permit-Type Median averaged 71.758 days. Permit subtype offers a simple way to summarize the supported training cases. Sparse or unseen types use the global training median.

Attributes lowered mean MAE in 14 of 14 matched comparisons. The largest gain was +26.510 days for xgboost squared error / depth 3 / raw. The absolute-error objective lowered mean MAE in 4 of the four raw-day comparisons. These development comparisons describe the two historical folds.

This target concerns issuance duration conditional on qualifying issuance, so it cannot estimate issuance probability. The snapshot does not verify historical intake values. ZIP, subtype, class, and cost could have been updated, and zero reported cost can mean not collected. Prior descriptive exposure limits the interpretation of the retrospective 2024 H2 holdout. Development gains cannot establish causation or intake-time performance.

The selection is frozen for independent development review. The 2024 H2 holdout remains protected and unauthorized. The consumed 2025 H1 test supplied no Study 2 scores.

## Figures

- [development_mae.png](development_mae.png)
- [matched_feature_improvement.png](matched_feature_improvement.png)
- [objective_comparison.png](objective_comparison.png)
