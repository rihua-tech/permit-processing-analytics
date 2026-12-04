# Study 2 business insights: predicted permit processing time

## Direct answer

The saved Study 2 model provides a rough retrospective planning estimate for building permits with valid issuance within 18 calendar months. In the 2,458 evaluable 2024 H2 permits, historical actual processing averaged **94.5 days** with a median of **60.0 days**. Model predictions averaged **78.4 days** with a median of **49.3 days**. The predicted mean was about 17% lower than the observed mean.

Prediction error averaged **56.6 days** in absolute terms. Half of the predictions were within **34.1 days**, 46.5% were within 30 days, 68.6% were within 60 days, and 90% of absolute errors were no more than **135.9 days**.

319 of 2,777 applications (11.49%) had no valid issuance within 18 calendar months. This group can include later issuances. The duration estimates apply only to the qualifying cohort.

## Overall actual and predicted processing-time distributions

All values are calendar days.

| Distribution point | Historical actual | Model predicted |
|---|---:|---:|
| Minimum | 0.0 | 0.0 |
| 10th percentile | 0.0 | 8.6 |
| 25th percentile | 5.0 | 16.3 |
| Median | 60.0 | 49.3 |
| Mean | 94.5 | 78.4 |
| 75th percentile | 148.0 | 95.6 |
| 90th percentile | 242.0 | 221.7 |
| Maximum | 546.0 | 354.2 |

Historical actual time is the observed interval from acceptance to valid issuance. Model-predicted time is the saved estimate made from the approved Study 2 fields. Prediction error is the difference between those two values for an evaluable permit.

## Processing time by permit type

| Permit type | Evaluable samples | Actual P25 (days) | Median actual days | Actual P75 (days) | Median predicted days | MAE (days) | Within 30 days | Label coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 2,458 | 5.0 | 60.0 | 148.0 | 49.3 | 56.6 | 46.5% | 88.51% |
| Addition/Alteration | 1,868 | 2.0 | 40.0 | 101.2 | 35.7 | 52.9 | 50.2% | 91.88% |
| Change of Use Only - No Construction **(limited evidence)** | 9 | 3.0 | 88.0 | 109.0 | 50.3 | 65.7 | 22.2% | 81.82% |
| New | 473 | 134.0 | 190.0 | 249.0 | 222.3 | 75.8 | 28.1% | 78.57% |
| Temporary **(limited evidence)** | 30 | 3.0 | 15.0 | 40.8 | 45.7 | 60.2 | 26.7% | 63.83% |
| Tenant Improvment | 78 | 19.5 | 34.0 | 53.0 | 30.9 | 25.4 | 78.2% | 92.86% |

P25–P75 spans the middle half of observed historical processing times. These percentiles describe variability across past permits and do not define a prediction interval for an individual permit. Within 30 days is the share of evaluable predictions with an absolute error of 30 calendar days or less. It describes reliability on the saved holdout and played no role in model selection.

Rows with fewer than 50 evaluable permits are flagged as limited evidence. Use those figures cautiously for planning.

Addition/Alteration predictions were about 25 days short on average, driven by long-duration cases. Predictions were higher than actual duration for 68% of New permits and 80% of Temporary permits. New permit estimates already tend to run high, and individual errors can be substantial in either direction.

The share without qualifying issuance was about 21% for New permits and 36% for Temporary permits.

Absolute-error training favors a conditional median. That objective does not target the conditional mean or guarantee unbiased predictions.

Tenant Improvment (source spelling) had the lowest category MAE at 25.4 days. New permits had the highest at 75.8 days. The selected model improved on both prespecified baselines for Addition/Alteration, New, and Change of Use Only. The permit-type historical median remained more accurate for Temporary and Tenant Improvment.

![Median actual and predicted processing days by permit type](business_actual_vs_predicted_by_permit_type.png)

## Representative real predictions

Eight real examples were selected deterministically from the saved predictions: one typical-error case per observed permit type, the most accurate remaining case, the largest-error remaining case, and a final case chosen to broaden estimated-cost coverage. The private table includes permit type, estimated cost, cost level, predicted days, actual days, absolute error, and the selection reason. It contains no permit identifiers or addresses and remains under `local/study2/`; individual values are intentionally not published in this report.

## Business use and recommendations

1. Give applicants a rough estimate alongside the historical range for similar permits. Use case-specific information to assess scheduling risk.
2. For aggregate planning, start with historical actual duration distributions by permit type. A sum of median-oriented predictions can misstate total elapsed time. Elapsed time includes periods awaiting applicant action. Staffing decisions require separate data on labor hours and available capacity.
3. Before operational use, verify that every Study 2 attribute reflects the value available at intake, then validate the frozen approach prospectively on untouched data.
4. Monitor coverage and category-level error; retain human review for unusual, costly, or high-impact applications.

## Limitations

- The target is conditional time-to-issuance for permits receiving valid issuance within 18 calendar months; it does not predict whether a permit will be issued.
- Study 2 uses the retrospective, field-availability assumption. Historical intake-time attribute values remain unverified and may include later revisions.
- The 2024 H2 holdout had prior descriptive exposure and is consumed; it cannot be used for further model selection, tuning, or evaluation.
- Individual prediction errors remain substantial, including long underpredictions.
- Historical estimates are not guaranteed issuance dates and do not establish causal effects or operational readiness.

This analysis uses only saved authorized predictions and approved attributes. It does not retrain a model, generate new predictions, or begin Phase 4.
