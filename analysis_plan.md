# Phase 1 Analysis Plan

**Status** — APPROVED AND LOCKED

**Approval date** — 2026-12-03

**Reviewed commit** — `942d216788e6e8f14a2d3d33d5e483a0203851b7`

Any subsequent methodological change requires a documented amendment and explicit approval before
implementation and before accessing final-test results. Final-test results are reserved for
evaluation of the locked design.

## Business questions and prediction tasks

This project addresses two operational questions using the Seattle Building Permits snapshot
downloaded on 2026-12-02, with an effective observation cutoff of 2026-12-01:

1. **Conditional time-to-issuance regression:** At the date SDCI accepts a complete Building
   application, how many calendar days will elapse before issuance, for applications that receive
   a valid issuance within 18 calendar months?
2. **Weekly workload forecasting:** At the end of a complete week, how many new Building
   applications will be accepted during the next complete Monday-through-Sunday week, regardless
   of whether they are later issued?

The regression population is Building applications with `AppliedDate` from 2020-01-01 through
2025-06-01, inclusive. The prediction point is the local calendar date represented by
`AppliedDate`. The regression label is `IssuedDate - AppliedDate` in calendar days, conditional on
a valid issuance on or before the inclusive 18-calendar-month anniversary. The full population
remains in coverage reporting; applications without a qualifying label are not silently dropped
from denominators. This model cannot determine whether an application will eventually be issued.

The forecasting population consists of all valid Building application events needed to construct
the historical weekly series. The primary modeling series begins in 2020; pre-2020 events may be
used for historical seasonality and lag construction.

## Cleaning and analytical populations

- Verify the approved fingerprint (103,784,673 bytes; SHA-256
  `5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4`) and exact schema before
  producing outputs. `PermitNum` must be nonblank and unique.
- Parse each date with its approved format. Report original missingness separately from non-missing
  parse failures, and fail on any parse failure.
- A valid application date is from 2005-01-01 through 2026-12-01, inclusive. A valid issuance date
  is on or after its valid application date and on or before 2026-12-01. Retain valid same-day
  issuance. Never impute a missing issuance date.
- Preserve four mutually exclusive 18-month outcomes among valid applications: issued within the
  inclusive window, issued later, invalid issuance date, and issuance not observed.
- Parse `EstProjectCost` after removing thousands separators. Preserve missing values, fail on
  unexpected non-missing parse failures, and reserve cost for optional Feature Set B.
- Flag valid durations over 1,095 days as unusually long; do not delete them. Preserve all valid
  historical application and issuance events required for later workload calculations.
- Maintain separate flags for the full regression study population, its within-window labeled
  subset, and all Building forecasting events. Processed data remains local and Git-ignored.

At a prediction origin `T`, a training application is eligible only when:

```text
AppliedDate + 18 calendar months < T
```

The inequality is strict. It does not change the inclusive label outcome window.

## Predictors and prediction-time availability

**Feature Set A (primary):** application month, weekday, and quarter; counts of valid application
events in the prior 7, 30, and 90 days; and counts of valid issuance events in the prior 30 and 90
days. Use all valid historical Building application and issuance events, including events outside
the regression sample and applications without a qualifying label. Historical counts end on the
day before the prediction date. `IssuedDate` is used only for the label and for issuance events
that had already occurred.

**Feature Set B (optional retrospective experiment):** Set A plus `PermitTypeDesc`, `PermitClass`,
coarse ZIP/area, `EstProjectCost`, and `HousingUnits`. Snapshot coverage does not prove these fields
were available at application time. Any Set B result must be labeled “retrospective,
field-availability assumption” and cannot represent real-time performance unless independent
official evidence changes the plan.

**Prohibited predictors:** `Description`, `StatusCurrent`, `ExpiresDate`, `CompletedDate`,
`NumberReviewCycles`, `DaysOutCorrections`, `TotalDaysPlanReview`, `DaysInitialPlanReview`,
`DaysPlanReviewCity`, `DaysIssuePermitCity`, `InitialReviewCompleteDate`,
`PlanReviewCompleteDate`, and `ReadyToIssueDate`. Current status must never be used to reconstruct
historical outcomes. No true backlog feature will be inferred without complete historical exits.

All imputation, encoding, scaling, rare-category handling, and transformation choices must be fit
using the training portion of each temporal fold only.

## Temporal development and protected tests

Regression uses chronological splits. Phase 1 cleaning matched all 11 Phase 0 reconciliation
checks, including the eligibility dates and counts below.

| Prediction origin / evaluation window | Eligible training applications | Training labels | Evaluation applications | Evaluation labels |
|---|---:|---:|---:|---:|
| 2022-01-01 / 2022 H1 | 2,857 through 2020-06-30 | 2,510 | 3,143 | 2,740 |
| 2022-07-01 / 2022 H2 | 5,819 through 2020-12-31 | 5,132 | 2,952 | 2,525 |
| 2023-01-01 / 2023 H1 | 9,093 through 2021-06-30 | 8,026 | 2,666 | 2,356 |
| **2025-01-01 / 2025-01-01–2025-06-01 final test** | 20,855 through 2023-06-30 | 18,320 | 2,305 | 2,071 |

The first three folds are development folds. The final regression test is used once only after the
model, features, transformations, and limited hyperparameters are frozen.

Forecasting uses complete Monday–Sunday weeks assigned to periods by their Sunday ending date.
The following ranges include both endpoints.

| Period | Week-ending Sundays |
|---|---|
| Initial training | 2020-01-12 through 2023-12-31 |
| Rolling development validation | 2024-01-07 through 2024-12-29 |
| Protected rolling final test | 2025-01-05 through 2025-12-28 |

Weeks ending in 2026 are excluded from development and final evaluation. Earlier complete weeks
may supply approved lag features. At each origin, forecast the next complete week using only
complete weeks observed before that origin. For example, the test week ending 2025-01-05 starts
on 2024-12-30 and uses history through 2024-12-29.

For XGBoost, start with the initial training window and refit weekly on an expanding window of
complete weeks observed before the next origin. Use this update policy throughout rolling
development and final testing. Freeze model selection, hyperparameters, feature definitions,
preprocessing rules, and the update strategy before final testing. Final-test actuals enter the
expanding window only after their weeks finish, and final-test errors are reserved for evaluation.

## Fixed model comparisons and metrics

Regression compares only Historical Median, Ridge Regression, Random Forest, and XGBoost. The
Historical Median uses the training-fold global median for Feature Set A. Raw days versus
`log1p(days)` is a development-only target choice; predictions are returned to nonnegative calendar
days using a rule frozen before final testing. Primary evaluation is MAE in days; RMSE and R² are
secondary. Selection uses mean development-fold MAE, with fold stability and secondary metrics
reported. Exact ties favor the simpler method. Every model is compared with Historical Median; no
particular model is expected to win.

Final regression reporting follows Guide v1.2 Section 6.3. Report MAE, RMSE, and R² alongside
performance relative to the Historical Median baseline. Report final-test label coverage as the
number and share of final-test study applications with eligible within-18-month labels. Analyze
errors by permit category, using categories only for evaluation grouping in Feature Set A.
Report model feature importance using permutation importance or tree-based feature importance,
as appropriate.

Forecasting compares only Naive (previous week), Seasonal Naive (52 weeks prior), and XGBoost with
approved lags of 1, 2, 4, and 52 weeks, lagged recent rolling means, and known calendar features.
Both baselines use only historical observations available at each origin. All rolling values
exclude the week being predicted. Compute metrics on nonnegative, unrounded point forecasts.
Report MAE and WAPE (total absolute error divided by total actual volume). Use 2024 rolling MAE
as the primary selection statistic, with WAPE and peak-week behavior as diagnostics. Exact ties
favor the simpler baseline.

## EDA boundaries, coverage, and limitations

Phase 1 EDA may reproduce approved Phase 0 aggregates, but it will not inspect new 2025 final-test
outcomes. Duration comparisons around 2020 use consistent permit categories and comparable
18-month observation horizons, with sample sizes and denominators. Weekly EDA uses complete
Monday-through-Sunday weeks, retains zero-count weeks, and includes applications without issuance.
Observed differences are descriptive associations, not causal effects or proof of concept drift.

Reports will show regression label coverage overall and by relevant descriptive groups, the four
outcome categories, cost/date parsing counts, unusually long-duration flags, and weekly-series
coverage. A single current snapshot may contain backfills or revisions and cannot establish
historical field availability. Elapsed issuance time can include applicant waiting time as well as
City processing. These limitations remain even if predictive accuracy is strong.
