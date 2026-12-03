# Phase 2 Feature Engineering and Leakage Prevention Report

## Review status

**Verdict: READY FOR REVIEW.** Phase 2 is implemented and locally validated against the approved
2026-12-02 snapshot. No model was trained, no forecasting pipeline was implemented, and no new
final-test diagnostics were inspected. Phase 3 remains unauthorized.

## Feature definitions

Feature Set A contains exactly eight integer predictors:

1. `application_month`: application calendar month, 1 through 12.
2. `application_day_of_week`: Monday = 0 through Sunday = 6.
3. `application_quarter`: application calendar quarter, 1 through 4.
4. `applications_prior_7d`: valid Building applications from D-7 through D-1.
5. `applications_prior_30d`: valid Building applications from D-30 through D-1.
6. `applications_prior_90d`: valid Building applications from D-90 through D-1.
7. `issuances_prior_30d`: valid Building issuances from D-30 through D-1.
8. `issuances_prior_90d`: valid Building issuances from D-90 through D-1.

Feature Set B is optional and was not run. Its allowlist is Set A plus `PermitTypeDesc`,
`PermitClass`, `coarse_zip_area`, `EstProjectCost`, and `HousingUnits`. Every Set B result must be
labeled **“retrospective, field-availability assumption”** because snapshot coverage does not prove
that these fields were available at application time.

The feature registry permanently excludes `Description`, `StatusCurrent`, `ExpiresDate`,
`CompletedDate`, `NumberReviewCycles`, `DaysOutCorrections`, `TotalDaysPlanReview`,
`DaysInitialPlanReview`, `DaysPlanReviewCity`, `DaysIssuePermitCity`,
`InitialReviewCompleteDate`, `PlanReviewCompleteDate`, and `ReadyToIssueDate`. Identifiers, raw
dates, outcomes, targets, and the permit-type evaluation grouping are stored outside the predictor
matrix.

## Historical construction and leakage controls

The workflow verifies the raw file fingerprint and schema, then reruns the approved Phase 1
cleaning in memory. It does not trust an intermediate CSV. Historical workload aggregation uses a
continuous daily calendar with explicit zero-event dates and shifted rolling sums. It includes all
133,862 valid historical Building applications, including 7,965 without a valid issuance and
events before 2020. It includes all 125,897 valid Building issuance events, including valid
issuances after an application's 18-month label window. Non-Building events and invalid issuance
dates are excluded.

The approved snapshot contains 58 Building records with a missing `AppliedDate` and a recorded
`IssuedDate` in the historical feature-window span from 2019-10-03 through 2025-05-31, inclusive.
The approved validity rule requires a valid application date for an issuance to count as a
historical event, so all 58 records are excluded.

For a prediction date D, every window is `[D - N days, D - 1 day]`, inclusive. Events on D and
later are unavailable. Applications sharing D receive identical workload values. `IssuedDate` is
used only for target metadata and valid issuance events that occurred before D. No historical
backlog is reconstructed. Learned imputation, encoding, scaling, category grouping,
transformations, and feature selection are deferred to individual training folds in Phase 3.

## Actual population and temporal reconciliation

The full regression study population contains 31,052 applications. The separate label metadata
contains the approved 27,387 valid issuances within the inclusive 18-calendar-month outcome
window. All Feature Set A values are nonnegative integers.

Training maturity is strictly
`AppliedDate + pd.DateOffset(months=18) < prediction_origin`. The label outcome remains inclusive
at the anniversary. Every qualifying training issuance is strictly before its origin, training and
evaluation masks do not overlap, and full evaluation-application denominators remain separate
from eligible evaluation labels.

| Fold | Training applications | Training labels | Evaluation applications | Evaluation labels | Status |
|---|---:|---:|---:|---:|---|
| 2022 H1 | 2,857 | 2,510 | 3,143 | 2,740 | MATCH |
| 2022 H2 | 5,819 | 5,132 | 2,952 | 2,525 | MATCH |
| 2023 H1 | 9,093 | 8,026 | 2,666 | 2,356 | MATCH |
| 2025 protected final test | 20,855 | 18,320 | 2,305 | 2,071 | MATCH |

The protected 2025 fold was used only for deterministic construction and reconciliation of these
previously approved counts. No outcome distribution, feature-target relationship, correlation, or
performance metric was calculated.

## Reproducibility and validation

The pinned validation environment used Python 3.12.10, pandas 2.2.3, NumPy 2.2.6, and PyYAML
6.0.3. Repeated feature generation produced identical matrices, metadata, assignments, and split
summaries. The local artifact hashes are recorded in `phase2_feature_summary.json`.

The raw snapshot remained 103,784,673 bytes with SHA-256
`5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4`. The approved Phase 0 and
Phase 1 reports retained their pre-run byte sizes and SHA-256 hashes. Raw, interim, processed, and
reference paths are Git-ignored, and none are tracked.

Synthetic tests cover the exact allowlist, prohibited predictors, calendar features, 7/30/90-day
application windows, 30/90-day issuance windows, inclusive oldest days, exclusion of prediction
days, zero-event dates, same-date applications, pre-2020 history, applications without issuance,
late valid issuances, non-Building and invalid issuance exclusions, future-event invariance,
month-end and leap-year maturity, inclusive labels, fold overlap, label availability, and
reproducibility.

Final local quality gates:

- `python -m ruff check .`: passed.
- `python -m ruff format --check .`: passed; 12 files already formatted.
- `python -m pytest -q`: 40 tests passed, including a run without local datasets or references.
- `git diff --check`: passed.
- Standalone temporal split generation matched the integrated assignment SHA-256 exactly.

Pytest emitted 14 third-party `PyparsingDeprecationWarning` messages while importing Matplotlib;
there were no test failures or project-code warnings.

## Dependency change

`PyYAML==6.0.3` is the only new dependency. It is pinned and used to load the two explicit YAML
registries; no modeling or infrastructure dependency was added.

## Limitations and warnings

- A single current snapshot may contain historical revisions or backfills. Event-date filtering
  cannot prove perfect historical snapshot availability.
- Feature Set B availability remains unverified and retrospective.
- The regression label is conditional on valid issuance within 18 calendar months; the model will
  not determine whether an application is eventually issued.
- Elapsed issuance time may include applicant waiting time as well as City processing.
- The optional Feature Set B experiment was defined but not executed.
- Phase 3 model training and Phase 4 forecasting implementation require separate authorization.
