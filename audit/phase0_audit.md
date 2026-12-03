# Phase 0 data feasibility audit

Both independent technical reviewers approved the Phase 0 implementation. The audit evaluates date quality, label availability, and weekly application volume in the Seattle Building Permits snapshot. The prediction point is the date Seattle accepts a complete application. Phase 1 requires separate authorization.

The [audit script](phase0_audit.py) generates the [text output](phase0_output.txt) and [JSON summary](phase0_summary.json) from the original CSV. See the [data documentation](../data/README.md) for snapshot identity, official sources, and reproduction.

## Feasibility assessment

| Feasibility Check | Assessment |
|---|---|
| Sample size | PASS |
| 18-month label coverage | CONDITIONAL PASS — 88.20% |
| Prediction-time feature availability | RESTRICTED — Feature Set A only; unverified attributes remain retrospective |
| Data licensing | PASS |
| Prediction point | PASS |
| Overall feasibility | CONDITIONAL GO |

## Snapshot and date quality

The audit verifies the 103,784,673-byte file against its expected size and SHA-256 before writing reports. All 41 columns match the official schema by name, and all 194,564 rows have distinct, nonblank `PermitNum` values.

Application, issuance, expiry, and completion dates use ISO 8601. The three review date fields use `%Y %b %d %I:%M:%S %p` and parsed successfully in 56,197, 34,581, and 34,084 rows for `ReadyToIssueDate`, `InitialReviewCompleteDate`, and `PlanReviewCompleteDate`, respectively. Empty source values count as missing. Any non-empty value that fails to parse stops the audit. This snapshot had zero parse failures.

The audit uses local calendar dates and requires an application date from 2005-01-01 through the effective observation cutoff of 2026-12-01, inclusive. A valid issuance must fall on or after the application date and on or before the cutoff.

| Sequential date check | Rows |
|---|---:|
| Application date missing | 46,239 |
| Application date before 2005-01-01 | 785 |
| Application date after 2026-12-01 | 0 |
| Valid application dates remaining | 147,540 |
| Issuance missing among valid applications | 8,924 |
| Issuance before a valid application date | 11 |
| Issuance after 2026-12-01 among valid applications | 0 |
| Valid issuances remaining | 138,605 |

Among the 46,239 rows missing an application date, 2,159 have a recorded issuance date. The audit retains valid same-day issuance and all 776 valid durations over 1,095 days in the historical duration statistics.

## Study population and maturity

The main population includes 31,052 applications with `PermitTypeMapped == "Building"` accepted from 2020-01-01 through 2025-06-01, inclusive. Of 28,449 valid issuances, 27,387 fell within 18 calendar months and 1,062 fell later. The remaining 2,603 applications have either no observed issuance (2,601) or an invalid issuance date (2). The within-window labels cover 88.20% of the population, with a median of 49 days and a P80 of 172 days.

The maturity comparison holds the Building cohort fixed at 28,329 applications from 2020 onward with at least 24 calendar months observed by the cutoff.

| Window | Issued within | Issued later | Invalid issuance date | Issuance not observed | Within-window share |
|---|---:|---:|---:|---:|---:|
| 6 months | 20,198 | 5,785 | 2 | 2,344 | 71.30% |
| 12 months | 23,828 | 2,155 | 2 | 2,344 | 84.11% |
| 18 months | 24,937 | 1,046 | 2 | 2,344 | 88.03% |
| 24 months | 25,413 | 570 | 2 | 2,344 | 89.71% |

The within-window share increases by 1.68 percentage points from 18 to 24 months. Issuance on the anniversary counts within the window. A blank issuance date counts as unobserved. The audit classifies outcomes by date and excludes `StatusCurrent` from that classification.

## Temporal eligibility

Training requires the 18-calendar-month anniversary to fall strictly before cutoff `T`. Evaluation applications begin on the cutoff date and end on the last date of the named period, inclusive. The audit counts training and evaluation labels with valid issuance within the inclusive 18-month window.

| Evaluation | Training cutoff | Latest eligible application | Eligible training applications | Training labels | Evaluation applications | Evaluation labels |
|---|---|---|---:|---:|---:|---:|
| 2022 H1 | 2022-01-01 | 2020-06-30 | 2,857 | 2,510 | 3,143 | 2,740 |
| 2022 H2 | 2022-07-01 | 2020-12-31 | 5,819 | 5,132 | 2,952 | 2,525 |
| 2023 H1 | 2023-01-01 | 2021-06-30 | 9,093 | 8,026 | 2,666 | 2,356 |
| Final test through 2025-06-01 | 2025-01-01 | 2023-06-30 | 20,855 | 18,320 | 2,305 | 2,071 |

The strict rule excludes 28, 1, 14, and 1 otherwise valid labels whose anniversaries fall exactly on the four respective training cutoffs.

## Coverage, weekly counts, and interpretation

Coverage uses all 31,052 main-study applications. Permit type detail, class, estimated cost, and housing units have values in every row. ZIP is present in 27,997 rows (90.16%). The report separates blank values and literal `N/A` placeholders. For example, `HousingCategory` has 6,517 `N/A` values. The [field notes](../data/README.md#field-definitions-and-prediction-point) explain the limits of snapshot coverage.

From 2006-01-02 through 2026-11-29, the 1,091 complete Monday–Sunday weeks average 132.31 applications across all permit types and 120.02 Building applications. Both series have zero empty weeks and include valid applications without a valid issuance. The Building totals describe the historical audit series. The primary forecasting series is scoped to 2020 onward.

Among Building permits with valid issuance, the same-day rate was 38.2% in 2019, 20.0% in 2020, and 8.8–11.1% in 2021–2025. This is an observed temporal distribution shift. Process changes, changes in case mix, and uneven follow-up could affect the comparison. Raw days and `log1p(days)` remain candidates for development-fold evaluation.

The regression outcome is conditional on valid issuance within 18 months. The snapshot can reflect later revisions, and it does not record the information visible to staff on each application date. The elapsed duration can include time spent waiting for applicants as well as City review.
