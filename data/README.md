# Seattle Building Permits data

Seattle Department of Construction and Inspections (SDCI) publishes Building Permits as dataset `76t5-zqzr` through the City of Seattle Open Data portal. The local snapshot's 41 column names match the portal schema. [Seattle Building Permits dataset](https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr/about_data).

| Field | Verified local snapshot |
|---|---|
| File | `data/raw/Building_Permits_20261202.csv` |
| Download date | 2026-12-02 |
| Effective observation cutoff | 2026-12-01 |
| Size | 103,784,673 bytes |
| Shape | 194,564 rows × 41 columns |
| `PermitNum` | 194,564 unique and nonblank |
| SHA-256 | `5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4` |

## Licensing

Verified on 2026-12-02. The City lists **Public Domain** under Licensing and Attribution. The portal refreshes daily, so a new download may have a different fingerprint. This repository contains aggregate audit outputs. Keep raw and processed datasets outside Git and preserve the local snapshot unchanged. [Seattle Building Permits dataset](https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr/about_data).

## Field definitions and prediction point

The prediction point is the local calendar date when SDCI accepts an application as complete (`AppliedDate`). `IssuedDate` records the permit issue date. The elapsed calendar days between these events form a label only for valid issuance within 18 calendar months. The portal documents both dates and the fields below. [Seattle Building Permits dataset](https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr/about_data).

| Snapshot field | Official meaning or limitation |
|---|---|
| `PermitNum` | SDCI tracking number. |
| `PermitTypeMapped` | Broad category used to select Building applications. |
| `PermitTypeDesc`, `PermitClass` | Permit subtype and project class. The metadata does not establish when these values became available. |
| `OriginalZip` | ZIP code for the project address. The snapshot does not establish the ZIP recorded at intake. |
| `EstProjectCost` | Estimated fair-market project cost. SDCI notes that it can change if the project changes. |
| `HousingUnits` | Net change in housing units for the completed project. |
| `StatusCurrent` | Latest completed step visible in the snapshot. It is excluded from predictors and historical outcome classification. |
| `Description` | Work description that can change before issuance. |

Predictors exclude `Description` and these post-application fields: `StatusCurrent`, `ExpiresDate`, `CompletedDate`, `NumberReviewCycles`, `DaysOutCorrections`, `TotalDaysPlanReview`, `DaysInitialPlanReview`, `DaysPlanReviewCity`, `DaysIssuePermitCity`, `InitialReviewCompleteDate`, `PlanReviewCompleteDate`, and `ReadyToIssueDate`.

Feature Set A is limited to application calendar features and earlier valid workload events, ending the day before the prediction date. The type detail, class, coarse area, cost, and housing-unit fields are reserved for optional retrospective Feature Set B unless official evidence establishes their prediction-time availability. Snapshot coverage cannot establish that availability. Historical event dates may also reflect backfills or revisions, so workload counts are a retrospective reconstruction from recorded events. A missing `IssuedDate` means issuance was unobserved in this snapshot.

## Reproduction

Place the approved snapshot at the path above and run the [Phase 0 commands](../README.md#audit-and-testing). The audit verifies both the file size and SHA-256 before writing reports. The [JSON summary](../audit/phase0_summary.json) records the fingerprint, verification status, schema, and row counts.
