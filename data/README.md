# Seattle Building Permits data

Seattle Department of Construction and Inspections (SDCI) publishes Building Permits as dataset
`76t5-zqzr` through the City of Seattle Open Data portal. The approved local snapshot's 41 column
names match the portal schema. [Seattle Building Permits dataset](https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr/about_data).

| Field | Verified local snapshot |
|---|---|
| File | `data/raw/Building_Permits_20261202.csv` |
| Download date | 2026-12-02 |
| Effective observation cutoff | 2026-12-01 |
| Size | 103,784,673 bytes |
| Shape | 194,564 rows x 41 columns |
| `PermitNum` | 194,564 unique and nonblank |
| SHA-256 | `5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4` |

## Licensing and version limits

Licensing was verified on 2026-12-02. The City lists **Public Domain** under Licensing and
Attribution. The portal refreshes daily, so a fresh download can differ in rows, values, schema,
size, and fingerprint. It cannot be treated as the approved historical snapshot without a new
data review. This repository contains only aggregate audit and analytical outputs; raw and
processed datasets remain local and Git-ignored.

## Field definitions and prediction point

The prediction point is the local calendar date when SDCI accepts an application as complete
(`AppliedDate`). `IssuedDate` records the permit issue date. The regression label is elapsed
calendar days between these events only when issuance is valid and occurs by the inclusive
18-calendar-month anniversary. A missing `IssuedDate` means issuance was unobserved in this
snapshot; it is never imputed.

| Snapshot field | Official meaning or analytical limitation |
|---|---|
| `PermitNum` | SDCI tracking number. |
| `PermitTypeMapped` | Broad category used to select Building applications. |
| `PermitTypeDesc`, `PermitClass` | Permit subtype and project class. The snapshot does not establish their historical intake-time values. |
| `OriginalZip` | ZIP code for the project address. The snapshot does not establish the ZIP recorded at intake. |
| `EstProjectCost` | Estimated fair-market project cost. SDCI notes that it can change if the project changes. |
| `HousingUnits` | Net change in housing units for the completed project. |
| `StatusCurrent` | Latest completed step visible in the snapshot. It is excluded from predictors and historical outcome classification. |
| `Description` | Work description that can change before issuance and is excluded from predictors. |

Feature Set A contains only application-calendar values and earlier valid workload events ending
the day before prediction. Under the approved Study 2 amendment, selected permit attributes are
used only in the explicitly labeled **retrospective, field-availability assumption** study. This
does not authorize the original optional Feature Set B experiment or establish live operational
availability.

The permanently excluded post-application fields are `StatusCurrent`, `ExpiresDate`,
`CompletedDate`, `NumberReviewCycles`, `DaysOutCorrections`, `TotalDaysPlanReview`,
`DaysInitialPlanReview`, `DaysPlanReviewCity`, `DaysIssuePermitCity`,
`InitialReviewCompleteDate`, `PlanReviewCompleteDate`, and `ReadyToIssueDate`. Historical event
dates can reflect backfills or revisions, so workload counts are retrospective reconstructions.
No true backlog is inferred without complete historical exit events.

## Temporal validation rules

- Valid application dates run from 2005-01-01 through the 2026-12-01 cutoff, inclusive.
- Valid issuance is on or after application and on or before the cutoff; valid same-day issuance
  is retained.
- At origin `T`, regression training eligibility is strictly
  `AppliedDate + 18 calendar months < T`.
- The label outcome remains inclusive at the 18-calendar-month anniversary.
- Forecasting counts every valid Building application in complete Monday-Sunday weeks, regardless
  of issuance.

## Local reproduction

Place the approved snapshot at `data/raw/Building_Permits_20261202.csv`. Follow the scratch-output
commands in the [reproducibility guide](../docs/reproduction.md#prepare-scratch-inputs) to keep
generated event tables, feature matrices, and summaries under Git-ignored `local/`. The audit and
cleaner verify size, SHA-256, schema, date parsing, and unique permit numbers before writing outputs.
[Approved aggregate audit summary](../audit/phase0_summary.json)
