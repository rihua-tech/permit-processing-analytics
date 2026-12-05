# Phase 1 Data Cleaning and EDA Findings

**Phase 1 technical verdict — APPROVED.** Technical review completed on 2026-12-03. The
[Analysis Plan](../analysis_plan.md) is approved and locked. Phase 1 is pending merge in
[PR #8](https://github.com/rihua-tech/permit-processing-analytics/pull/8).
Dataset feasibility remains **CONDITIONAL GO**.

## Snapshot and cleaning results

The workflow verified the approved 103,784,673-byte snapshot and SHA-256
`5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4` before reading the data.
`PermitNum` is complete and unique across all 194,564 rows. The original CSV was not modified.

| Cleaning result | Count |
|---|---:|
| Source rows | 194,564 |
| Missing application date | 46,239 |
| Application before 2005-01-01 | 785 |
| Application after 2026-12-01 | 0 |
| Retained valid application events | 147,540 |
| Valid issuance events | 138,605 |
| Missing issuance among valid applications | 8,924 |
| Issuance before application | 11 |
| Issuance after 2026-12-01 | 0 |
| Valid same-day issuance events retained | 43,662 |
| Valid durations over 1,095 days, flagged and retained | 776 |

All seven date fields had zero non-missing parse failures. Estimated project cost had 35,244
original missing values and 159,320 parsed values after removing thousands separators; there were
zero parsing failures, zero negative values, and 3,002 zero values. Missing costs remain missing.
Missing issuance dates were not imputed.

Across all retained valid applications, the inclusive 18-month categories are mutually exclusive
and exhaustive: 135,148 issued within the window, 3,457 issued later, 11 had an invalid issuance
date, and 8,924 had no observed issuance. Eleven selected fingerprint, parsing, validity, study,
duration, temporal-eligibility, and weekly-series checks matched the approved Phase 0 JSON exactly.
The all-history totals include 9,482 applications whose 18-month anniversaries fell after the
snapshot cutoff. Of these, 2,299 had no observed issuance and were right-censored. Their eventual
18-month outcomes remain unknown. These diagnostics leave the four recorded categories intact.

## Analytical populations

The regression study population contains 31,052 Building applications accepted from 2020-01-01
through 2025-06-01, inclusive. It includes 28,449 valid issuances and 27,387 valid within-18-month
labels, for 88.20% label coverage. The full-population outcome counts are 27,387 issued within the
window, 1,062 issued later, 2 invalid issuance dates, and 2,601 with issuance not observed. The
within-window labels include 3,446 same-day issuances.

The historical forecasting population contains 133,862 valid Building application events from
2005-01-03 through 2026-12-01, including 7,965 without a valid issuance. After trimming to complete
weeks from 2006-01-02 through 2026-11-29, the approved historical audit series contains 130,938
Building applications in 1,091 weeks. This all-history audit population is distinct from the
primary forecasting series beginning in 2020.

## EDA findings

The EDA uses labels available before the final regression test origin for new duration exploration,
ending with applications on 2023-06-30. It excludes 2025 weekly counts. The fixed-cohort maturity
figure reproduces the already approved Phase 0 aggregate.

1. [Time-to-issuance distribution](figures/01_time_to_issuance_distribution.png): among 18,320
   development labels, the median is 49 days, P80 is 182 days, P95 is 359 days, and 2,523 (13.77%)
   are same-day. The histogram uses equal 14-day bins for positive durations and displays the
   zero-day count and percentage separately. The tail panel includes the full duration range.
2. [Processing time by permit type](figures/02_processing_time_by_permit_type.png): New permits
   have a 226-day median (n=3,131), compared with 30 days for Addition/Alteration (n=14,424) and 34
   days for Tenant Improvment (source spelling; n=575). Category mix therefore matters when
   interpreting aggregate durations.
3. [Annual duration and same-day trends](figures/03_annual_duration_and_same_day_trends.png): using
   consistent inclusive 18-month labels, the median rises from 21 days in 2019 to 39 in 2020, 50
   in 2021, and 54 in 2022. Same-day share falls from 39.61% in 2019 to 21.08% in 2020, 11.68% in
   2021, and 11.07% in 2022. In 2019, 6,317 of 6,956 applications had eligible labels (90.81%).
   In 2022, 5,265 of 6,095 did (86.38%). Phase 0 annual statistics used all valid issuances.
   Phase 1 uses only valid issuances within 18 calendar months for comparable follow-up.
4. [Composition and within-type shift](figures/04_composition_and_within_type_shift.png): the
   comparison uses all 22,262 Building applications from 2017–2019 and all 18,189 from 2020–2022
   for composition; durations use valid within-18-month labels in the same categories.
5. [Fixed-cohort maturity](figures/05_fixed_cohort_maturity.png): among the fixed 28,329-application
   cohort, 71.30%, 84.11%, 88.03%, and 89.71% were issued within 6, 12, 18, and 24 months. The
   18-to-24-month gain is 1.68 percentage points.
6. [Weekly Building volume and seasonality](figures/06_weekly_building_volume_and_seasonality.png):
   the 2020–2024 development series has 260 complete weeks and 28,677 applications, including
   applications without valid issuance. Mean volume is 110.30 and median volume is 111 per week;
   counts range from 44 to 253, with no zero-count weeks. The absence of zero weeks does not rule
   out partial reporting gaps or later revisions.

Grouping by the month in which a week starts, March had the highest mean at 122.0 applications
per week (22 weeks) and November the lowest at 93.0 (22 weeks). The five-year sample describes
calendar patterns in the observed series. It cannot establish a causal seasonal effect.

| Week-start month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Observed complete weeks | 23 | 20 | 22 | 21 | 23 | 21 | 22 | 23 | 21 | 22 | 22 | 20 |

### Evidence around 2020

| Permit description | Composition 2017–2019 | Composition 2020–2022 | Label n before / after | Median days before / after |
|---|---:|---:|---:|---:|
| Addition/Alteration | 76.35% | 74.68% | 16,267 / 12,566 | 0 / 28 |
| New | 18.29% | 21.20% | 3,154 / 2,734 | 240 / 231 |
| Tenant Improvment | 3.66% | 3.06% | 762 / 503 | 24 / 31 |
| Temporary | 0.95% | 0.43% | 169 / 59 | 9 / 26 |
| Change of Use Only - No Construction | 0.28% | 0.52% | 55 / 82 | 105 / 43 |
| Curb Cut | 0.27% | 0.11% | 59 / 20 | 0 / 0 |
| `NONE` (source label) | 0.20% | 0.00% | 41 / 0 | 0 / N/A |

The share of New applications increased by 2.91 percentage points and Addition/Alteration fell by
1.67 points. Among Addition/Alteration applications issued within 18 months, same-day issuance fell
from 51.63% (8,399 of 16,267) in 2017–2019 to 17.60% (2,211 of 12,566) in 2020–2022. The median rose
from 0 to 28 days within the same category. New permits' median moved from 240 to 231 days.
The data show changes in both permit mix and within-category durations. They do not quantify how
much each contributed to the overall shift or establish its cause.

## Reproducibility and limitations

The cleaning script generates [the cleaning summary](phase1_cleaning_summary.json). The
[executed notebook](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase1_cleaning_eda.ipynb) regenerates all figures and the
[EDA summary](phase1_eda_summary.json) and embeds all six figures alongside their aggregate
tables. The cleaned event CSV is Git-ignored under `data/interim/`. Tests use synthetic fixtures.

The regression outcome is conditional on issuance within 18 months and cannot predict whether a
new application will be issued. The snapshot can contain backfills or later revisions, and field
coverage cannot establish prediction-time availability. Feature Set B attributes remain
retrospective assumptions. Elapsed duration can include applicant waiting time and is not a direct
measure of City effort. Sparse categories have unstable descriptive estimates. No causal effects,
staffing requirements, budget savings, or established concept drift are claimed.

Phase 2 requires separate authorization.
