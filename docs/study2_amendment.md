# Study 2 methodological amendment: retrospective permit attributes

**APPROVED — PROJECT OWNER**

Approval date: 2026-12-04

Approved Study 1 commit: `756571eb7163750684786aa7356c00aeda45842c`

## 1. Question and scope

Among Seattle Building permit applications that receive valid issuance within 18 calendar
months of acceptance, how do attribute-enhanced models compare with matched Set A models
in development, and how does the selected Study 2 model perform against the two
prespecified historical-median baselines on the retrospective holdout?

Matched Set A versus attribute-enhanced comparisons are descriptive and development-only,
using the two approved selection folds. The holdout evaluates only the selected model and
the two prespecified baselines, with each distinct specification scored once for the primary
evaluation. The holdout does not provide independent evidence for the matched feature-value
comparison.

Study 2 supplements the frozen Study 1 with a separate retrospective experiment. The regression
population, acceptance-date prediction point, effective snapshot cutoff (2026-12-01), inclusive
18-month target, and strict training maturity rule carry forward from the locked Analysis Plan.
Every Study 2 table, figure, notebook, report, and machine-readable result must carry the label
**“retrospective, field-availability assumption”**. This study estimates conditional duration.
Historical intake-time values remain unverified. The study does not estimate issuance probability
or establish performance with values actually known at intake.

| Source provision | Proposed effect for Study 2 only |
|---|---|
| Guide v1.2 §§2, 5.1 and 5.3. Analysis Plan, “Business questions and prediction tasks” and “Predictors and prediction-time availability” | Add the retrospective comparison below. Supersede the optional Feature Set B definition for this experiment with an explicit allowlist, five-digit ZIP, and exclusion of HousingUnits. Preserve Set A and the original Feature Set B definitions in their existing files. |
| Guide §§4.2 and 5.2. Analysis Plan, “Cleaning and analytical populations” | Supplement approved cleaning with Study 2 predictor transformations and missingness rules. Preserve snapshot, date, and target validation. |
| Guide §§6.1–6.3. Analysis Plan, “Temporal development and protected tests” and “Fixed model comparisons and metrics” | Supersede the regression fold schedule, candidate roster, and selection rule for Study 2. Add the permit-type baseline and the limited XGBoost objective comparison. Preserve MAE, RMSE, and R² and the one-time evaluation gate. |
| Analysis Plan, “EDA boundaries, coverage, and limitations” | Supplement with the disclosed prior exposure of the 2024 H2 cohort and the intake-availability limitation. |

Keep the original Guide and locked Analysis Plan intact. Guide §7 and all locked forecasting
provisions remain in force. Phase 4 workload forecasting remains mandatory and outside this
amendment. Snapshot collection, quantile models, survival analysis, and hurdle models are outside
scope.

## 2. Predictors and evidence

| Predictor | Evidence tier | Intake and historical value limits |
|---|---|---|
| `application_month`, `application_day_of_week`, `application_quarter`, `applications_prior_7d`, `applications_prior_30d`, `applications_prior_90d`, `issuances_prior_30d`, `issuances_prior_90d` | Approved Set A. Derived from the acceptance date and earlier recorded events. | Keep the original definitions and windows. Earlier event dates may reflect later backfills or revisions. |
| `PermitTypeDesc` | Documented snapshot classification identifying the permit subtype. | The metadata does not establish whether this subtype was populated at acceptance or whether the recorded value changed. |
| `PermitClass` | Documented snapshot classification identifying the project class. | The metadata does not establish whether the class was assigned at acceptance or whether it was later revised. |
| `OriginalZip` | Documented project-address field with format coverage measured in the snapshot. Use exactly five ASCII digits after trimming. | The field name and format audit do not establish the ZIP recorded at historical intake or its stability. |
| `EstProjectCost` | Documented estimated fair-market project cost with an explicit revision caveat. | SDCI notes that the estimate can change if the project changes. The snapshot does not identify or verify the estimate recorded at acceptance. |

The approved snapshot schema and [data documentation](../data/README.md) establish field existence
and recorded meaning. Evidence that a field exists on an intake form would establish that the
field can be collected at intake. Verifying historical values would still require evidence that
the snapshot preserves what was recorded at acceptance. The four permit attributes enter only the
retrospective variant. Exclude `HousingUnits` because its documented meaning is the net change
in housing units for the completed project, which may contain post-intake information. Exclude
three-digit ZIP prefixes and every prohibited predictor listed in the locked plan and
`configs/features.yaml`. Keep identifiers, targets, and outcome fields out of the predictor matrix.

**ZIP audit.** The 2020–2022 application cohort contains 18,189 records, including 2,057 blank
ZIPs and 10 malformed values. There are 16,122 valid-format records spanning 32 five-digit ZIPs.
Four five-digit categories have fewer than 30 records and account for 20 applications in the
pooled cohort. The valid three-digit prefix `981` covers all 16,122 valid records. A literal raw
prefix extraction also returns `100` once from a malformed entry. ZIP+4 count is zero.

| Application year | Applications | Blank ZIP | Malformed ZIP | No valid five-digit ZIP |
|---|---:|---:|---:|---:|
| 2020 | 5,819 | 693 | 1 | 694 (11.93%) |
| 2021 | 6,275 | 700 | 5 | 705 (11.24%) |
| 2022 | 6,095 | 664 | 4 | 668 (10.96%) |

Retain five-digit ZIP because the valid coarse prefix gives no geographic differentiation and
28 five-digit categories have at least 30 records in the audit cohort. This count does not
establish predictive value, fold-level support, or historical intake availability.

## 3. Fold-local preprocessing

- Preserve Study 1 Set A preprocessing for each model family. Ridge one-hot encodes the three
  calendar features and standardizes workload counts. Tree models retain the original numeric
  calendar and workload inputs.
- Strip surrounding whitespace from permit type, class, and ZIP, and one-hot encode the resulting
  attributes for each enhanced ML model. Use a dedicated missing category for blank type or
  class and for blank or malformed ZIP. On the qualifying training rows used to fit a candidate,
  treat observed nonmissing levels with fewer than 30 records as `Other`. Keep missing separate
  from `Other` regardless of frequency. Map unseen nonmissing levels to `Other`. Include
  dedicated Missing and Other columns even when a bucket has no training observations.
  Use `handle_unknown="ignore"` as a safeguard. Reserve internal bucket tokens so literal
  source values cannot collide with them.
- Apply the approved project-cost parsing rules. Preserve zero and treat missing, nonfinite, and
  negative amounts as missing for this predictor. Apply `log1p` to valid costs, then impute with
  the training median on the transformed scale. Add an indicator of missingness before
  imputation. If the training feature is entirely missing, use a fixed imputation value of
  zero on the transformed scale. Ridge standardizes the resulting cost feature using training
  statistics. Leave indicators and one-hot columns unscaled. Tree models use the imputed cost
  and indicator without standardization.
- Fit grouping, encoders, medians, and scalers only on qualifying training rows within each fold.
  Apply the fitted transformations unchanged to scored rows. Use identical cohorts for all
  candidates and retain rows with missing attributes.

## 4. Temporal validation and prior exposure

| Role | Origin | Applications scored | Latest eligible training application |
|---|---|---|---|
| Development | 2022-01-01 | 2022-01-01 through 2022-06-30 | 2020-06-30 |
| Development | 2022-07-01 | 2022-07-01 through 2022-12-31 | 2020-12-31 |
| Retrospective holdout | 2024-07-01 | 2024-07-01 through 2024-12-31 | 2022-12-31 |

Date bounds are inclusive for the evaluation periods. Training eligibility is
`AppliedDate + 18 calendar months < T`. A qualifying label is the calendar-day difference
between acceptance and valid issuance on or before the inclusive 18-month anniversary. Preserve
valid same-day issuance. For each scored application dated `D`, workload windows use valid
events before `D`. Earlier events during an evaluation period can enter later applications'
workload features if they satisfy that rule. They cannot update the fixed fitted model.
The two development folds mature by 2024-06-30. The 2023 H1 Study 1 fold is excluded from Study 2
selection because its full outcome window had not matured by the proposed holdout origin.

The feasibility audit found 2024 H2 outcomes in Phase 0 pooled and 2024 application-year
duration summaries and in the fixed maturity cohort for the portion through 2024-12-01.
The original Phase 0 audit also examined pooled category-level durations and outcome-conditioned
feature coverage, including ZIP. Phase 1 reproduced pooled maturity summaries and included 2024
in application-volume EDA. Phase 2 constructed broad metadata and historical workload events.
The recorded Study 1 fits, selection, scoring, and residual or category diagnostics provide no
evidence of a separate 2024 H2 evaluation or use of its labels for those steps. The available
records do not rule out unrecorded analysis or broader influence from descriptive results.
The holdout is retrospective with prior descriptive exposure. Study 2 was designed after the
protected Study 1 results for 2025 H1, including category-level errors, became known. Those
results motivated the follow-up. The consumed 2025 H1 test and its results must not be reused
as Study 2 selection, tuning, or evaluation data.

## 5. Candidate grid and matched comparisons

Both baselines use raw calendar days and qualifying training-fold labels. **Global Historical
Median** predicts the fold's training median. **Permit-Type Historical Median** uses the
trimmed `PermitTypeDesc` group median when at least 30 qualifying training labels support it.
Missing, unseen, or less-supported types use the global training median. Do not pool rare type
labels for the type median fallback.

Fit the 12 attribute-enhanced ML candidates from the following six original configurations,
each on raw days and `log1p(days)`. Keep the original configuration order, pinned dependencies,
and effective estimator settings.

| Family | Frozen configuration order and parameters |
|---|---|
| Ridge | `alpha_1` (1.0), then `alpha_10` (10.0). |
| Random Forest | `depth_12_leaf_5` (depth 12, min leaf 5), then `depth_none_leaf_10` (unbounded depth, min leaf 10). Both use 300 trees, `max_features=1.0`, `n_jobs=1`, and seed 20261203. |
| XGBoost squared error | `depth_3` (300 trees, depth 3), then `depth_5` (200 trees, depth 5). Both use `reg:squarederror`, learning rate 0.05, minimum child weight 5, subsample 0.9, column subsample 0.9, L2 penalty 1.0, `tree_method=hist`, `n_jobs=1`, `verbosity=0`, and seed 20261203. |

Separately compare XGBoost `reg:absoluteerror` on raw days using those same two configurations
and all other settings unchanged. Fit matched Set A and attribute-enhanced variants for each
configuration on each development fold. The two Set A variants are diagnostic comparisons.
Only the two enhanced variants can enter Study 2 selection. The grid contains 14 eligible ML
candidates and two prespecified baselines.

Reuse frozen Study 1 fold-level Set A scores only on the identical 2022 H1 and H2 cohorts,
matching model family, configuration ID, target scale, and fold. Recompute equal-weight two-fold
means from the frozen fold-level scores. Report matched feature-value comparisons as descriptive
development results only.
The frozen labeled train/score counts are 2,510/2,740 for 2022 H1 and 5,132/2,525 for 2022 H2.
As a prerequisite to reuse, rerun the frozen Set A `ridge__alpha_1__raw` candidate on 2022 H1
through the Study 2 code path under the pinned Study 1 environment. Require the identical fold
assignments and scored label counts and an MAE within **1 × 10⁻⁶ calendar days absolute tolerance**
of **94.07763572685054 days**. Use zero relative tolerance. Record hashes and the measured
difference. A failed check blocks reuse and requires review. This check is development-only.
Return `log1p` target predictions to days using `expm1`. Clip negative predictions to zero
and use unrounded finite predictions for all metrics.

## 6. Selection and evaluation

1. Compute the equal-weight mean of the two development MAEs. The baseline with the lower
   mean is the strongest baseline. Resolve ties using the order below.
2. An eligible ML candidate qualifies if `(baseline mean MAE − candidate mean MAE) /
   baseline mean MAE ≥ 0.02` and its MAE is strictly lower than that same baseline in **both**
   folds. If the baseline mean is zero, no ML candidate qualifies. Use full-precision values.
3. Select the qualifying candidate with the lowest mean MAE. If none qualifies, select the
   strongest baseline. Break exact ties in this order: Global Historical Median → Permit-Type
   Historical Median → Ridge → Random Forest → XGBoost squared error → XGBoost absolute error.
   Within a family prefer raw days, then `log1p`, then the first configuration in the frozen grid.
4. Freeze the selection before holdout access. After independent development review and
   separate one-time Project Owner authorization, fit and score only the selected model and
   the two prespecified baselines on the locked final split. If the selected model is a baseline,
   fit and score that specification once and reuse its result. Holdout results cannot change the selection.

Report per-fold and two-fold development MAE, and final MAE (primary), RMSE, and R² (secondary)
for each authorized model. Report absolute and relative differences against the prespecified
baselines and coverage after holdout authorization. Include category counts and error summaries
where supported, with undefined metrics recorded as null and displayed as N/A. Treat a baseline's
self-comparison as zero improvement. Report holdout results as retrospective estimates conditional
on issuance within 18 months. Snapshot backfills and revisions, applicant waiting time, subgroup
size, and coverage limit interpretation. A recorded zero cost may mean “not collected” for
some permit types. Retain those zeros under the specified preprocessing. Do not attribute error
differences to causal effects or established concept drift.

If an ML model is selected, run permutation importance within the single authorized holdout
evaluation procedure on qualifying holdout labels. The authorization must explicitly cover
this diagnostic scoring. Use the fixed fitted pipeline without retraining. Permute each of the
12 original predictors individually before preprocessing, rather than permuting encoded columns.
Use 10 repeats and random seed 20261203. Measure the increase in MAE in calendar days relative
to the unpermuted holdout score. Save and report only the aggregate mean and standard deviation
of the increase across repeats for each predictor.

Importance is exclusively post-selection interpretation and cannot influence model selection or
tuning. Correlated predictors can mask or redistribute apparent importance. The estimates
reflect retrospective snapshot values, whose historical intake-time availability remains
unverified. If either median baseline is selected, conventional permutation importance is
**Not Applicable**.

## 7. Provenance, protection, and acceptance

- Keep both studies on `phase3/regression-modeling` in the primary working directory at
  `E:\ITjob\projects\permit-processing-analytics`. Commit the approved Study 1 implementation
  first. Then version-control the Project Owner-approved amendment and the exact Study 2
  candidate configuration before analytical implementation, preserving Study 1's original
  implementation and frozen results. Open one final Phase 3 PR using “Closes #4” after both
  studies pass technical review. A separate Study 2 worktree, branch, and rebase are unnecessary.
- Use separate paths: `configs/study2_permit_attributes.yaml`, `src/study2_*.py`,
  `reports/study2/`, and Git-ignored `data/processed/study2/` and `local/study2/`
  for private outputs, authorization, and the attempt receipt. Preserve the approved Study 1
  files and byte-level fingerprints.
- Verify inputs and the matched-fold reproduction check before development results are
  accepted. Record the development metrics, exact split and model specifications, dependency
  versions, and selection rationale. Complete development-only review without inspecting
  holdout targets, label counts, coverage, or performance.
- The separate holdout authorization must identify the owner, approval date, one-time scope
  (explicitly including permutation diagnostic scoring if an ML model is selected),
  and exact SHA-256 fingerprints of the approved amendment, candidate configuration, split
  definition, selection specification, input artifacts, evaluator entry point, and project
  helper modules used by the evaluator. Verify them before accessing holdout outcomes. Record
  an attempt before evaluation, save aggregate results and local predictions, and require
  review before any retry. A fingerprint mismatch halts evaluation.
- Acceptance requires synthetic checks for fold-local transformations, maturity boundaries,
  category fallback, one-time evaluation and duplicate avoidance, and output isolation.
  Report data and code fingerprints, development review and authorization, the one-time result,
  and the retrospective limitations. Notebook and report reproduction must use saved aggregates
  and figures without rerunning holdout evaluation.

Study 1 reference SHA-256 fingerprints for the matched-comparison workflow:

| Artifact | SHA-256 |
|---|---|
| `configs/regression.yaml` | `5c1524e468c646843b8802a4ad84f908a60299694ec3512d16413b58aff78f0c` |
| `reports/phase3_development_metrics.json` | `c0b56e6c5a8d80e08777b49728f13140a863e92d4b5ef2406173b656a9ae9a65` |
| `reports/phase3_model_selection.json` | `23ac08537a0e4833778ce5710cedb256eb45a9e9b4eb3d4ec195ae71e55b00f6` |
| `reports/phase3_final_test_metrics.json` | `5b25efeb5474c08c19bcf03e2d76ada308efc9802fc2f74d2dfcea8a1fd9c7a1` |
