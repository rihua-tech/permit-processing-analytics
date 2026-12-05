# Permit Processing Time Prediction & Workload Forecasting

A reproducible Data Science portfolio project using Seattle Building Permits data to support operational planning.

## Business questions

- Regression: estimate calendar days to issuance, conditional on valid issuance within 18 calendar months of application.
- Time-series forecasting: predict next week's Building permit application volume, regardless of issuance outcome.

## Direct answer: how long will a building permit take?

The saved Study 2 model provides a rough retrospective estimate. Across 2,458 evaluable permits,
predictions averaged **78.4 calendar days**, about **17% lower** than the historical mean of
**94.5 days**. The predicted median was **49.3 days** and the observed median was **60.0 days**.
Mean absolute error was **56.6 days**, and 46.5% of predictions came within 30 days of actual duration.

Long-duration cases drove an average underprediction of about **25 days** for Addition/Alteration.
Predictions ran high for **68% of New** and **80% of Temporary** permits, and New permit errors
can be substantial in either direction. Absolute-error training favors a conditional median and
does not guarantee unbiased predictions. Use historical actual duration distributions for aggregate
planning. Summing median-oriented estimates can misstate total elapsed time, and staffing decisions
need separate data on labor hours and available capacity.

The estimates apply to valid issuance within 18 calendar months. In the 2024 H2 holdout,
**319 of 2,777 applications (11.49%)** had no qualifying issuance, including about **21% of New**
and **36% of Temporary** applications. Some excluded applications may have issued later. Change
of Use Only (9 evaluable permits) and Temporary (30) provide limited evidence. Historical
intake-time values remain unverified.

- [Business-insights report](reports/study2/business_insights.md)
- [Reproducible aggregate summary](reports/study2/business_summary.json)
- [Actual-versus-predicted figure](reports/study2/business_actual_vs_predicted_by_permit_type.png)
- [Study 2 final evaluation notebook](notebooks/study2_final_evaluation.ipynb)

## Phase 3 regression complete

Both studies passed independent technical review and received Project Owner approval.
Each used strict training eligibility, `AppliedDate + 18 calendar months < T`, and a separate,
one-time protected evaluation. The target is conditional on valid issuance within 18 months.

| Study | Selected model and development MAE | Protected evaluation MAE | Label coverage |
|---|---|---|---|
| Study 1 | Global Historical Median, 86.788 days across three folds | 69.867 days on the 2025 H1 test, using a 49-day prediction | 2,071 of 2,305 (89.85%) |
| Study 2 | Attribute-enhanced XGBoost with absolute error, 65.304 days across two folds | 56.599 days on the retrospective 2024 H2 holdout | 2,458 of 2,777 (88.51%) |

On the Study 2 holdout, the selected model reduced MAE by **29.02%** against the Global
Historical Median (79.740 days) and **14.00%** against the Permit-Type Historical Median
(65.811 days). Study 2 is subject to the **retrospective, field-availability assumption**.
Historical intake-time values were unverified. Matched feature comparisons used development
folds only, and the studies used different protected windows. Dataset feasibility remains
**CONDITIONAL GO**.

- [Phase 3 summary](docs/phase3_regression_summary.md)
- Study 1 [report](reports/phase3_regression_report.md) and [notebook](notebooks/phase3_regression.ipynb)
- Study 2 [development report](reports/study2/development_report.md), [development notebook](notebooks/study2_permit_attributes.ipynb), [holdout report](reports/study2/final_report.md), and [holdout notebook](notebooks/study2_final_evaluation.ipynb)
- Development reproduction for [Study 1](#reproduce-phase-3-development-in-scratch-directories) and [Study 2](docs/study2_development_workflow.md)

## How many Building permit applications will arrive next week?

For December 22–28, 2025, the frozen model forecast **97.6** applications and **94** arrived.
**About 112 applications** is a typical historical week (2020–2023 median, mean 111.6).
Across the 52 weeks of the 2025 historical final backtest, XGBoost with Feature Set A achieved
**13.17 MAE**, **12.06% WAPE**, and **+0.13 applications/week** bias (actual minus predicted).
It reduced MAE by **34.20%** versus Naive in the final test. Against Seasonal Naive, the reduction
was **3.12% in 2024 development** and **25.71% in the 2025 final test**. Future gains may differ.

The median absolute miss was **11.3 applications** and the P90 was **24.1**. Absolute percentage
error exceeded 20% in **11 of 52 weeks**. XGBoost underpredicted both weeks with at least 138
applications, and both baselines had lower peak MAE. The largest overprediction was **47.9**
applications in the week ending November 16 (121.9 forecast, 74 actual). These historical
estimates can inform intake planning alongside holiday calendars and known workload changes.

- [Business report](reports/phase4/final_report.md)
- [Final model comparison](reports/phase4/final_model_comparison.md) and [weekly actuals and predictions](reports/phase4/final_weekly_predictions.md)
- [Actual-versus-predicted figure](reports/phase4/final_actual_vs_predicted.png)
- [Final metrics](reports/phase4/final_evaluation_metrics.json) and [evaluation provenance](reports/phase4/final_evaluation_provenance.json)
- [Executed final evaluation notebook](notebooks/phase4_final_evaluation.ipynb)

## Phase 4 forecasting development

The authorized 2024 rolling development backtest selected the conservative XGBoost model with
historical-volume Feature Set A. Across 52 next-week forecasts, it achieved **16.84 applications
MAE** and **16.03% WAPE**, improving MAE by **15.95%** over the previous-week Naive baseline and
**3.12%** over Seasonal Naive. That modest seasonal-baseline gain does not establish a robust
forecasting advantage. Mean bias (actual minus predicted) was **+1.48 applications**.

The initial 2020-2023 training period averaged **111.6** Building applications per complete week
with a median of **112**. Median absolute error was **13.4 applications**, P90 was **31.2**, and
**15 of 52 weeks** had absolute percentage error above 20%. Only **two** development weeks met
the training-only peak threshold of **138 applications**. XGBoost underpredicted both, with peak
MAE **46.84** versus **30.5** for Naive. Overprediction also matters in low-volume weeks. For
Thanksgiving week ending **2024-12-01**, the historical forecast was **121.0** applications
versus **44** actual.

Previously published counts included **2,305 Building applications** from 2025-01-01 through
2025-06-01 and **31,052** from 2020-01-01 through 2025-06-01, inclusive. The Phase 0 audit also
reported **1,091 complete weeks** through 2026-11-29, averaging **120.02 Building applications**
and **132.31 applications across all permit types**, with zero empty weeks in both series.
These aggregates cover part or all of the protected period and were excluded from the development
model-selection procedure. The separately authorized 2025 backtest ran once with the frozen
selection. [Phase 0 audit](audit/phase0_audit.md)

- [Development report](reports/phase4/development_report.md)
- [Model comparison](reports/phase4/model_comparison.md)
- [Actual-versus-predicted figure](reports/phase4/actual_vs_predicted.png)
- [Reporting notebook](notebooks/phase4_forecasting.ipynb)

## Local setup

Recommended Python version: 3.12. From the project root (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See the [data documentation](data/README.md) for the approved snapshot and source metadata.

## Cleaning, feature generation, and testing

From the project root, with the environment active:

```powershell
python audit/phase0_audit.py data/raw/Building_Permits_20261202.csv
python -m src.phase1_cleaning
jupyter execute notebooks/phase1_cleaning_eda.ipynb --inplace --timeout=180
python -m src.phase2_features
python -m src.temporal_splits
python -m ipykernel install --sys-prefix --name permit-processing-312
$env:PYTHONUTF8 = "1"
jupyter execute notebooks/phase3_regression.ipynb --inplace --timeout=180 --kernel_name=permit-processing-312
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
git diff --check
```

Both the Phase 0 audit and Phase 1 cleaner verify the CSV size, SHA-256, schema, and unique permit
numbers before producing outputs. The cleaner writes a local, Git-ignored event file under
`data/interim/` and a tracked aggregate summary under `reports/`. The notebook reads the approved
local CSV, reconciles the approved Phase 0 counts, and regenerates all Phase 1 figures. The test
suite and CI use synthetic fixtures and do not require the raw CSV.

The Phase 2 command always starts from the fingerprint-verified raw snapshot, applies the approved
Phase 1 cleaning in memory, and reconciles both approved summaries. It writes three local,
Git-ignored files under `data/processed/`: an eight-column Feature Set A matrix, separate row/label
metadata, and temporal split assignments. The standalone split command reproduces the assignment
file from the local metadata. `configs/features.yaml` is the explicit predictor registry;
`configs/temporal_splits.yaml` preserves the locked regression folds and the Phase 4 forecasting
dates without implementing forecasting.

The Phase 3 notebooks display saved aggregates and figures. Row-level predictions,
authorizations, and attempt receipts are Git-ignored under `local/`. These editable local records
support the record of one authorized evaluation per study. Both protected windows are consumed.
The Study 2 business-insights command reads those saved predictions, verifies their fingerprint,
and creates aggregate business outputs plus a Git-ignored private examples table without fitting
or scoring a model:

```powershell
python -m src.study2_business_insights
```

### Reproduce Phase 3 development in scratch directories

From the project root in PowerShell, with the Python 3.12 environment active, choose a fresh
run directory and pass all four output options:

```powershell
$run = "local/phase3-reproductions/run-01"
python -m src.phase3_regression `
  --metrics-output "$run/development_metrics.json" `
  --selection-output "$run/model_selection.json" `
  --report-output "$run/regression_report.md" `
  --figure-dir "$run/figures"
```

For Study 2, use `python -m src.study2_development --output-dir local/study2/reproduction-01`.
Use a fresh scratch directory for each development run. Both development CLIs reject writes
that would overwrite the frozen official outputs.

For final results, use the saved reports and notebooks linked above.

### Reproduce Phase 4 development

Use a fresh scratch directory because the official outputs are frozen against overwrite:

```powershell
$run = "local/phase4-reproductions/run-01"
python -m src.phase4_forecasting `
  --metrics-output "$run/development_metrics.json" `
  --selection-output "$run/model_selection.json" `
  --comparison-output "$run/model_comparison.md" `
  --report-output "$run/development_report.md" `
  --figure-output "$run/actual_vs_predicted.png" `
  --predictions-output "$run/development_predictions.csv"
```

The reporting notebook reads the saved development metrics and the fingerprint-verified
`local/phase4/development_predictions.csv`. Use `python -m src.phase4_final_reporting` to
regenerate the final report and figure from the saved local evaluation outputs. The final
notebook uses the published reports and figure. The one-time evaluation receipt is kept under
`local/phase4/`.

## Roadmap

0. Data Audit
1. Data Cleaning & EDA
2. Feature Engineering
3. Regression Modeling
4. Time-Series Forecasting
5. Business Insights & Release

## Limitations

A single snapshot cannot establish historical field availability and may contain later revisions.
Elapsed time from acceptance to issuance can include City review and time awaiting applicant
action. The regression target covers applications with valid issuance within 18 months and does
not predict whether issuance will occur. Phase 1 findings are descriptive, not causal.
