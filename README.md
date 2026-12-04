# Permit Processing Time Prediction & Workload Forecasting

A reproducible Data Science portfolio project using Seattle Building Permits data to support operational planning.

## Business questions

- Regression: estimate calendar days to issuance, conditional on valid issuance within 18 calendar months of application.
- Time-series forecasting: predict next week's Building permit application volume, regardless of issuance outcome.

## Phase 3 Step B awaits final technical review

Phase 0 through Phase 2 are approved and merged. Phase 3 compares the four locked regression
families on the three approved temporal development folds. Independent review approved the global
Historical Median, which had 86.788 days mean development MAE. The best ML candidate was log-scale
Random Forest at 90.299 days.

The project owner authorized one protected evaluation on 2026-12-04. The fitted median was
49 calendar days. Final MAE was 69.867 days, RMSE was 103.320 days, and R² was −0.120 across
2,071 of 2,305 applications (89.85% label coverage). The constant provides a planning reference
for the conditional cohort and has limited value for individual estimates.
See the [Phase 3 report](reports/phase3_regression_report.md),
[final metrics](reports/phase3_final_test_metrics.json),
[development metrics](reports/phase3_development_metrics.json), and
[frozen selection](reports/phase3_model_selection.json).

Dataset feasibility remains **CONDITIONAL GO**. Regression training eligibility is strictly
`AppliedDate + 18 calendar months < T`. The frozen selection and configuration SHA-256 hashes
identify the exact bytes covered by the authorization. Version-control evidence cannot
independently establish that the configuration predates every development evaluation.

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

The development job verified the raw and Phase 2 fingerprints, row alignment, predictor allowlist,
and split counts before training. Preserve its frozen outputs for review. The guarded
`src.phase3_final_evaluation` entry point validated the local authorization and frozen inputs.
The authorization, attempt receipt, and row-level predictions are Git-ignored under `local/`.
The saved metrics and local records are consistent with one completed evaluation. The local
authorization and receipt are editable files and do not constitute an immutable external audit
log. The notebook displays the aggregate results and figures without loading local rows or
fitting a model.

### Reproduce Phase 3 in a separate directory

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

The development CLI checks all destinations before loading data or fitting models. It rejects
existing files, overlapping output paths, and writes directly into the official artifact
directories `reports/`, `reports/figures/`, and `local/`. Choose a new run directory for each
reproduction and compare its results with the frozen outputs.

To reproduce the final figures and print the final tables from the saved local predictions,
use `python -m src.phase3_final_reporting --figure-dir "$run/final-figures"`. This reads the
saved results without invoking the evaluator.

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
