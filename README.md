# Permit Processing Time Prediction & Workload Forecasting

A reproducible Data Science portfolio project using Seattle Building Permits data to support operational planning.

## Business questions

- Regression: estimate calendar days to issuance, conditional on valid issuance within 18 calendar months of application.
- Time-series forecasting: predict next week's Building permit application volume, regardless of issuance outcome.

## Current status: Phase 1 technically approved, pending merge

Phase 0 was approved and merged. Phase 1 completed technical review on 2026-12-03 and is
pending merge in [PR #8](https://github.com/rihua-tech/permit-processing-analytics/pull/8).
It includes reproducible cleaning, the approved and locked [Analysis Plan](analysis_plan.md),
an executed EDA notebook, six figures, and the [findings report](reports/phase1_cleaning_eda_report.md).

Dataset feasibility remains **CONDITIONAL GO**. Regression training eligibility is strictly
`AppliedDate + 18 calendar months < T`. Phase 2 requires separate authorization.

## Local setup

Recommended Python version: 3.12. From the project root (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See the [data documentation](data/README.md) for the approved snapshot and source metadata.

## Cleaning, EDA, and testing

From the project root, with the environment active:

```powershell
python audit/phase0_audit.py data/raw/Building_Permits_20261202.csv
python -m src.phase1_cleaning
jupyter execute notebooks/phase1_cleaning_eda.ipynb --inplace --timeout=180
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Both the Phase 0 audit and Phase 1 cleaner verify the CSV size, SHA-256, schema, and unique permit
numbers before producing outputs. The cleaner writes a local, Git-ignored event file under
`data/interim/` and a tracked aggregate summary under `reports/`. The notebook reads the approved
local CSV, reconciles the approved Phase 0 counts, and regenerates all Phase 1 figures. The test
suite and CI use synthetic fixtures and do not require the raw CSV.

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
