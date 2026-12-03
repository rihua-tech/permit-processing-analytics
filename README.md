# Permit Processing Time Prediction & Workload Forecasting

A reproducible Data Science portfolio project using Seattle Building Permits data to support operational planning.

## Business questions

- Regression: estimate calendar days to issuance, conditional on valid issuance within 18 calendar months of application.
- Time-series forecasting: predict next week's Building permit application volume, regardless of issuance outcome.

## Current status: Phase 0 — CONDITIONAL GO

The [Phase 0 audit](audit/phase0_audit.md) is ready for technical review. It verified the approved data snapshot, reproduced the study and temporal eligibility counts, and documented the dataset license and prediction point. Training eligibility requires `AppliedDate + 18 calendar months < T`. Phase 1 requires explicit reviewer approval.

## Local setup

Recommended Python version: 3.12. From the project root (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See the [data documentation](data/README.md) for the approved snapshot and source metadata.

## Audit and testing

From the project root, with the environment active:

```powershell
python audit/phase0_audit.py data/raw/Building_Permits_20261202.csv
python -m ruff check .
python -m pytest -q
```

The audit verifies the CSV size and SHA-256 against the approved snapshot before writing [text](audit/phase0_output.txt) and [JSON](audit/phase0_summary.json) reports to `audit/`. A mismatch leaves existing reports intact. Use `--output-dir` to write to a different directory. The test suite and CI use synthetic fixtures.

## Roadmap

0. Data Audit
1. Data Cleaning & EDA
2. Feature Engineering
3. Regression Modeling
4. Time-Series Forecasting
5. Business Insights & Release

## Limitations

A single snapshot cannot establish historical field availability. Elapsed time from acceptance to issuance can include City review and time awaiting applicant action. The regression target covers applications with valid issuance within 18 months.
