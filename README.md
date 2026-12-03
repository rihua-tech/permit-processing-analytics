# Permit Processing Time Prediction & Workload Forecasting

A reproducible Data Science portfolio project using Seattle Building Permits data to support operational planning.

## Business questions

- Regression: estimate calendar days to issuance, conditional on valid issuance within 18 calendar months of application.
- Time-series forecasting: predict next week's Building permit application volume, regardless of issuance outcome.

## Current status: Phase 0 — CONDITIONAL GO

This is a starter repository, not a completed analysis. No model has been trained. The existing exploratory audit script, report and text output are preserved unchanged in `audit/`; they contain known issues and are not approved deliverables. The guide and untouched backup copies are local-only in `reference/`.

Phase 0 must correct all ten items in Section 4.2 of the approved guide, verify data licensing and the fundamental prediction point, generate reproducible outputs, and pass independent review before Phase 1. The strict training eligibility rule is `AppliedDate + 18 calendar months < T`.

## Local setup

Recommended Python version: 3.12. From the project root (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dependency pins are starter choices, to be validated during Phase 0. See `data/README.md` for the approved snapshot metadata.

## Audit and testing

The legacy script is not the corrected audit and should not be used as an acceptance check. The corrected CLI, `audit/phase0_summary.json`, `tests/test_phase0_audit.py`, and `.github/workflows/ci.yml` will be implemented during Phase 0. No test or CI pass is claimed yet. Update this section with the verified reproduction commands during implementation.

## Roadmap

0. Data Audit
1. Data Cleaning & EDA
2. Feature Engineering
3. Regression Modeling
4. Time-Series Forecasting
5. Business Insights & Release

## Limitations

A single historical snapshot does not establish historical field availability. Issuance duration is not equivalent to government-controlled processing time; the regression task cannot guarantee that an application will be issued. Licensing and prediction-point verification are pending.
