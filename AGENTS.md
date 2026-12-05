# AGENTS.md

## Authority and scope
- Follow the approved `reference/Permit_Processing_Project_Guide_v1.2.docx` (local-only), subject to the explicit strict eligibility correction below. If the guide is unavailable, request it; do not infer missing requirements.
- Phase 0 through Phase 2 are approved and merged. Phase 3, including Studies 1 and 2, has passed independent technical review and is Project Owner-approved. Study 1 is frozen at `756571eb7163750684786aa7356c00aeda45842c`. Preserve both studies' implementations, official results, and fingerprints.
- The Project Owner-approved `docs/study2_amendment.md` and its frozen configuration, `configs/study2_permit_attributes.yaml`, supplement Guide v1.2 and the locked Analysis Plan for Study 2 only. The original optional Feature Set B experiment remains unauthorized.
- The Study 1 2025 H1 test and Study 2 2024 H2 holdout are both consumed under their separate one-time authorizations. Keep both windows and their results out of further model selection, tuning, or evaluation.
- Under Issue #5, the Project Owner approved Phase 4 development at methodology commit `bb3fe64064bd4ade0b4d1b6fa77ea6c5cc32e2b5` and authorized one protected 2025 forecasting backtest. The authorization is consumed. Use the saved results for acceptance and preserve the frozen selection and local attempt receipt.
- Under Issue #6, the Project Owner authorized Phase 5 business interpretation, documentation, portfolio presentation and final quality assurance on branch `phase5/final-delivery`. Use existing verified results only; do not conduct additional research, modeling or protected evaluation.
- The Project Owner subsequently removed the GitHub Release v1.0.0 requirement. Do not prepare release notes, create release tags or publish a GitHub release, and keep release-related requirements out of the final documentation. All other Phase 5 requirements remain approved.
- Both regression and weekly time-series forecasting are required in their designated phases. Do not expand the approved scope.
- Keep the project professional, simple, explainable and reproducible. Do not add unapproved algorithms, infrastructure or dependencies.
- Stop at the final portfolio acceptance gate. Project completion requires final acceptance, successful CI, PR merge and closure of Issue #6.

## Data integrity and temporal rules
- Treat `data/raw/Building_Permits_20261202.csv` as read-only. Never commit raw or processed datasets, or local reference files.
- The download date is 2026-12-02; the effective observation cutoff is 2026-12-01.
- Compute file size, SHA-256 and schema checks; preserve the original audit copies.
- Valid application dates are >= 2005-01-01 and <= the effective observation cutoff. Valid issuance must be >= application date and <= the effective cutoff. Keep valid same-day issuance; do not impute missing issuance dates.
- Training eligibility is strictly `AppliedDate + pd.DateOffset(months=18) < T`. This overrides the conflicting prose in Section 6.2. Do not use `<= T` or fixed-day approximations.
- The within-window issuance outcome is inclusive at the 18-calendar-month anniversary. The main regression population is Building applications received from 2020-01-01 through 2025-06-01 inclusive; labels are valid issuances within 18 months.
- Distinguish date parsing failures from original missingness. Fail explicitly on unexpected non-missing parse errors.
- Use only information available at the prediction time. Feature coverage is not proof of point-in-time availability. Follow Feature Sets A/B in the guide; keep unverified fields out of A. Never reconstruct historical status from StatusCurrent.
- Forecast weekly Building application counts, including applications without issuance; use complete Monday–Sunday weeks. Preserve the distinction between all-permit historical audit statistics and Building-only forecasting.

## Quality and reporting
- The approved Phase 0 audit implements all ten corrections in Section 4.2. Reuse its validation logic in later phases, and do not modify its approved outputs.
- Keep functions small, import-safe and testable; use argparse, main(), schema checks and version reporting.
- Use pinned dependencies, Ruff and pytest; CI must use synthetic fixtures and not require the raw CSV.
- Report actual results, limitations, mismatches and blockers. If data licensing or the fundamental prediction point cannot be confirmed, report HOLD. Do not claim causal effects or established concept drift from descriptive evidence.
- Dataset feasibility remains CONDITIONAL GO. Phase 1 technical approval locks the Analysis Plan. Subsequent methodological changes require a documented amendment and explicit approval before implementation and before accessing final-test results.

## Git workflow
- Work on the current phase branch. Keep diffs focused.
- Do not commit, push, create or merge a PR, or close Issue #6 without explicit user authorization.
- Preserve the frozen specifications, aggregate final metrics, and local attempt receipts. Use saved outputs for reporting. Evaluation retries require separate review and explicit fresh Project Owner authorization.
- Phase 4 passed independent final review with zero critical or major findings and received Project Owner approval. Preserve the accepted forecasting results. Phase 5 is authorized under Issue #6, but the protected evaluation must not be rerun.
