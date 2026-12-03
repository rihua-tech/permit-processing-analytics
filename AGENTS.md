# AGENTS.md

## Authority and scope
- Follow the approved `reference/Permit_Processing_Project_Guide_v1.2.docx` (local-only), subject to the explicit strict eligibility correction below. If the guide is unavailable, request it; do not infer missing requirements.
- Phase 0 is approved and merged. Current authorized work: Phase 1 data cleaning, EDA, and the pending Analysis Plan only. No Phase 2 feature engineering or model training yet.
- Both regression and weekly time-series forecasting are required in their designated phases. Do not expand the approved scope.
- Keep the project professional, simple, explainable and reproducible. Do not add unapproved algorithms, infrastructure or dependencies.
- Stop at each phase gate and obtain explicit reviewer approval before proceeding.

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
- The approved Phase 0 audit implements all ten corrections in Section 4.2. Reuse its validation logic in Phase 1 and do not modify its approved outputs.
- Keep functions small, import-safe and testable; use argparse, main(), schema checks and version reporting.
- Use pinned dependencies, Ruff and pytest; CI must use synthetic fixtures and not require the raw CSV.
- Report actual results, limitations, mismatches and blockers. If data licensing or the fundamental prediction point cannot be confirmed, report HOLD. Do not claim causal effects or established concept drift from descriptive evidence.
- The current status is CONDITIONAL GO. Phase 0 is complete; Phase 1 remains pending technical reviewer approval, and the Analysis Plan is not locked until that approval.

## Git workflow
- Work on the current phase branch. Keep diffs focused.
- Do not commit, push, merge, close issues or release without explicit user authorization.
- Do not self-approve Phase 1 or start Phase 2 automatically.
