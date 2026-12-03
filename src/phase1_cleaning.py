"""Phase 1 cleaning for the approved Seattle Building Permits snapshot."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from audit import phase0_audit as audit

DEFAULT_OUTPUT_DIR = Path("data/interim")
DEFAULT_SUMMARY_PATH = Path("reports/phase1_cleaning_summary.json")
DEFAULT_PHASE0_SUMMARY = Path("audit/phase0_summary.json")
CLEANED_FILENAME = "phase1_cleaned_events.csv"
LONG_DURATION_DAYS = 1_095


def parse_est_project_cost(values: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parse comma-formatted costs while separating missingness from failures."""
    text = values.astype("string").str.strip()
    missing = text.isna() | text.eq("")
    normalized = text.mask(missing).str.replace(",", "", regex=False)
    parsed = pd.to_numeric(normalized, errors="coerce").astype("Float64")
    failed = ~missing & parsed.isna()
    counts = {
        "original_missing": int(missing.sum()),
        "parse_failed": int(failed.sum()),
        "parsed": int(parsed.notna().sum()),
        "negative": int(parsed.lt(0).sum()),
        "zero": int(parsed.eq(0).sum()),
    }
    if counts["parse_failed"]:
        examples = text[failed].value_counts().head(5).to_dict()
        raise ValueError(
            f"Unexpected non-missing EstProjectCost parse failures: "
            f"{counts['parse_failed']}; examples={examples}"
        )
    return parsed, counts


def _outcome_labels(outcomes: dict[str, pd.Series], valid_application: pd.Series) -> pd.Series:
    labels = pd.Series(pd.NA, index=valid_application.index, dtype="string")
    for name, mask in outcomes.items():
        labels.loc[valid_application & mask] = name
    if labels.loc[valid_application].isna().any():
        raise ValueError("Issuance outcome categories are not exhaustive for valid applications")
    return labels


def clean_frame(
    frame: pd.DataFrame,
    snapshot: dict[str, object],
    cutoff: pd.Timestamp = audit.CUTOFF,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply approved rules and return valid application events plus an audit summary."""
    dates, date_parsing = audit.parse_dates(frame)
    valid_application, valid_issuance, date_validity = audit.date_validity(dates, cutoff)
    costs, cost_parsing = parse_est_project_cost(frame["EstProjectCost"])
    outcomes = audit.outcome_masks(dates, valid_issuance, 18)
    outcome = _outcome_labels(outcomes, valid_application)
    applied = dates["AppliedDate"]
    issued = dates["IssuedDate"]
    days = (issued - applied).dt.days
    building = valid_application & frame["PermitTypeMapped"].eq("Building")
    regression_population = building & applied.between(audit.STUDY_START, audit.STUDY_END)
    regression_label = regression_population & outcomes["issued_within"]
    immature_application = valid_application & audit.anniversary(applied).gt(cutoff)

    cleaned = frame.loc[valid_application].copy()
    cleaned["EstProjectCostRaw"] = cleaned["EstProjectCost"]
    cleaned["EstProjectCost"] = costs.loc[valid_application]
    for field in audit.DATE_FORMATS:
        cleaned[field] = dates.loc[valid_application, field]
    cleaned["ValidIssuance"] = valid_issuance.loc[valid_application].astype(bool)
    cleaned["IssuanceOutcome18m"] = outcome.loc[valid_application]
    cleaned["DaysToIssuance"] = days.where(valid_issuance).loc[valid_application].astype("Int64")
    cleaned["LongValidDuration"] = (
        (valid_issuance & days.gt(LONG_DURATION_DAYS)).loc[valid_application].astype(bool)
    )
    cleaned["RegressionStudyPopulation"] = regression_population.loc[valid_application].astype(bool)
    cleaned["RegressionLabelWithin18m"] = regression_label.loc[valid_application].astype(bool)
    cleaned["ForecastingBuildingEvent"] = building.loc[valid_application].astype(bool)

    regression_outcomes = audit.outcome_counts(outcomes, regression_population)
    building_days = days[building & valid_issuance]
    all_days = days[valid_application & valid_issuance]
    phase0_reproduction = {
        "main_study_applications": int(regression_population.sum()),
        "main_study_valid_issuances": int((regression_population & valid_issuance).sum()),
        "main_study_outcomes_at_18_months": regression_outcomes,
        "main_study_within_window_duration": audit.duration_stats(days[regression_label]),
        "all_permits_over_1095_days": int(all_days.gt(LONG_DURATION_DAYS).sum()),
        "weekly": {
            "all_permits": audit.weekly_stats(
                audit.complete_week_counts(applied[valid_application], audit.WEEKLY_START, cutoff)
            ),
            "building": audit.weekly_stats(
                audit.complete_week_counts(applied[building], audit.WEEKLY_START, cutoff)
            ),
        },
        "temporal_eligibility": audit.temporal_counts(
            applied, regression_population, outcomes["issued_within"]
        ),
    }
    summary: dict[str, object] = {
        "snapshot": snapshot,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "effective_observation_cutoff": audit.date_text(cutoff),
        "date_parsing": date_parsing,
        "date_validity": date_validity,
        "estimated_project_cost_parsing": cost_parsing,
        "cleaning": {
            "source_rows": len(frame),
            "retained_valid_application_events": int(valid_application.sum()),
            "excluded_invalid_application_events": int((~valid_application).sum()),
            "valid_issuance_events": int((valid_application & valid_issuance).sum()),
            "same_day_valid_issuance_events": int(all_days.eq(0).sum()),
            "long_valid_duration_threshold_days": LONG_DURATION_DAYS,
            "long_valid_duration_events": int(all_days.gt(LONG_DURATION_DAYS).sum()),
            "issuance_outcomes_at_18_months": audit.outcome_counts(outcomes, valid_application),
        },
        "regression_population": {
            "application_start": audit.date_text(audit.STUDY_START),
            "application_end_inclusive": audit.date_text(audit.STUDY_END),
            "applications": int(regression_population.sum()),
            "valid_issuances": int((regression_population & valid_issuance).sum()),
            "within_18_month_labels": int(regression_label.sum()),
            "label_coverage": float(regression_label.sum() / regression_population.sum()),
            "outcomes_at_18_months": regression_outcomes,
            "same_day_labels": int(days[regression_label].eq(0).sum()),
        },
        "all_history_observation_window": {
            "immature_applications": int(immature_application.sum()),
            "right_censored_without_observed_issuance": int(
                (immature_application & outcomes["issuance_not_observed"]).sum()
            ),
        },
        "forecasting_population": {
            "valid_building_application_events_all_history": int(building.sum()),
            "earliest_application": audit.date_text(applied[building].min()),
            "latest_application": audit.date_text(applied[building].max()),
            "includes_events_without_valid_issuance": int((building & ~valid_issuance).sum()),
        },
        "historical_valid_duration": {
            "all_permits": audit.duration_stats(all_days),
            "building": audit.duration_stats(building_days),
        },
        "phase0_reproduction": phase0_reproduction,
    }
    return cleaned, summary


def reconcile_phase0(summary: dict[str, object], phase0_path: Path) -> dict[str, object]:
    """Compare Phase 1 cleaning counts with selected approved Phase 0 outputs."""
    approved = json.loads(phase0_path.read_text(encoding="utf-8"))
    reproduced = summary["phase0_reproduction"]
    checks = {
        "snapshot_bytes": (summary["snapshot"]["bytes"], approved["snapshot"]["bytes"]),
        "snapshot_sha256": (summary["snapshot"]["sha256"], approved["snapshot"]["sha256"]),
        "date_parsing": (summary["date_parsing"], approved["date_parsing"]),
        "date_validity": (summary["date_validity"], approved["date_validity"]),
        "main_study_applications": (
            reproduced["main_study_applications"],
            approved["main_study"]["applications"],
        ),
        "main_study_valid_issuances": (
            reproduced["main_study_valid_issuances"],
            approved["main_study"]["valid_issuances"],
        ),
        "main_study_outcomes": (
            reproduced["main_study_outcomes_at_18_months"],
            approved["main_study"]["outcomes_at_18_months"],
        ),
        "main_study_duration": (
            reproduced["main_study_within_window_duration"],
            approved["main_study"]["within_window_duration"],
        ),
        "long_duration_count": (
            reproduced["all_permits_over_1095_days"],
            approved["historical_durations"]["all_permits_over_1095_days"],
        ),
        "temporal_eligibility": (
            reproduced["temporal_eligibility"],
            approved["temporal_eligibility"],
        ),
        "weekly": (reproduced["weekly"], approved["weekly"]),
    }
    mismatches = {
        name: {"phase1": current, "phase0": expected}
        for name, (current, expected) in checks.items()
        if current != expected
    }
    return {
        "phase0_summary": phase0_path.as_posix(),
        "checks": len(checks),
        "matched": len(checks) - len(mismatches),
        "mismatches": mismatches,
        "status": "MATCH" if not mismatches else "MISMATCH",
    }


def _atomic_json(data: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        json.dump(data, target, indent=2, sort_keys=True)
        target.write("\n")
        temporary = Path(target.name)
    os.replace(temporary, path)


def write_outputs(
    cleaned: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
    summary_path: Path,
) -> Path:
    """Write the local cleaned event file and tracked aggregate summary atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = output_dir / CLEANED_FILENAME
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=output_dir, delete=False
    ) as target:
        temporary = Path(target.name)
        cleaned.to_csv(target, index=False, date_format="%Y-%m-%d")
    os.replace(temporary, cleaned_path)
    _atomic_json(summary, summary_path)
    return cleaned_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=audit.CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--phase0-summary", type=Path, default=DEFAULT_PHASE0_SUMMARY)
    parser.add_argument("--skip-reconciliation", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        frame, snapshot = audit.read_snapshot(args.csv)
        cleaned, summary = clean_frame(frame, snapshot)
        if not args.skip_reconciliation:
            reconciliation = reconcile_phase0(summary, args.phase0_summary)
            summary["phase0_reconciliation"] = reconciliation
            if reconciliation["status"] != "MATCH":
                raise ValueError(f"Phase 0 reconciliation failed: {reconciliation['mismatches']}")
        cleaned_path = write_outputs(cleaned, summary, args.output_dir, args.summary_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"Cleaned {len(cleaned):,} valid application events to {cleaned_path}; "
        f"summary: {args.summary_path}"
    )


if __name__ == "__main__":
    main()
