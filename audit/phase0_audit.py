"""Phase 0 feasibility audit for the Seattle Building Permits snapshot."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path("data/raw/Building_Permits_20261202.csv")
EXPECTED_BYTES = 103_784_673
EXPECTED_SHA256 = "5e792e68aca5440662bac3678334a3a2be782f02618a1cd1dc9602d42e0cfae4"
CUTOFF = pd.Timestamp("2026-12-01")
FIRST_VALID_APPLICATION = pd.Timestamp("2005-01-01")
STUDY_START = pd.Timestamp("2020-01-01")
STUDY_END = pd.Timestamp("2025-06-01")
WEEKLY_START = pd.Timestamp("2006-01-01")
DATE_FORMATS = {
    "AppliedDate": "ISO8601",
    "IssuedDate": "ISO8601",
    "ExpiresDate": "ISO8601",
    "CompletedDate": "ISO8601",
    "ReadyToIssueDate": "%Y %b %d %I:%M:%S %p",
    "InitialReviewCompleteDate": "%Y %b %d %I:%M:%S %p",
    "PlanReviewCompleteDate": "%Y %b %d %I:%M:%S %p",
}
FEATURE_FIELDS = (
    "PermitClass",
    "PermitClassMapped",
    "PermitTypeDesc",
    "EstProjectCost",
    "HousingUnits",
    "HousingCategory",
    "Zoning",
    "DwellingUnitType",
    "StandardPlan",
    "ContractorCompanyName",
    "OriginalZip",
    "Latitude",
    "Longitude",
    "Description",
)
PROHIBITED_FIELDS = (
    "Description",
    "StatusCurrent",
    "ExpiresDate",
    "CompletedDate",
    "NumberReviewCycles",
    "DaysOutCorrections",
    "TotalDaysPlanReview",
    "DaysInitialPlanReview",
    "DaysPlanReviewCity",
    "DaysIssuePermitCity",
    "InitialReviewCompleteDate",
    "PlanReviewCompleteDate",
    "ReadyToIssueDate",
)
EXPECTED_COLUMNS = {
    *DATE_FORMATS,
    *FEATURE_FIELDS,
    *PROHIBITED_FIELDS,
    "PermitNum",
    "PermitTypeMapped",
    "HousingUnitsRemoved",
    "HousingUnitsAdded",
    "RelatedMup",
    "OriginalAddress1",
    "OriginalCity",
    "OriginalState",
    "Link",
    "Location1",
    "DependentBuilding",
    "ParentPermitNum",
    "Development Site",
}
EVALUATION_WINDOWS = (
    ("2022 H1", "2022-01-01", "2022-06-30"),
    ("2022 H2", "2022-07-01", "2022-12-31"),
    ("2023 H1", "2023-01-01", "2023-06-30"),
    ("Final test", "2025-01-01", "2025-06-01"),
)


def read_snapshot(path):
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        if size != EXPECTED_BYTES or sha256 != EXPECTED_SHA256:
            raise ValueError(
                f"Snapshot fingerprint mismatch for {path}: "
                f"expected {EXPECTED_BYTES:,} bytes and SHA-256 {EXPECTED_SHA256}, "
                f"got {size:,} bytes and SHA-256 {sha256}"
            )
        source.seek(0)
        with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as csv_source:
            columns = next(csv.reader(csv_source), [])
            missing = EXPECTED_COLUMNS.difference(columns)
            unexpected = set(columns).difference(EXPECTED_COLUMNS)
            if missing or unexpected or len(columns) != len(EXPECTED_COLUMNS):
                duplicates = len(columns) - len(set(columns))
                raise ValueError(
                    f"Unexpected schema: {len(columns)} columns, missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}, duplicate columns={duplicates}"
                )
            csv_source.seek(0)
            frame = pd.read_csv(csv_source, dtype="string", keep_default_na=False, index_col=False)

    permit_ids = frame["PermitNum"].str.strip()
    blank_ids = int(permit_ids.eq("").sum())
    duplicate_ids = int(permit_ids.duplicated().sum())
    if blank_ids or duplicate_ids:
        raise ValueError(
            f"Invalid PermitNum: {blank_ids} blank, {duplicate_ids} duplicate occurrences"
        )
    return frame, {
        "file": path.name,
        "bytes": size,
        "sha256": sha256,
        "fingerprint_verified": True,
        "rows": len(frame),
        "columns": len(columns),
        "column_names": columns,
        "unique_permit_numbers": int(permit_ids.nunique()),
    }


def parse_dates(frame):
    """Audit all date fields and reject every non-empty value that fails parsing."""
    parsed = {}
    counts = {}
    for field, date_format in DATE_FORMATS.items():
        values = frame[field]
        missing = values.isna() | values.eq("")
        dates = pd.to_datetime(values.mask(missing), format=date_format, errors="coerce")
        failed = ~missing & dates.isna()
        counts[field] = {
            "original_missing": int(missing.sum()),
            "parse_failed": int(failed.sum()),
            "parsed": int(dates.notna().sum()),
        }
        parsed[field] = dates
    if any(count["parse_failed"] for count in counts.values()):
        raise ValueError("Unparseable non-missing dates:\n" + pd.DataFrame(counts).T.to_string())

    # SDCI publishes floating timestamps. The audit works at local calendar-day precision.
    for field, dates in parsed.items():
        if not pd.api.types.is_datetime64_dtype(dates.dtype):
            raise ValueError(f"{field} must contain timezone-naive dates")
    return pd.DataFrame({field: dates.dt.normalize() for field, dates in parsed.items()}), counts


def date_validity(dates, cutoff):
    """Return shared masks and sequential exclusion counts for application and issuance dates."""
    applied, issued = dates["AppliedDate"], dates["IssuedDate"]
    early_application = applied.lt(FIRST_VALID_APPLICATION)
    future_application = applied.gt(cutoff)
    valid_application = applied.notna() & ~early_application & ~future_application

    before_application = valid_application & issued.lt(applied)
    future_issuance = valid_application & issued.gt(cutoff)
    valid_issuance = valid_application & issued.notna() & ~before_application & ~future_issuance
    return (
        valid_application,
        valid_issuance,
        {
            "missing_application": int(applied.isna().sum()),
            "missing_application_with_recorded_issuance": int(
                (applied.isna() & issued.notna()).sum()
            ),
            "application_before_minimum": int(early_application.sum()),
            "application_after_cutoff": int(future_application.sum()),
            "valid_application": int(valid_application.sum()),
            "missing_issuance_among_valid_applications": int(
                (valid_application & issued.isna()).sum()
            ),
            "issuance_before_application": int(before_application.sum()),
            "issuance_after_cutoff": int(future_issuance.sum()),
            "valid_issuance": int(valid_issuance.sum()),
        },
    )


def anniversary(applied, months=18):
    return applied + pd.DateOffset(months=months)


def outcome_masks(dates, valid_issuance, months):
    """Classify valid applications against an inclusive calendar-month outcome window."""
    issued = dates["IssuedDate"]
    within = issued.le(anniversary(dates["AppliedDate"], months))
    return {
        "issued_within": valid_issuance & within,
        "issued_later": valid_issuance & ~within,
        "invalid_issuance_date": issued.notna() & ~valid_issuance,
        "issuance_not_observed": issued.isna(),
    }


def outcome_counts(outcomes, population):
    return {name: int((mask & population).sum()) for name, mask in outcomes.items()}


def maturity_comparison(dates, valid_issuance, building, cutoff):
    applied = dates["AppliedDate"]
    cohort = building & applied.ge(STUDY_START) & anniversary(applied, 24).le(cutoff)
    size = int(cohort.sum())
    horizons = []
    for months in (6, 12, 18, 24):
        counts = outcome_counts(outcome_masks(dates, valid_issuance, months), cohort)
        horizons.append(
            {
                "months": months,
                "counts": counts,
                "shares": {name: count / size if size else None for name, count in counts.items()},
            }
        )
    return {"applications": size, "horizons": horizons}


def temporal_counts(applied, population, labels):
    mature_on = anniversary(applied)
    folds = []
    for name, start, end in EVALUATION_WINDOWS:
        eligible = population & mature_on.lt(pd.Timestamp(start))
        evaluation = population & applied.between(start, end)
        latest = applied[eligible].max()
        folds.append(
            {
                "name": name,
                "training_cutoff": start,
                "latest_eligible_application": date_text(latest),
                "training_applications": int(eligible.sum()),
                "training_labels": int((eligible & labels).sum()),
                "evaluation_end_inclusive": end,
                "evaluation_applications": int(evaluation.sum()),
                "evaluation_labels": int((evaluation & labels).sum()),
            }
        )
    return folds


def complete_week_counts(applied, start, cutoff):
    """Count Monday–Sunday weeks, including empty weeks in the observation interval."""
    first_monday = start + pd.Timedelta(days=(-start.dayofweek) % 7)
    last_sunday = cutoff - pd.Timedelta(days=(cutoff.dayofweek + 1) % 7)
    week_ends = pd.date_range(first_monday + pd.Timedelta(days=6), last_sunday, freq="W-SUN")
    observed = applied[applied.between(first_monday, last_sunday)]
    daily_events = pd.Series(1, index=pd.DatetimeIndex(observed), dtype=int)
    return daily_events.resample("W-SUN").size().reindex(week_ends, fill_value=0)


def weekly_stats(counts):
    mean = float(counts.mean()) if len(counts) else None
    return {
        "complete_weeks": len(counts),
        "first_week_start": date_text(counts.index.min() - pd.Timedelta(days=6)),
        "last_week_end": date_text(counts.index.max()),
        "applications": int(counts.sum()),
        "zero_weeks": int(counts.eq(0).sum()),
        "mean": mean,
        "median": float(counts.median()) if len(counts) else None,
        "coefficient_of_variation": float(counts.std() / mean)
        if len(counts) > 1 and mean
        else None,
    }


def date_text(date):
    return None if pd.isna(date) else date.date().isoformat()


def duration_stats(days):
    return {
        "labels": len(days),
        "median_days": float(days.median()) if len(days) else None,
        "p80_days": float(days.quantile(0.8)) if len(days) else None,
        "same_day_count": int(days.eq(0).sum()),
        "same_day_share": float(days.eq(0).mean()) if len(days) else None,
    }


def feature_coverage(frame, population, applied):
    values = frame.loc[population, list(FEATURE_FIELDS)].apply(lambda field: field.str.strip())
    nonempty = values.notna() & values.ne("")
    placeholders = values.eq("N/A").fillna(False)
    present = nonempty & ~placeholders
    by_year = present.groupby(applied[population].dt.year).mean()
    return {
        "population": len(present),
        "nonempty_counts": {field: int(count) for field, count in nonempty.sum().items()},
        "literal_na_counts": {field: int(count) for field, count in placeholders.sum().items()},
        "coverage_share": {
            field: float(share) if len(present) else None for field, share in present.mean().items()
        },
        "share_by_application_year": {
            str(year): row for year, row in by_year.to_dict("index").items()
        },
    }


def summarize(frame, snapshot, cutoff=CUTOFF):
    dates, parsing = parse_dates(frame)
    applied, issued = dates["AppliedDate"], dates["IssuedDate"]
    valid_application, valid_issuance, validity = date_validity(dates, cutoff)
    building = valid_application & frame["PermitTypeMapped"].eq("Building")
    population = building & applied.between(STUDY_START, STUDY_END)
    outcomes = outcome_masks(dates, valid_issuance, 18)
    days = (issued - applied).dt.days
    building_days = days[building & valid_issuance]
    return {
        "snapshot": snapshot,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "effective_observation_cutoff": date_text(cutoff),
        "date_parsing": parsing,
        "date_validity": validity,
        "historical_durations": {
            "all_permits": duration_stats(days[valid_issuance]),
            "building": duration_stats(building_days),
            "all_permits_over_1095_days": int(days[valid_issuance].gt(1095).sum()),
            "building_by_application_year": {
                str(int(year)): duration_stats(values)
                for year, values in building_days.groupby(applied.dt.year)
            },
        },
        "fixed_maturity_cohort": maturity_comparison(dates, valid_issuance, building, cutoff),
        "main_study": {
            "application_start": date_text(STUDY_START),
            "application_end_inclusive": date_text(STUDY_END),
            "applications": int(population.sum()),
            "valid_issuances": int((population & valid_issuance).sum()),
            "outcomes_at_18_months": outcome_counts(outcomes, population),
            "within_window_duration": duration_stats(days[population & outcomes["issued_within"]]),
        },
        "feature_coverage": feature_coverage(frame, population, applied),
        "prohibited_predictors": list(PROHIBITED_FIELDS),
        "temporal_eligibility": temporal_counts(applied, population, outcomes["issued_within"]),
        "weekly": {
            "all_permits": weekly_stats(
                complete_week_counts(applied[valid_application], WEEKLY_START, cutoff)
            ),
            "building": weekly_stats(complete_week_counts(applied[building], WEEKLY_START, cutoff)),
        },
    }


def render_output(summary):
    """Render the audit results as text, using the JSON summary as the source."""
    snapshot = summary["snapshot"]
    sections = [
        ("Snapshot", "\n".join(f"{k}: {v}" for k, v in snapshot.items() if k != "column_names")),
        ("Versions", pd.Series(summary["versions"]).to_string()),
        ("Date parsing", pd.DataFrame(summary["date_parsing"]).T.to_string()),
        ("Date validity", pd.Series(summary["date_validity"]).to_string()),
    ]
    historical = summary["historical_durations"]
    sections.append(
        (
            "Historical duration (valid issuance)",
            pd.DataFrame(
                {key: historical[key] for key in ("all_permits", "building")}
            ).T.to_string()
            + f"\nAll permits over 1,095 days: {historical['all_permits_over_1095_days']:,}"
            + "\nBuilding by application year (observed temporal distribution shift):\n"
            + pd.DataFrame(historical["building_by_application_year"]).T.to_string(),
        )
    )
    study = summary["main_study"]
    sections.append(
        (
            "Main Building study population",
            f"{study['application_start']} through {study['application_end_inclusive']} inclusive\n"
            f"Applications: {study['applications']:,}\nValid issuances: {study['valid_issuances']:,}\n"
            + pd.Series(study["outcomes_at_18_months"]).to_string()
            + "\nWithin-window duration:\n"
            + pd.Series(study["within_window_duration"]).to_string(),
        )
    )
    maturity = summary["fixed_maturity_cohort"]
    sections.append(
        (
            "Fixed Building maturity cohort",
            f"Applications from 2020 onward with 24 calendar months observed: {maturity['applications']:,}\n"
            + pd.DataFrame(
                [{"months": row["months"], **row["counts"]} for row in maturity["horizons"]]
            ).to_string(index=False)
            + "\nShares (all cohort applications):\n"
            + pd.DataFrame(
                [{"months": row["months"], **row["shares"]} for row in maturity["horizons"]]
            ).to_string(index=False, float_format="{:.4f}".format),
        )
    )
    coverage = summary["feature_coverage"]
    sections.append(
        (
            "Feature coverage (snapshot presence only)",
            f"Denominator: all {coverage['population']:,} main study applications\n"
            + pd.DataFrame(
                {
                    "nonempty": coverage["nonempty_counts"],
                    "literal_N/A": coverage["literal_na_counts"],
                    "coverage_share": coverage["coverage_share"],
                }
            ).to_string(float_format="{:.4f}".format)
            + "\nShare by application year (excluding literal N/A):\n"
            + pd.DataFrame(coverage["share_by_application_year"]).T.to_string(
                float_format="{:.4f}".format
            )
            + "\nProhibited predictors: "
            + ", ".join(summary["prohibited_predictors"]),
        )
    )
    sections.extend(
        [
            (
                "Temporal counts (training anniversary strictly before cutoff)",
                pd.DataFrame(summary["temporal_eligibility"]).to_string(index=False),
            ),
            (
                "Complete Monday–Sunday weeks since 2006",
                pd.DataFrame(summary["weekly"]).to_string(),
            ),
        ]
    )
    header = f"Phase 0 data audit\nEffective observation cutoff: {summary['effective_observation_cutoff']}\n"
    return header + "".join(f"\n{title}\n{body}\n" for title, body in sections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=CSV, help="local snapshot CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("audit"), help="report directory")
    args = parser.parse_args(argv)
    try:
        frame, snapshot = read_snapshot(args.csv)
        summary = summarize(frame, snapshot)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = render_output(summary)
    (args.output_dir / "phase0_output.txt").write_text(output, encoding="utf-8", newline="\n")
    (args.output_dir / "phase0_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Audit reports written to {args.output_dir}")


if __name__ == "__main__":
    main()
