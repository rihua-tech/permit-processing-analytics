"""Phase 2 leakage-aware features for the approved permit snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from audit import phase0_audit as audit
from src import phase1_cleaning as cleaning
from src import temporal_splits

DEFAULT_FEATURE_CONFIG = Path("configs/features.yaml")
DEFAULT_SPLIT_CONFIG = Path("configs/temporal_splits.yaml")
DEFAULT_PHASE0_SUMMARY = Path("audit/phase0_summary.json")
DEFAULT_PHASE1_SUMMARY = Path("reports/phase1_cleaning_summary.json")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_SUMMARY_PATH = Path("reports/phase2_feature_summary.json")
FEATURES_FILENAME = "phase2_feature_set_a.csv"
METADATA_FILENAME = "phase2_feature_metadata.csv"
SPLITS_FILENAME = "phase2_temporal_split_assignments.csv"
RECONCILIATION_FLOAT_ABS_TOLERANCE = 1e-12

FEATURE_SET_A = (
    "application_month",
    "application_day_of_week",
    "application_quarter",
    "applications_prior_7d",
    "applications_prior_30d",
    "applications_prior_90d",
    "issuances_prior_30d",
    "issuances_prior_90d",
)

FEATURE_SET_B_ADDITIONS = (
    "PermitTypeDesc",
    "PermitClass",
    "coarse_zip_area",
    "EstProjectCost",
    "HousingUnits",
)

REQUIRED_CLEANED_COLUMNS = {
    "PermitNum",
    "PermitTypeDesc",
    "AppliedDate",
    "IssuedDate",
    "ValidIssuance",
    "IssuanceOutcome18m",
    "DaysToIssuance",
    "RegressionStudyPopulation",
    "RegressionLabelWithin18m",
    "ForecastingBuildingEvent",
}


def load_feature_config(path: Path = DEFAULT_FEATURE_CONFIG) -> dict[str, object]:
    """Load the feature registry and enforce the locked allowlists."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    feature_sets = config.get("feature_sets", {})
    set_a = tuple(feature_sets.get("A", {}).get("predictor_allowlist", []))
    set_b = tuple(feature_sets.get("B", {}).get("predictor_allowlist", []))
    prohibited = tuple(config.get("prohibited_predictors", []))
    if set_a != FEATURE_SET_A:
        raise ValueError(f"Feature Set A must equal the locked allowlist: {FEATURE_SET_A}")
    if set_b != FEATURE_SET_A + FEATURE_SET_B_ADDITIONS:
        raise ValueError("Feature Set B must contain Set A followed by the five approved additions")
    if set(prohibited) != set(audit.PROHIBITED_FIELDS):
        raise ValueError("Prohibited predictor registry does not match the approved list")
    if set(set_b) & set(prohibited):
        raise ValueError("A prohibited predictor appears in an approved allowlist")
    return config


def _boolean_column(frame: pd.DataFrame, name: str) -> pd.Series:
    values = frame[name]
    if values.dtype == bool:
        return values
    normalized = values.astype("string").str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError(f"{name} must contain only booleans")
    return normalized.eq("true")


def historical_daily_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all valid historical Building events on a continuous calendar."""
    missing = REQUIRED_CLEANED_COLUMNS.difference(cleaned.columns)
    if missing:
        raise ValueError(f"Missing cleaned columns: {sorted(missing)}")
    building = _boolean_column(cleaned, "ForecastingBuildingEvent")
    valid_issuance = building & _boolean_column(cleaned, "ValidIssuance")
    applied = pd.to_datetime(cleaned.loc[building, "AppliedDate"], errors="raise").dt.normalize()
    issued = pd.to_datetime(
        cleaned.loc[valid_issuance, "IssuedDate"], errors="raise"
    ).dt.normalize()
    if applied.empty:
        raise ValueError("No valid historical Building application events")
    if issued.isna().any():
        raise ValueError("Valid issuance events cannot have missing IssuedDate")

    end_candidates = [applied.max()]
    if not issued.empty:
        end_candidates.append(issued.max())
    calendar = pd.date_range(applied.min(), max(end_candidates), freq="D")
    application_counts = applied.value_counts().reindex(calendar, fill_value=0).sort_index()
    issuance_counts = issued.value_counts().reindex(calendar, fill_value=0).sort_index()
    daily = pd.DataFrame(index=calendar)
    for days in (7, 30, 90):
        daily[f"applications_prior_{days}d"] = (
            application_counts.shift(1).rolling(days, min_periods=1).sum().fillna(0)
        )
    for days in (30, 90):
        daily[f"issuances_prior_{days}d"] = (
            issuance_counts.shift(1).rolling(days, min_periods=1).sum().fillna(0)
        )
    return daily.astype("int64")


def build_feature_set_a(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the eight primary predictors and separate row metadata."""
    missing = REQUIRED_CLEANED_COLUMNS.difference(cleaned.columns)
    if missing:
        raise ValueError(f"Missing cleaned columns: {sorted(missing)}")
    population = _boolean_column(cleaned, "RegressionStudyPopulation")
    modeling = cleaned.loc[population].copy()
    modeling["AppliedDate"] = pd.to_datetime(modeling["AppliedDate"], errors="raise").dt.normalize()
    modeling["IssuedDate"] = pd.to_datetime(modeling["IssuedDate"], errors="coerce").dt.normalize()
    modeling = modeling.sort_values(["AppliedDate", "PermitNum"], kind="stable").reset_index(
        drop=True
    )
    daily = historical_daily_features(cleaned)
    applied = modeling["AppliedDate"]

    features = pd.DataFrame(
        {
            "application_month": applied.dt.month,
            "application_day_of_week": applied.dt.dayofweek,
            "application_quarter": applied.dt.quarter,
        }
    )
    workload_columns = list(FEATURE_SET_A[3:])
    workload = daily.reindex(pd.DatetimeIndex(applied))[workload_columns].reset_index(drop=True)
    if workload.isna().any().any():
        raise ValueError("Historical calendar does not cover every regression prediction date")
    features = pd.concat([features.reset_index(drop=True), workload], axis=1)
    features = features.loc[:, list(FEATURE_SET_A)].astype("int64")
    if (features < 0).any().any():
        raise ValueError("Feature Set A workload counts must be nonnegative")

    metadata = pd.DataFrame(
        {
            "feature_row_index": np.arange(len(modeling), dtype="int64"),
            "PermitNum": modeling["PermitNum"].astype("string"),
            "AppliedDate": applied,
            "IssuedDate": modeling["IssuedDate"],
            "ValidIssuance": _boolean_column(modeling, "ValidIssuance").to_numpy(),
            "IssuanceOutcome18m": modeling["IssuanceOutcome18m"].astype("string"),
            "RegressionLabelWithin18m": _boolean_column(
                modeling, "RegressionLabelWithin18m"
            ).to_numpy(),
            "DaysToIssuance": modeling["DaysToIssuance"].astype("Int64"),
            "PermitTypeDesc": modeling["PermitTypeDesc"].astype("string"),
        }
    )
    return features, metadata


def _reconciliation_values_equal(actual: object, expected: object) -> bool:
    """Compare nested audit values, tolerating only machine-level float noise."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _reconciliation_values_equal(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _reconciliation_values_equal(left, right)
            for left, right in zip(actual, expected, strict=True)
        )
    if isinstance(actual, float) and isinstance(expected, float):
        return bool(np.isclose(actual, expected, rtol=0, atol=RECONCILIATION_FLOAT_ABS_TOLERANCE))
    return actual == expected


def normalize_phase0_reconciliation(
    reconciliation: dict[str, object],
) -> tuple[dict[str, object], list[str]]:
    """Accept only tolerance-level float differences from the approved Phase 0 check."""
    if reconciliation["status"] == "MATCH":
        return reconciliation, []
    tolerance_only = []
    material = {}
    for name, difference in reconciliation["mismatches"].items():
        if _reconciliation_values_equal(difference["phase1"], difference["phase0"]):
            tolerance_only.append(name)
        else:
            material[name] = difference
    normalized = dict(reconciliation)
    normalized["mismatches"] = material
    normalized["matched"] = int(normalized["checks"]) - len(material)
    normalized["status"] = "MATCH" if not material else "MISMATCH"
    return normalized, tolerance_only


def reconcile_phase1(current: dict[str, object], approved_path: Path) -> dict[str, object]:
    """Reconcile regenerated cleaning results with the approved Phase 1 summary."""
    approved = json.loads(approved_path.read_text(encoding="utf-8"))
    checks = {
        "snapshot": (current["snapshot"], approved["snapshot"]),
        "date_parsing": (current["date_parsing"], approved["date_parsing"]),
        "date_validity": (current["date_validity"], approved["date_validity"]),
        "cleaning": (current["cleaning"], approved["cleaning"]),
        "regression_population": (
            current["regression_population"],
            approved["regression_population"],
        ),
        "forecasting_population": (
            current["forecasting_population"],
            approved["forecasting_population"],
        ),
        "phase0_reconciliation": (
            current["phase0_reconciliation"],
            approved["phase0_reconciliation"],
        ),
    }
    tolerance_only = [
        name
        for name, (actual, expected) in checks.items()
        if actual != expected and _reconciliation_values_equal(actual, expected)
    ]
    mismatches = {
        name: {"phase2_regeneration": actual, "approved_phase1": expected}
        for name, (actual, expected) in checks.items()
        if not _reconciliation_values_equal(actual, expected)
    }
    return {
        "approved_summary": approved_path.as_posix(),
        "checks": len(checks),
        "matched": len(checks) - len(mismatches),
        "mismatches": mismatches,
        "float_tolerance_absolute": RECONCILIATION_FLOAT_ABS_TOLERANCE,
        "tolerance_only_differences": tolerance_only,
        "status": "MATCH" if not mismatches else "MISMATCH",
    }


def frame_sha256(frame: pd.DataFrame) -> str:
    """Hash a stable CSV representation for reproducibility checks."""
    payload = frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_phase2_artifacts(
    cleaned: pd.DataFrame,
    cleaning_summary: dict[str, object],
    feature_config: dict[str, object],
    split_config: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build local artifacts and a non-row-level tracked summary."""
    features, metadata = build_feature_set_a(cleaned)
    assignments, split_results = temporal_splits.build_temporal_splits(metadata, split_config)
    repeated_features, repeated_metadata = build_feature_set_a(cleaned)
    repeated_assignments, repeated_split_results = temporal_splits.build_temporal_splits(
        repeated_metadata, split_config
    )
    repeated_generation_identical = (
        frame_sha256(features) == frame_sha256(repeated_features)
        and frame_sha256(metadata) == frame_sha256(repeated_metadata)
        and frame_sha256(assignments) == frame_sha256(repeated_assignments)
        and split_results == repeated_split_results
    )
    if not repeated_generation_identical:
        raise ValueError("Repeated Phase 2 generation produced different analytical results")
    building = _boolean_column(cleaned, "ForecastingBuildingEvent")
    valid_issuance = building & _boolean_column(cleaned, "ValidIssuance")
    summary: dict[str, object] = {
        "snapshot": cleaning_summary["snapshot"],
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyyaml": yaml.__version__,
        },
        "feature_configuration": {
            "feature_set_a": list(feature_config["feature_sets"]["A"]["predictor_allowlist"]),
            "feature_set_a_count": len(FEATURE_SET_A),
            "feature_set_b_status": feature_config["feature_sets"]["B"]["status"],
            "feature_set_b": list(feature_config["feature_sets"]["B"]["predictor_allowlist"]),
            "prohibited_predictors": list(feature_config["prohibited_predictors"]),
            "weekday_numbering": feature_config["weekday_numbering"],
        },
        "regression_population": {
            "applications": len(metadata),
            "within_18_month_labels": int(metadata["RegressionLabelWithin18m"].sum()),
            "predictor_columns": features.shape[1],
        },
        "historical_workload_events": {
            "valid_building_applications": int(building.sum()),
            "applications_without_valid_issuance": int((building & ~valid_issuance).sum()),
            "valid_building_issuances": int(valid_issuance.sum()),
            "includes_pre_2020_applications": bool(
                pd.to_datetime(cleaned.loc[building, "AppliedDate"]).min() < audit.STUDY_START
            ),
            "continuous_calendar_and_zero_dates": True,
            "windows_exclude_prediction_date": True,
        },
        "feature_validation": {
            "exact_allowlist": tuple(features.columns) == FEATURE_SET_A,
            "all_integer_dtypes": bool(
                all(pd.api.types.is_integer_dtype(dtype) for dtype in features.dtypes)
            ),
            "all_nonnegative": bool(features.ge(0).all().all()),
            "same_date_workloads_identical": bool(
                pd.concat([metadata[["AppliedDate"]], features.iloc[:, 3:]], axis=1)
                .groupby("AppliedDate")
                .nunique()
                .le(1)
                .all()
                .all()
            ),
        },
        "temporal_splits": split_results,
        "reproducibility": {
            "repeated_generation_identical": repeated_generation_identical,
            "feature_matrix_sha256": frame_sha256(features),
            "metadata_sha256": frame_sha256(metadata),
            "split_assignments_sha256": frame_sha256(assignments),
        },
        "limitations": [
            "The current snapshot may contain historical revisions or backfills.",
            "Event-date filtering cannot prove perfect historical snapshot availability.",
            "Feature Set B fields remain unverified at prediction time.",
            "No historical backlog is reconstructed.",
        ],
    }
    return features, metadata, assignments, summary


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        frame.to_csv(target, index=False, lineterminator="\n", date_format="%Y-%m-%d")
    os.replace(temporary, path)


def _atomic_json(data: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        json.dump(data, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
    os.replace(temporary, path)


def write_outputs(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    summary: dict[str, object],
    output_dir: Path,
    summary_path: Path,
) -> dict[str, Path]:
    paths = {
        "features": output_dir / FEATURES_FILENAME,
        "metadata": output_dir / METADATA_FILENAME,
        "splits": output_dir / SPLITS_FILENAME,
    }
    _atomic_csv(features, paths["features"])
    _atomic_csv(metadata, paths["metadata"])
    _atomic_csv(assignments, paths["splits"])
    _atomic_json(summary, summary_path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=audit.CSV)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--phase0-summary", type=Path, default=DEFAULT_PHASE0_SUMMARY)
    parser.add_argument("--phase1-summary", type=Path, default=DEFAULT_PHASE1_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        feature_config = load_feature_config(args.feature_config)
        split_config = temporal_splits.load_split_config(args.split_config)
        raw, snapshot = audit.read_snapshot(args.csv)
        cleaned, cleaning_summary = cleaning.clean_frame(raw, snapshot)
        phase0_raw = cleaning.reconcile_phase0(cleaning_summary, args.phase0_summary)
        phase0, phase0_tolerance_only = normalize_phase0_reconciliation(phase0_raw)
        cleaning_summary["phase0_reconciliation"] = phase0
        if phase0["status"] != "MATCH":
            raise ValueError(f"Phase 0 reconciliation failed: {phase0['mismatches']}")
        phase1 = reconcile_phase1(cleaning_summary, args.phase1_summary)
        phase1["phase0_tolerance_only_differences"] = phase0_tolerance_only
        if phase1["status"] != "MATCH":
            raise ValueError(f"Phase 1 reconciliation failed: {phase1['mismatches']}")
        features, metadata, assignments, summary = build_phase2_artifacts(
            cleaned, cleaning_summary, feature_config, split_config
        )
        summary["phase1_reconciliation"] = phase1
        paths = write_outputs(
            features, metadata, assignments, summary, args.output_dir, args.summary_path
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, yaml.YAMLError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(
        f"Generated {len(features):,} Phase 2 rows with {len(features.columns)} predictors; "
        f"features: {paths['features']}; summary: {args.summary_path}"
    )


if __name__ == "__main__":
    main()
