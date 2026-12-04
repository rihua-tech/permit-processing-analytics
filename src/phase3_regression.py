"""Phase 3 regression development on the three approved temporal folds only."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src import phase2_features, temporal_splits

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/regression.yaml")
DEFAULT_FEATURE_CONFIG_PATH = Path("configs/features.yaml")
DEFAULT_SPLIT_CONFIG_PATH = Path("configs/temporal_splits.yaml")
DEFAULT_PHASE2_SUMMARY_PATH = Path("reports/phase2_feature_summary.json")
DEFAULT_FEATURES_PATH = Path("data/processed/phase2_feature_set_a.csv")
DEFAULT_METADATA_PATH = Path("data/processed/phase2_feature_metadata.csv")
DEFAULT_ASSIGNMENTS_PATH = Path("data/processed/phase2_temporal_split_assignments.csv")
DEFAULT_RAW_PATH = Path("data/raw/Building_Permits_20261202.csv")
DEFAULT_METRICS_PATH = Path("reports/phase3_development_metrics.json")
DEFAULT_SELECTION_PATH = Path("reports/phase3_model_selection.json")
DEFAULT_REPORT_PATH = Path("reports/phase3_regression_report.md")
DEFAULT_FIGURE_DIR = Path("reports/figures")
DEVELOPMENT_FIGURE_NAMES = (
    "phase3_mean_mae_by_candidate.png",
    "phase3_mae_across_development_folds.png",
    "phase3_raw_vs_log1p.png",
)

DEVELOPMENT_ROLES = {"development"}
APPROVED_FAMILIES = (
    "historical_median",
    "ridge",
    "random_forest",
    "xgboost",
)
REQUIRED_METADATA_COLUMNS = {
    "feature_row_index",
    "PermitNum",
    "AppliedDate",
    "IssuedDate",
    "RegressionLabelWithin18m",
    "DaysToIssuance",
    "PermitTypeDesc",
}


@dataclass(frozen=True)
class Candidate:
    """One predeclared model, target-scale, and hyperparameter combination."""

    candidate_id: str
    family: str
    target_scale: str
    configuration_id: str
    parameters: dict[str, Any]
    simplicity_rank: int
    configuration_order: int


def sha256_file(path: Path) -> str:
    """Return a lowercase SHA-256 digest without loading the file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_regression_config(
    path: Path = DEFAULT_CONFIG_PATH,
    feature_config_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
) -> dict[str, Any]:
    """Load the frozen development search space and validate its boundaries."""
    config = _read_yaml(path)
    feature_config = phase2_features.load_feature_config(feature_config_path)
    allowlist = tuple(config.get("predictors", {}).get("allowlist", []))
    if allowlist != phase2_features.FEATURE_SET_A:
        raise ValueError("Regression predictors must equal the exact Feature Set A allowlist")
    if allowlist != tuple(feature_config["feature_sets"]["A"]["predictor_allowlist"]):
        raise ValueError("Regression and Feature Set A configurations disagree")

    categorical = tuple(config["predictors"].get("categorical_for_ridge", []))
    numeric = tuple(config["predictors"].get("numeric_for_ridge", []))
    if categorical != phase2_features.FEATURE_SET_A[:3]:
        raise ValueError("Ridge categorical predictors must be month, weekday, and quarter")
    if numeric != phase2_features.FEATURE_SET_A[3:]:
        raise ValueError("Ridge numeric predictors must be the five workload features")
    if set(categorical).intersection(numeric) or set(categorical + numeric) != set(allowlist):
        raise ValueError("Ridge preprocessing columns must partition Feature Set A")

    models = config.get("models")
    if not isinstance(models, list) or tuple(model.get("family") for model in models) != (
        APPROVED_FAMILIES
    ):
        raise ValueError("Regression config must contain only the four approved model families")
    if config.get("target", {}).get("column") != "DaysToIssuance":
        raise ValueError("The only approved regression target is DaysToIssuance")
    if config.get("protected_final_test") != "Not authorized; development folds only":
        raise ValueError("Regression config must keep the protected final test unauthorized")
    build_candidates(config)
    return config


def build_candidates(config: dict[str, Any]) -> list[Candidate]:
    """Expand the declared, limited candidate grid in deterministic order."""
    candidates: list[Candidate] = []
    for model in config["models"]:
        family = model["family"]
        scales = model.get("target_scales", [])
        if family == "historical_median" and scales != ["raw"]:
            raise ValueError("Historical Median must have only its raw-day implementation")
        if family != "historical_median" and scales != ["raw", "log1p"]:
            raise ValueError(f"{family} must compare raw and log1p target scales")
        configurations = model.get("configurations", [])
        if not 1 <= len(configurations) <= 2:
            raise ValueError(f"{family} must have one or two configurations")
        for configuration_order, option in enumerate(configurations):
            for scale in scales:
                candidate_id = f"{family}__{option['id']}__{scale}"
                candidates.append(
                    Candidate(
                        candidate_id=candidate_id,
                        family=family,
                        target_scale=scale,
                        configuration_id=option["id"],
                        parameters=dict(option.get("parameters", {})),
                        simplicity_rank=int(model["simplicity_rank"]),
                        configuration_order=configuration_order,
                    )
                )
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate identifiers must be unique")
    return candidates


def _expected_artifact_hashes(summary: dict[str, Any]) -> dict[str, str]:
    reproducibility = summary["reproducibility"]
    return {
        "features": reproducibility["feature_matrix_sha256"],
        "metadata": reproducibility["metadata_sha256"],
        "assignments": reproducibility["split_assignments_sha256"],
    }


def verify_input_fingerprints(
    phase2_summary_path: Path,
    features_path: Path,
    metadata_path: Path,
    assignments_path: Path,
    raw_path: Path,
) -> dict[str, Any]:
    """Verify all approved Phase 2 inputs and the original snapshot fingerprint."""
    summary = json.loads(phase2_summary_path.read_text(encoding="utf-8"))
    paths = {
        "features": features_path,
        "metadata": metadata_path,
        "assignments": assignments_path,
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    expected = _expected_artifact_hashes(summary)
    mismatches = {
        name: {"actual": actual[name], "expected": expected[name]}
        for name in actual
        if actual[name] != expected[name]
    }
    if mismatches:
        raise ValueError(f"Phase 2 artifact fingerprint mismatch: {mismatches}")

    raw_size = raw_path.stat().st_size
    raw_hash = sha256_file(raw_path)
    expected_snapshot = summary["snapshot"]
    if raw_size != int(expected_snapshot["bytes"]) or raw_hash != expected_snapshot["sha256"]:
        raise ValueError("Original CSV fingerprint does not match the approved snapshot")
    return {
        "phase2_summary_sha256": sha256_file(phase2_summary_path),
        "features_sha256": actual["features"],
        "metadata_sha256": actual["metadata"],
        "assignments_sha256": actual["assignments"],
        "raw_csv_bytes": raw_size,
        "raw_csv_sha256": raw_hash,
    }


def _normalize_boolean_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    normalized_frame = frame.copy()
    for column in columns:
        values = normalized_frame[column]
        if values.dtype == bool:
            continue
        normalized = values.astype("string").str.lower()
        if not normalized.isin(["true", "false"]).all():
            raise ValueError(f"{column} must contain only booleans")
        normalized_frame[column] = normalized.eq("true")
    return normalized_frame


def read_and_validate_artifacts(
    features_path: Path,
    metadata_path: Path,
    assignments_path: Path,
    predictor_allowlist: tuple[str, ...] = phase2_features.FEATURE_SET_A,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read aligned Phase 2 artifacts and enforce the approved row-index contract."""
    features = pd.read_csv(features_path)
    metadata = temporal_splits.read_metadata(metadata_path)
    assignments = pd.read_csv(assignments_path)
    boolean_columns = [column for column in assignments if column != "feature_row_index"]
    assignments = _normalize_boolean_columns(assignments, boolean_columns)

    if tuple(features.columns) != predictor_allowlist:
        raise ValueError("Feature artifact does not contain the exact predictor allowlist")
    missing_metadata = REQUIRED_METADATA_COLUMNS.difference(metadata.columns)
    if missing_metadata:
        raise ValueError(f"Metadata is missing columns: {sorted(missing_metadata)}")
    if not (len(features) == len(metadata) == len(assignments)):
        raise ValueError("Feature, metadata, and split artifact row counts differ")
    if metadata["PermitNum"].isna().any() or metadata["PermitNum"].str.strip().eq("").any():
        raise ValueError("PermitNum must be nonblank")
    if metadata["PermitNum"].duplicated().any():
        raise ValueError("Duplicate PermitNum values are not allowed")

    expected_index = pd.Series(np.arange(len(metadata), dtype="int64"))
    metadata_index = pd.to_numeric(metadata["feature_row_index"], errors="raise").astype("int64")
    assignment_index = pd.to_numeric(assignments["feature_row_index"], errors="raise").astype(
        "int64"
    )
    if metadata_index.duplicated().any() or assignment_index.duplicated().any():
        raise ValueError("Duplicate feature_row_index values are not allowed")
    if not metadata_index.reset_index(drop=True).equals(expected_index):
        raise ValueError("Metadata rows are reordered or missing")
    if not assignment_index.reset_index(drop=True).equals(metadata_index.reset_index(drop=True)):
        raise ValueError("Split assignments are reordered or misaligned")
    if features.isna().any().any() or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Predictor matrix must be complete and finite")
    if (features < 0).any().any():
        raise ValueError("Feature Set A values must be nonnegative")
    return features, metadata, assignments


def development_folds(split_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return only approved development folds; never return the protected fold."""
    folds = [
        fold for fold in split_config["regression"]["folds"] if fold["role"] in DEVELOPMENT_ROLES
    ]
    if [fold["name"] for fold in folds] != ["2022_h1", "2022_h2", "2023_h1"]:
        raise ValueError("Expected exactly the three approved development folds")
    return folds


def development_fold_masks(
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: dict[str, Any],
) -> dict[str, pd.Series]:
    """Validate and return one development fold without touching protected-fold columns."""
    if fold.get("role") != "development":
        raise ValueError("Only development folds may be materialized in Phase 3 development")
    names = {
        role: f"{fold['name']}__{role}"
        for role in (
            "training_application",
            "training_label",
            "evaluation_application",
            "evaluation_label",
        )
    }
    missing = set(names.values()).difference(assignments.columns)
    if missing:
        raise ValueError(f"Missing split-assignment columns: {sorted(missing)}")
    masks = {role: assignments[column].astype(bool) for role, column in names.items()}
    if (masks["training_application"] & masks["evaluation_application"]).any():
        raise ValueError(f"Training/evaluation overlap in fold {fold['name']}")
    if (masks["training_label"] & ~masks["training_application"]).any():
        raise ValueError("Training labels must be a subset of training applications")
    if (masks["evaluation_label"] & ~masks["evaluation_application"]).any():
        raise ValueError("Evaluation labels must be a subset of evaluation applications")

    expected = {key: int(value) for key, value in fold["expected_counts"].items()}
    counts = {
        "training_applications": int(masks["training_application"].sum()),
        "training_labels": int(masks["training_label"].sum()),
        "evaluation_applications": int(masks["evaluation_application"].sum()),
        "evaluation_labels": int(masks["evaluation_label"].sum()),
    }
    if counts != expected:
        raise ValueError(
            f"Development split reconciliation failed for {fold['name']}: "
            f"computed={counts}, expected={expected}"
        )

    applied = pd.to_datetime(metadata["AppliedDate"], errors="raise")
    issued = pd.to_datetime(metadata["IssuedDate"], errors="coerce")
    origin = pd.Timestamp(fold["prediction_origin"])
    anniversary = temporal_splits.maturity_date(applied)
    if not anniversary.loc[masks["training_application"]].lt(origin).all():
        raise ValueError("Training eligibility must use the strict 18-calendar-month rule")
    training_labels = masks["training_label"]
    if (
        issued.loc[training_labels].isna().any()
        or not issued.loc[training_labels].lt(origin).all()
        or not issued.loc[training_labels].le(anniversary.loc[training_labels]).all()
    ):
        raise ValueError("Training labels are unavailable or invalid at the fold origin")
    evaluation_dates = applied.loc[masks["evaluation_application"]]
    if not evaluation_dates.between(
        pd.Timestamp(fold["evaluation_start"]),
        pd.Timestamp(fold["evaluation_end_inclusive"]),
        inclusive="both",
    ).all():
        raise ValueError("Evaluation applications fall outside the approved window")
    return masks


def make_estimator(candidate: Candidate, config: dict[str, Any]) -> Any:
    """Construct one deterministic estimator with fold-local preprocessing."""
    seed = int(config["random_seed"])
    if candidate.family == "ridge":
        categorical = config["predictors"]["categorical_for_ridge"]
        numeric = config["predictors"]["numeric_for_ridge"]
        preprocessing = ColumnTransformer(
            [
                (
                    "calendar",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    categorical,
                ),
                ("workload", StandardScaler(), numeric),
            ],
            remainder="drop",
        )
        return Pipeline(
            [
                ("preprocessing", preprocessing),
                ("regressor", Ridge(**candidate.parameters)),
            ]
        )
    if candidate.family == "random_forest":
        return RandomForestRegressor(random_state=seed, **candidate.parameters)
    if candidate.family == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            verbosity=0,
            **candidate.parameters,
        )
    raise ValueError(f"No estimator is used for family {candidate.family}")


def transform_target(values: np.ndarray, target_scale: str) -> np.ndarray:
    """Apply the declared target transform while preserving zero-day values."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Regression targets must be finite and nonnegative")
    if target_scale == "raw":
        return values
    if target_scale == "log1p":
        return np.log1p(values)
    raise ValueError(f"Unknown target scale: {target_scale}")


def postprocess_predictions(values: np.ndarray, target_scale: str) -> np.ndarray:
    """Return finite, unrounded, nonnegative predictions in calendar days."""
    predictions = np.asarray(values, dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("Model produced nonfinite predictions")
    if target_scale == "log1p":
        predictions = np.expm1(predictions)
    elif target_scale != "raw":
        raise ValueError(f"Unknown target scale: {target_scale}")
    if not np.isfinite(predictions).all():
        raise ValueError("Inverse target transform produced nonfinite predictions")
    return np.clip(predictions, 0.0, None)


def fit_predict_candidate(
    candidate: Candidate,
    config: dict[str, Any],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_evaluation: pd.DataFrame,
) -> tuple[Any, np.ndarray]:
    """Fit one candidate on one training fold and predict its evaluation labels."""
    transformed_target = transform_target(y_train, candidate.target_scale)
    if candidate.family == "historical_median":
        median = float(np.median(transformed_target))
        raw_predictions = np.full(len(x_evaluation), median, dtype=float)
        return {"training_median": median}, postprocess_predictions(
            raw_predictions, candidate.target_scale
        )
    estimator = make_estimator(candidate, config)
    estimator.fit(x_train, transformed_target)
    raw_predictions = estimator.predict(x_evaluation)
    return estimator, postprocess_predictions(raw_predictions, candidate.target_scale)


def regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline_mae: float | None = None,
) -> dict[str, float | None]:
    """Calculate all approved metrics on the original calendar-day scale."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("Actual and predicted values must be aligned one-dimensional arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite actuals and predictions")
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = None
    if actual.size >= 2 and not np.all(actual == actual[0]):
        score = float(r2_score(actual, predicted, force_finite=False))
        if np.isfinite(score):
            r2 = score
    improvement = None
    if baseline_mae is not None:
        improvement = relative_mae_improvement(baseline_mae, mae)
    return {
        "mae_days": mae,
        "rmse_days": rmse,
        "r2": r2,
        "baseline_relative_mae_improvement_percent": improvement,
    }


def relative_mae_improvement(baseline_mae: float, candidate_mae: float) -> float | None:
    if baseline_mae == 0:
        return 0.0 if candidate_mae == 0 else None
    return float(100.0 * (baseline_mae - candidate_mae) / baseline_mae)


def _fold_arrays(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    masks: dict[str, pd.Series],
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    train = masks["training_label"]
    evaluation = masks["evaluation_label"]
    x_train = features.loc[train].reset_index(drop=True)
    x_evaluation = features.loc[evaluation].reset_index(drop=True)
    y_train = pd.to_numeric(metadata.loc[train, "DaysToIssuance"], errors="raise").to_numpy(
        dtype=float
    )
    y_evaluation = pd.to_numeric(
        metadata.loc[evaluation, "DaysToIssuance"], errors="raise"
    ).to_numpy(dtype=float)
    transform_target(y_train, "raw")
    transform_target(y_evaluation, "raw")
    return x_train, y_train, x_evaluation, y_evaluation


def evaluate_development(
    config: dict[str, Any],
    split_config: dict[str, Any],
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate every predeclared candidate on the same three development folds."""
    candidates = build_candidates(config)
    fold_results: list[dict[str, Any]] = []
    for fold in development_folds(split_config):
        masks = development_fold_masks(metadata, assignments, fold)
        x_train, y_train, x_evaluation, y_evaluation = _fold_arrays(features, metadata, masks)
        candidate_results = []
        for candidate in candidates:
            _, predictions = fit_predict_candidate(
                candidate, config, x_train, y_train, x_evaluation
            )
            metrics = regression_metrics(y_evaluation, predictions)
            candidate_results.append({**asdict(candidate), **metrics})
        baseline_mae = next(
            result["mae_days"]
            for result in candidate_results
            if result["family"] == "historical_median"
        )
        for result in candidate_results:
            result["baseline_relative_mae_improvement_percent"] = relative_mae_improvement(
                baseline_mae, result["mae_days"]
            )
        fold_results.append(
            {
                "name": fold["name"],
                "prediction_origin": str(fold["prediction_origin"]),
                "evaluation_start": str(fold["evaluation_start"]),
                "evaluation_end_inclusive": str(fold["evaluation_end_inclusive"]),
                "counts": {
                    "training_applications": int(masks["training_application"].sum()),
                    "training_labels": int(masks["training_label"].sum()),
                    "evaluation_applications": int(masks["evaluation_application"].sum()),
                    "evaluation_labels": int(masks["evaluation_label"].sum()),
                },
                "candidates": candidate_results,
            }
        )
    aggregates = aggregate_candidates(candidates, fold_results)
    return fold_results, aggregates


def aggregate_candidates(
    candidates: list[Candidate], fold_results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Aggregate candidate performance with arithmetic means and fold stability."""
    aggregates = []
    for candidate in candidates:
        rows = [
            next(row for row in fold["candidates"] if row["candidate_id"] == candidate.candidate_id)
            for fold in fold_results
        ]
        maes = np.asarray([row["mae_days"] for row in rows], dtype=float)
        aggregates.append(
            {
                **asdict(candidate),
                "fold_metrics": [
                    {
                        "fold": fold["name"],
                        "mae_days": row["mae_days"],
                        "rmse_days": row["rmse_days"],
                        "r2": row["r2"],
                        "baseline_relative_mae_improvement_percent": row[
                            "baseline_relative_mae_improvement_percent"
                        ],
                    }
                    for fold, row in zip(fold_results, rows, strict=True)
                ],
                "mean_mae_days": float(maes.mean()),
                "mae_population_std_days": float(maes.std(ddof=0)),
                "mae_range_days": float(maes.max() - maes.min()),
                "mean_rmse_days": float(np.mean([row["rmse_days"] for row in rows])),
                "mean_r2": _mean_when_defined(row["r2"] for row in rows),
                "mean_baseline_relative_mae_improvement_percent": _mean_when_defined(
                    row["baseline_relative_mae_improvement_percent"] for row in rows
                ),
            }
        )
    return aggregates


def _mean_when_defined(values: Iterable[float | None]) -> float | None:
    scores = list(values)
    return None if None in scores else float(np.mean(scores))


def select_candidate(aggregates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select lowest mean MAE with the frozen deterministic exact-tie rule."""
    if not aggregates:
        raise ValueError("At least one aggregate candidate is required")
    scale_rank = {"raw": 0, "log1p": 1}
    return min(
        aggregates,
        key=lambda row: (
            row["mean_mae_days"],
            row["simplicity_rank"],
            scale_rank[row["target_scale"]],
            row["configuration_order"],
        ),
    )


def dependency_versions() -> dict[str, str]:
    """Record the interpreter and material runtime package versions."""
    packages = ["numpy", "pandas", "matplotlib", "scikit-learn", "xgboost", "PyYAML"]
    return {
        "python": platform.python_version(),
        **{package: importlib.metadata.version(package) for package in packages},
    }


def build_outputs(
    config: dict[str, Any],
    config_path: Path,
    fingerprints: dict[str, Any],
    fold_results: list[dict[str, Any]],
    aggregates: list[dict[str, Any]],
    *,
    feature_config_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
    split_config_path: Path = DEFAULT_SPLIT_CONFIG_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build tracked development metrics and the frozen pending-review specification."""
    selected = select_candidate(aggregates)
    candidate = next(
        item for item in build_candidates(config) if item.candidate_id == selected["candidate_id"]
    )
    common = {
        "schema_version": 1,
        "phase": "Phase 3 regression development",
        "generated_on": date.today().isoformat(),
        "protected_final_test_accessed": False,
        "predictor_allowlist": list(phase2_features.FEATURE_SET_A),
        "target": {
            "column": "DaysToIssuance",
            "definition": "Valid issuance within the inclusive 18-calendar-month anniversary",
            "metric_scale": "calendar days",
        },
        "configuration_sha256": sha256_file(config_path),
        "approved_input_artifact_fingerprints": fingerprints,
        "dependency_versions": dependency_versions(),
    }
    metrics = {
        **common,
        "development_folds": fold_results,
        "candidate_aggregates": aggregates,
        "selection_rule": config["selection"],
        "selected_candidate_id": selected["candidate_id"],
    }
    selection = {
        **common,
        "approved_input_artifact_fingerprints": {
            **fingerprints,
            "feature_configuration_sha256": sha256_file(feature_config_path),
            "split_configuration_sha256": sha256_file(split_config_path),
        },
        "review_status": "pending final-test authorization review",
        "selected": {
            **candidate_specification(candidate, config),
            "development_fold_metrics": selected["fold_metrics"],
            "mean_development_mae_days": selected["mean_mae_days"],
            "mae_population_std_days": selected["mae_population_std_days"],
            "mae_range_days": selected["mae_range_days"],
            "mean_fold_level_relative_mae_improvement_percent": selected[
                "mean_baseline_relative_mae_improvement_percent"
            ],
        },
        "selection_rationale": (
            "Lowest arithmetic mean MAE across the three approved development folds; "
            "exact ties use the frozen simplicity, target-scale, and configuration order."
        ),
        "all_candidate_mean_mae_days": {
            row["candidate_id"]: row["mean_mae_days"] for row in aggregates
        },
    }
    return metrics, selection


def candidate_specification(candidate: Candidate, config: dict[str, Any]) -> dict[str, Any]:
    """Describe the exact candidate used for fitting and prediction."""
    if candidate.family == "historical_median":
        preprocessing = {
            "type": "none",
            "fit_scope": "global median of qualifying training-fold labels only",
        }
    elif candidate.family == "ridge":
        preprocessing = config["preprocessing"]["ridge"]
    else:
        preprocessing = config["preprocessing"]["tree_models"]
    return {
        "candidate_id": candidate.candidate_id,
        "model_family": candidate.family,
        "configuration_id": candidate.configuration_id,
        "hyperparameters": candidate.parameters,
        "target_scale": candidate.target_scale,
        "random_seed": config["random_seed"],
        "predictor_allowlist": config["predictors"]["allowlist"],
        "preprocessing": preprocessing,
        "prediction_postprocessing": config["prediction_postprocessing"],
    }


def _atomic_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        json.dump(data, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
    os.replace(temporary, path)


def plot_mean_mae(aggregates: list[dict[str, Any]], path: Path) -> None:
    """Plot mean development-fold MAE for every declared candidate."""
    ordered = sorted(aggregates, key=lambda row: row["mean_mae_days"])
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        [row["candidate_id"] for row in ordered],
        [row["mean_mae_days"] for row in ordered],
        color="#3977a8",
    )
    axis.invert_yaxis()
    axis.set_xlabel("Mean development-fold MAE (calendar days)")
    axis.set_title("Phase 3 development candidate comparison")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_fold_mae(aggregates: list[dict[str, Any]], path: Path) -> None:
    """Plot temporal-fold MAE for the baseline and each family's best candidate."""
    chosen = []
    for family in APPROVED_FAMILIES:
        family_rows = [row for row in aggregates if row["family"] == family]
        chosen.append(min(family_rows, key=lambda row: row["mean_mae_days"]))
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for row in chosen:
        axis.plot(
            [metric["fold"] for metric in row["fold_metrics"]],
            [metric["mae_days"] for metric in row["fold_metrics"]],
            marker="o",
            linewidth=2,
            label=row["candidate_id"],
        )
    axis.set_ylabel("MAE (calendar days)")
    axis.set_title("Best candidate per family across temporal folds")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_target_scale_comparison(aggregates: list[dict[str, Any]], path: Path) -> None:
    """Compare each ML family's best raw and log1p development MAE."""
    families = ["ridge", "random_forest", "xgboost"]
    scales = ["raw", "log1p"]
    values = {
        scale: [
            min(
                row["mean_mae_days"]
                for row in aggregates
                if row["family"] == family and row["target_scale"] == scale
            )
            for family in families
        ]
        for scale in scales
    }
    positions = np.arange(len(families))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(positions - width / 2, values["raw"], width, label="raw")
    axis.bar(positions + width / 2, values["log1p"], width, label="log1p")
    axis.set_xticks(positions, families)
    axis.set_ylabel("Best mean development-fold MAE (calendar days)")
    axis.set_title("Raw versus log1p target scale")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_figures(aggregates: list[dict[str, Any]], figure_dir: Path) -> list[Path]:
    """Generate the three approved development-only figures."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = [figure_dir / name for name in DEVELOPMENT_FIGURE_NAMES]
    plot_mean_mae(aggregates, paths[0])
    plot_fold_mae(aggregates, paths[1])
    plot_target_scale_comparison(aggregates, paths[2])
    return paths


def _markdown_number(value: float | None, suffix: str = "") -> str:
    return "N/A" if value is None else f"{value:.3f}{suffix}"


def render_report(metrics: dict[str, Any], selection: dict[str, Any]) -> str:
    """Render a concise development findings report from tracked JSON results."""
    selected = selection["selected"]
    ranked = sorted(metrics["candidate_aggregates"], key=lambda row: row["mean_mae_days"])
    runner_up = ranked[1]
    baseline = next(row for row in ranked if row["family"] == "historical_median")
    best_ml = next(row for row in ranked if row["family"] != "historical_median")
    margin = runner_up["mean_mae_days"] - selected["mean_development_mae_days"]
    rows = []
    for candidate in ranked:
        fold_maes = [_markdown_number(row["mae_days"]) for row in candidate["fold_metrics"]]
        between_means = relative_mae_improvement(
            baseline["mean_mae_days"], candidate["mean_mae_days"]
        )
        rows.append(
            "| "
            + " | ".join(
                [
                    candidate["candidate_id"],
                    *fold_maes,
                    _markdown_number(candidate["mean_mae_days"]),
                    _markdown_number(candidate["mae_population_std_days"]),
                    _markdown_number(candidate["mean_baseline_relative_mae_improvement_percent"]),
                    _markdown_number(between_means),
                    _markdown_number(candidate["mean_rmse_days"]),
                    _markdown_number(candidate["mean_r2"]),
                ]
            )
            + " |"
        )
    selected_rows = []
    for fold in selected["development_fold_metrics"]:
        selected_rows.append(
            f"| {fold['fold']} | {_markdown_number(fold['mae_days'])} | "
            f"{_markdown_number(fold['rmse_days'])} | {_markdown_number(fold['r2'])} | "
            f"{_markdown_number(fold['baseline_relative_mae_improvement_percent'], '%')} |"
        )
    detail_rows = []
    for candidate in ranked:
        for fold in candidate["fold_metrics"]:
            detail_rows.append(
                f"| {candidate['candidate_id']} | {fold['fold']} | "
                f"{_markdown_number(fold['mae_days'])} | "
                f"{_markdown_number(fold['rmse_days'])} | "
                f"{_markdown_number(fold['r2'])} | "
                f"{_markdown_number(fold['baseline_relative_mae_improvement_percent'], '%')} |"
            )
    best_by_scale = {}
    for scale in ("raw", "log1p"):
        rows_for_scale = [
            row
            for row in metrics["candidate_aggregates"]
            if row["target_scale"] == scale and row["family"] != "historical_median"
        ]
        best_by_scale[scale] = min(rows_for_scale, key=lambda row: row["mean_mae_days"])
    scale_winner = min(best_by_scale, key=lambda scale: best_by_scale[scale]["mean_mae_days"])
    return f"""# Phase 3 Regression Development Report

## Review status

**Phase 3 Step A.** The independent review approved Historical Median as the development selection.
The protected 2025 final test requires separate authorization.

## Scope and target

The business question is: at the date SDCI accepts a complete Building application, how many
calendar days will elapse before issuance, conditional on a valid issuance within 18 calendar
months? The ML candidates use the eight approved Feature Set A predictors. Historical Median
uses only qualifying training labels. Permit category is reserved for evaluation grouping.

## Development comparison

| Candidate | 2022 H1 MAE | 2022 H2 MAE | 2023 H1 MAE | Mean MAE | MAE population standard deviation | Mean fold-level relative MAE improvement (%) | Relative improvement between mean MAEs (%) | Mean RMSE | Mean R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The selected candidate is `{selected["candidate_id"]}` with mean development MAE
**{selected["mean_development_mae_days"]:.3f} days** and a
{margin:.3f}-day lead over runner-up `{runner_up["candidate_id"]}`. Its fold MAE population
standard deviation is {selected["mae_population_std_days"]:.3f} days.

For the best ML candidate, the **mean fold-level relative MAE improvement** was
{_markdown_number(best_ml["mean_baseline_relative_mae_improvement_percent"], "%")}. This averages
the percentage improvement against each fold's baseline. The **relative improvement between mean
MAEs** was {_markdown_number(relative_mae_improvement(baseline["mean_mae_days"], best_ml["mean_mae_days"]), "%")}.
This compares the two arithmetic mean MAEs using the mean baseline MAE as the denominator.

## Selected-candidate fold metrics

| Fold | MAE (days) | RMSE (days) | R² | Improvement vs. fold baseline |
|---|---:|---:|---:|---:|
{chr(10).join(selected_rows)}

Among ML candidates, **{scale_winner}** produced the lower best mean MAE at
{best_by_scale[scale_winner]["mean_mae_days"]:.3f} days versus
{best_by_scale["log1p" if scale_winner == "raw" else "raw"]["mean_mae_days"]:.3f} days for the
other target scale.

Historical Median predicts a constant within each fold, so conventional feature importance is
inapplicable. Any optional ML feature importance would be diagnostic analysis of a non-selected
model. All ML candidates underperformed Historical Median on mean development MAE. Every
raw-scale ML candidate had lower mean RMSE and higher mean R² than both its matched log-scale
candidate and Historical Median. Weak feature signal and differences between training losses and
the MAE selection metric are plausible explanations for the MAE ranking. The comparisons do not
establish a cause.

## Full candidate fold metrics

| Candidate | Fold | MAE (days) | RMSE (days) | R² | Improvement vs. fold baseline |
|---|---|---:|---:|---:|---:|
{chr(10).join(detail_rows)}

## Leakage prevention and reproducibility

- Training eligibility uses `AppliedDate + 18 calendar months < T`; valid issuance on the
  anniversary remains an inclusive label.
- Every training issuance precedes its prediction origin, and training and evaluation masks do
  not overlap.
- Ridge encoding and scaling are fitted inside each training-fold pipeline. Tree models use the
  approved integer predictors without scaling.
- All candidates use identical fold labels. Metrics are calculated on unrounded calendar-day
  predictions after finite-value validation and clipping only at zero.
- Phase 2 artifacts and the original snapshot matched their approved SHA-256 fingerprints.
- The approved metadata may contain protected outcomes. The development workflow excludes those
  outcomes from training and evaluation arrays and metrics.
- The three development folds contain 2,510/2,740, 5,132/2,525, and 8,026/2,356
  training/evaluation labels respectively.

## Limitations and next gate

The regression estimates duration conditional on issuance within 18 calendar months. The
snapshot may include historical revisions, and elapsed issuance time can include time spent
awaiting applicant action. The candidate configuration and hashes are available. Version-control
evidence cannot independently establish that the configuration predates every development
evaluation.

Future final-test authorization must reference the exact SHA-256 hashes of the regenerated
selection specification and regression configuration. Reports display undefined category R² as N/A,
with JSON null in the results. Category label counts, coverage, MAE, and RMSE remain available
where defined.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For reproduction, set all four output options to unused paths in a separate directory.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG_PATH)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG_PATH)
    parser.add_argument("--phase2-summary", type=Path, default=DEFAULT_PHASE2_SUMMARY_PATH)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--raw-csv", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--selection-output", type=Path, default=DEFAULT_SELECTION_PATH)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    return parser


def development_output_paths(args: argparse.Namespace) -> tuple[Path, ...]:
    """Check every destination before reading inputs or fitting development models."""
    requested = (
        args.metrics_output,
        args.selection_output,
        args.report_output,
        *(args.figure_dir / name for name in DEVELOPMENT_FIGURE_NAMES),
    )
    for path in requested:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Development output already exists: {path}")

    paths = tuple(path.resolve() for path in requested)
    reserved = {
        (root / directory).resolve()
        for root in (Path.cwd(), Path(__file__).resolve().parents[1])
        for directory in (DEFAULT_REPORT_PATH.parent, DEFAULT_FIGURE_DIR, Path("local"))
    }
    if len(set(paths)) != len(paths):
        raise ValueError("Development output paths must be distinct")
    for path in paths:
        if path in reserved or path.parent in reserved:
            raise ValueError(f"Development output uses an official artifact directory: {path}")
        for parent in path.parents:
            if parent in paths or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Development output directory conflicts with a file: {parent}")
    return paths


def publish_development_outputs(sources: list[Path], destinations: tuple[Path, ...]) -> None:
    """Reserve every destination exclusively before copying any staged output."""
    created = []
    try:
        with ExitStack() as opened:
            targets = []
            for path in destinations:
                path.parent.mkdir(parents=True, exist_ok=True)
                targets.append(opened.enter_context(path.open("xb")))
                created.append(path)
            for source, target in zip(sources, targets, strict=True):
                with source.open("rb") as staged:
                    shutil.copyfileobj(staged, target)
    except OSError:
        for path in created:
            path.unlink()
        raise


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        destinations = development_output_paths(args)
        config = load_regression_config(args.config, args.feature_config)
        split_config = temporal_splits.load_split_config(args.split_config)
        fingerprints = verify_input_fingerprints(
            args.phase2_summary,
            args.features,
            args.metadata,
            args.assignments,
            args.raw_csv,
        )
        features, metadata, assignments = read_and_validate_artifacts(
            args.features,
            args.metadata,
            args.assignments,
            tuple(config["predictors"]["allowlist"]),
        )
        fold_results, aggregates = evaluate_development(
            config, split_config, features, metadata, assignments
        )
        metrics, selection = build_outputs(
            config,
            args.config,
            fingerprints,
            fold_results,
            aggregates,
            feature_config_path=args.feature_config,
            split_config_path=args.split_config,
        )
        with tempfile.TemporaryDirectory() as staging_dir:
            staging = Path(staging_dir)
            metrics_path = staging / "metrics.json"
            selection_path = staging / "selection.json"
            report_path = staging / "report.md"
            _atomic_json(metrics, metrics_path)
            _atomic_json(selection, selection_path)
            figures = write_figures(aggregates, staging)
            report_path.write_text(
                render_report(metrics, selection), encoding="utf-8", newline="\n"
            )
            publish_development_outputs(
                [metrics_path, selection_path, report_path, *figures], destinations
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, yaml.YAMLError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(
        f"Evaluated {len(aggregates)} candidates on {len(fold_results)} development folds; "
        f"selected {selection['selected']['candidate_id']}; figures={len(figures)}; "
        "protected final test accessed: false"
    )


if __name__ == "__main__":
    main()
