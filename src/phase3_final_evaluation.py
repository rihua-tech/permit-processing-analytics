"""Guarded Phase 3 final-test evaluation entry point; do not run without approval."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src import phase3_regression as regression
from src import temporal_splits

DEFAULT_AUTHORIZATION_PATH = Path("local/phase3_final_test_authorization.json")
DEFAULT_OUTPUT_PATH = Path("reports/phase3_final_test_metrics.json")
DEFAULT_PREDICTIONS_PATH = Path("local/phase3_final_test_predictions.csv")
AUTHORIZATION_SCOPE = "phase3_protected_final_test"


def validate_final_authorization(
    authorization_path: Path,
    model_selection_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Require a separate approval bound to the exact frozen selection and config."""
    if not authorization_path.exists():
        raise PermissionError(
            "Protected final-test authorization is missing; development review is required"
        )
    authorization_bytes = authorization_path.read_bytes()
    authorization = json.loads(authorization_bytes)
    selection_bytes = model_selection_path.read_bytes()
    selection_hash = hashlib.sha256(selection_bytes).hexdigest()
    config_hash = regression.sha256_file(config_path)
    checks = {
        "authorized": authorization.get("authorized") is True,
        "scope": authorization.get("authorization_scope") == AUTHORIZATION_SCOPE,
        "selection": authorization.get("model_selection_sha256") == selection_hash,
        "configuration": authorization.get("configuration_sha256") == config_hash,
        "reviewer": isinstance(authorization.get("approved_by"), str)
        and bool(authorization["approved_by"].strip()),
        "date": isinstance(authorization.get("approved_on"), str)
        and bool(authorization["approved_on"].strip()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise PermissionError(
            "Protected final-test authorization is invalid or does not match the frozen "
            f"specification: {failed}"
        )
    selection = json.loads(selection_bytes)
    if selection.get("configuration_sha256") != config_hash:
        raise PermissionError("Frozen selection does not match the regression configuration")
    return {
        **selection,
        "model_selection_sha256": selection_hash,
        "authorization": {
            "approved_by": authorization["approved_by"],
            "approved_on": authorization["approved_on"],
            "approval_source": authorization.get("approval_source"),
            "record_sha256": hashlib.sha256(authorization_bytes).hexdigest(),
        },
    }


def selected_candidate(config: dict[str, Any], selection: dict[str, Any]) -> regression.Candidate:
    """Resolve the exact frozen candidate from the predeclared search space."""
    candidate_id = selection["selected"]["candidate_id"]
    matches = [
        candidate
        for candidate in regression.build_candidates(config)
        if candidate.candidate_id == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError("Frozen candidate is not present exactly once in regression config")
    candidate = matches[0]
    expected = regression.candidate_specification(candidate, config)
    for key, value in expected.items():
        actual = selection["selected"].get(key)
        if json.dumps(actual, sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Frozen candidate field {key} does not match the regression config")
    if selection.get("predictor_allowlist") != expected["predictor_allowlist"]:
        raise ValueError(
            "Frozen top-level predictor allowlist does not match the regression config"
        )
    return candidate


def verify_frozen_inputs(args: argparse.Namespace, selection: dict[str, Any]) -> dict[str, Any]:
    """Reconcile the Phase 2 registry and independently check the frozen fingerprints."""
    current = regression.verify_input_fingerprints(
        args.phase2_summary, args.features, args.metadata, args.assignments, args.raw_csv
    )
    current.update(
        feature_configuration_sha256=regression.sha256_file(args.feature_config),
        split_configuration_sha256=regression.sha256_file(args.split_config),
    )
    frozen = selection["approved_input_artifact_fingerprints"]
    mismatches = sorted(
        key
        for key in current.keys() | frozen.keys()
        if key not in current or key not in frozen or current[key] != frozen[key]
    )
    if mismatches:
        raise ValueError(f"Frozen input fingerprint mismatch: {', '.join(mismatches)}")
    return current


def protected_fold_masks(
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: dict[str, Any],
) -> dict[str, pd.Series]:
    """Materialize the protected fold only after the authorization guard passes."""
    if fold.get("role") != "protected_final_test":
        raise ValueError("Expected the protected final-test fold")
    computed = temporal_splits.fold_masks(metadata, fold)
    masks = {}
    for role, computed_mask in computed.items():
        column = f"{fold['name']}__{role}"
        if column not in assignments:
            raise ValueError(f"Missing protected split-assignment column: {column}")
        stored = assignments[column].astype(bool)
        if not stored.equals(computed_mask.reset_index(drop=True)):
            raise ValueError(f"Protected split assignment mismatch for {role}")
        masks[role] = stored
    expected = {key: int(value) for key, value in fold["expected_counts"].items()}
    counts = {
        "training_applications": int(masks["training_application"].sum()),
        "training_labels": int(masks["training_label"].sum()),
        "evaluation_applications": int(masks["evaluation_application"].sum()),
        "evaluation_labels": int(masks["evaluation_label"].sum()),
    }
    if counts != expected:
        raise ValueError(f"Protected fold count mismatch: {counts} != {expected}")
    return masks


def evaluate_authorized_final_test(
    config: dict[str, Any],
    split_config: dict[str, Any],
    selection: dict[str, Any],
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    expected_latest_application: str | None = None,
    predictions_path: Path | None = None,
) -> dict[str, Any]:
    """Fit the frozen model and baseline once, after external authorization."""
    candidate = selected_candidate(config, selection)
    final_folds = [
        fold
        for fold in split_config["regression"]["folds"]
        if fold["role"] == "protected_final_test"
    ]
    if len(final_folds) != 1:
        raise ValueError("Expected exactly one protected final-test fold")
    fold = final_folds[0]
    masks = protected_fold_masks(metadata, assignments, fold)
    latest = pd.to_datetime(metadata.loc[masks["training_application"], "AppliedDate"]).max()
    latest_application = latest.date().isoformat()
    if (
        expected_latest_application is not None
        and latest_application != expected_latest_application
    ):
        raise ValueError("Latest eligible training application differs from approved Phase 2 split")
    x_train, y_train, x_evaluation, y_evaluation = regression._fold_arrays(
        features, metadata, masks
    )
    baseline = next(
        item for item in regression.build_candidates(config) if item.family == "historical_median"
    )
    baseline_fit, baseline_predictions = regression.fit_predict_candidate(
        baseline, config, x_train, y_train, x_evaluation
    )
    baseline_metrics = regression.regression_metrics(y_evaluation, baseline_predictions)
    if candidate == baseline:
        selected_predictions = baseline_predictions
        selected_metrics = {**baseline_metrics, "baseline_relative_mae_improvement_percent": 0.0}
    else:
        _, selected_predictions = regression.fit_predict_candidate(
            candidate, config, x_train, y_train, x_evaluation
        )
        selected_metrics = regression.regression_metrics(
            y_evaluation, selected_predictions, baseline_metrics["mae_days"]
        )

    category_column = "PermitTypeDesc"
    application_categories = metadata.loc[masks["evaluation_application"], category_column]
    label_predictions = pd.DataFrame(
        {"actual": y_evaluation, "predicted": selected_predictions},
        index=metadata.index[masks["evaluation_label"]],
    )
    categories = []
    for category, applications in application_categories.groupby(
        application_categories, dropna=False
    ):
        labeled = label_predictions.loc[label_predictions.index.intersection(applications.index)]
        category_metrics = dict.fromkeys(selected_metrics)
        if not labeled.empty:
            category_metrics = regression.regression_metrics(
                labeled["actual"].to_numpy(), labeled["predicted"].to_numpy()
            )
        categories.append(
            {
                "permit_category": None if pd.isna(category) else str(category),
                "applications": len(applications),
                "labels": len(labeled),
                "label_coverage": len(labeled) / len(applications),
                **category_metrics,
            }
        )
    if predictions_path is not None:
        temporal_splits._atomic_csv(label_predictions, predictions_path)
    return {
        "schema_version": 2,
        "authorization_scope": AUTHORIZATION_SCOPE,
        "model_selection_sha256": selection.get("model_selection_sha256"),
        "configuration_sha256": selection.get("configuration_sha256"),
        "candidate_id": candidate.candidate_id,
        "target_scale": candidate.target_scale,
        "primary_metric": "mae_days",
        "fitted_constant_days": baseline_fit["training_median"] if candidate == baseline else None,
        "split": {
            "prediction_origin": str(fold["prediction_origin"]),
            "evaluation_start": str(fold["evaluation_start"]),
            "evaluation_end_inclusive": str(fold["evaluation_end_inclusive"]),
            "latest_eligible_training_application": latest_application,
            "training_maturity_rule": "AppliedDate + 18 calendar months < prediction_origin",
            "label_rule": "Valid issuance on or before the inclusive 18-month anniversary",
        },
        "counts": {
            "training_applications": int(masks["training_application"].sum()),
            "training_labels": int(masks["training_label"].sum()),
            "evaluation_applications": int(masks["evaluation_application"].sum()),
            "evaluation_labels": int(masks["evaluation_label"].sum()),
        },
        "label_coverage": float(
            masks["evaluation_label"].sum() / masks["evaluation_application"].sum()
        ),
        "baseline_metrics": baseline_metrics,
        "selected_metrics": selected_metrics,
        "permit_category_metrics": categories,
    }


def approved_latest_application(phase2_summary: Path, split_config: dict[str, Any]) -> str:
    """Reconcile the final split against the independently fingerprinted Phase 2 summary."""
    summary = json.loads(phase2_summary.read_text(encoding="utf-8"))
    (fold,) = (
        fold
        for fold in split_config["regression"]["folds"]
        if fold["role"] == "protected_final_test"
    )
    (approved,) = (row for row in summary["temporal_splits"] if row["name"] == fold["name"])
    if approved["status"] != "MATCH" or approved["counts"] != fold["expected_counts"]:
        raise ValueError("Protected fold does not match the approved Phase 2 reconciliation")
    for key in ("role", "prediction_origin", "evaluation_start", "evaluation_end_inclusive"):
        if approved[key] != str(fold[key]):
            raise ValueError(f"Protected fold {key} differs from the approved Phase 2 split")
    return approved["latest_eligible_application"]


def claim_evaluation(args: argparse.Namespace, selection: dict[str, Any]) -> str:
    """Reserve the authorized attempt before loading protected rows, even if output fails."""
    if args.output.exists() or args.predictions.exists():
        raise FileExistsError("Final evaluation outputs already exist. Review the saved attempt.")
    path = args.authorization.with_suffix(".attempt.json")
    started_at = datetime.now(UTC).isoformat()
    with path.open("x", encoding="utf-8") as receipt:
        json.dump(
            {
                "started_at_utc": started_at,
                "authorization_record_sha256": selection["authorization"]["record_sha256"],
                "model_selection_sha256": selection["model_selection_sha256"],
                "configuration_sha256": selection["configuration_sha256"],
            },
            receipt,
            indent=2,
        )
        receipt.write("\n")
    return started_at


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION_PATH)
    parser.add_argument("--model-selection", type=Path, default=regression.DEFAULT_SELECTION_PATH)
    parser.add_argument("--config", type=Path, default=regression.DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--feature-config", type=Path, default=regression.DEFAULT_FEATURE_CONFIG_PATH
    )
    parser.add_argument("--split-config", type=Path, default=regression.DEFAULT_SPLIT_CONFIG_PATH)
    parser.add_argument(
        "--phase2-summary", type=Path, default=regression.DEFAULT_PHASE2_SUMMARY_PATH
    )
    parser.add_argument("--features", type=Path, default=regression.DEFAULT_FEATURES_PATH)
    parser.add_argument("--metadata", type=Path, default=regression.DEFAULT_METADATA_PATH)
    parser.add_argument("--assignments", type=Path, default=regression.DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--raw-csv", type=Path, default=regression.DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        selection = validate_final_authorization(
            args.authorization, args.model_selection, args.config
        )
        config = regression.load_regression_config(args.config, args.feature_config)
        if regression.sha256_file(args.config) != selection["configuration_sha256"]:
            raise PermissionError("Regression configuration changed after authorization validation")
        selected_candidate(config, selection)
        fingerprints = verify_frozen_inputs(args, selection)
        split_config = temporal_splits.load_split_config(args.split_config)
        expected_latest_application = approved_latest_application(args.phase2_summary, split_config)
        started_at = claim_evaluation(args, selection)
        features, metadata, assignments = regression.read_and_validate_artifacts(
            args.features, args.metadata, args.assignments, tuple(selection["predictor_allowlist"])
        )
        results = evaluate_authorized_final_test(
            config,
            split_config,
            selection,
            features,
            metadata,
            assignments,
            expected_latest_application=expected_latest_application,
            predictions_path=args.predictions,
        )
        results["approved_input_artifact_fingerprints"] = fingerprints
        results["authorization"] = selection["authorization"]
        results["evaluation"] = {
            "status": "completed",
            "completed_runs": 1,
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "versions": regression.dependency_versions(),
        }
        results["local_predictions_sha256"] = regression.sha256_file(args.predictions)
        regression._atomic_json(results, args.output)
    except (OSError, ValueError, KeyError, PermissionError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(f"Authorized protected final-test metrics written to {args.output}")


if __name__ == "__main__":
    main()
