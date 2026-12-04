"""One-time guarded evaluator for the retrospective 2024 H2 holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import phase3_regression as study1
from src import study2_data as data
from src import study2_development as development
from src import study2_models as models
from src import temporal_splits

AUTHORIZATION = development.LOCAL / "holdout_authorization.json"
SELECTION = development.REPORTS / development.SELECTION_NAME
ATTEMPT = development.LOCAL / "holdout_attempt.json"
PREDICTIONS = development.LOCAL / "holdout_predictions.csv"
OUTPUT = development.REPORTS / "holdout_metrics.json"
SCOPE = "study2_2024_h2_one_time"


def read_authorization(path: Path) -> tuple[dict[str, Any], str]:
    """Reject missing, underspecified, or non-Study-2 authorization without touching data."""
    if not path.is_file():
        raise PermissionError("Study 2 holdout authorization is absent")
    payload = path.read_bytes()
    record = json.loads(payload)
    if (
        record.get("authorized") is not True
        or record.get("one_time_scope") != SCOPE
        or not isinstance(record.get("owner"), str)
        or not record["owner"].strip()
        or not isinstance(record.get("independent_development_review"), str)
        or not record["independent_development_review"].strip()
    ):
        raise PermissionError(
            "Explicit Project Owner authorization and independent review are required"
        )
    date.fromisoformat(record["approval_date"])
    return record, hashlib.sha256(payload).hexdigest()


def verify_authorized_selection(
    config: dict[str, Any],
    record: dict[str, Any],
    selection_path: Path,
    inputs: dict[str, Any],
    code: dict[str, str],
) -> tuple[models.Candidate, str]:
    payload = selection_path.read_bytes()
    selection_hash = hashlib.sha256(payload).hexdigest()
    selection = json.loads(payload)
    expected = {
        "approved_amendment": data.AMENDMENT_SHA256,
        "candidate_configuration": data.CONFIG_SHA256,
        "split_definition": development.split_fingerprint(config),
        "selection_specification": selection_hash,
        "input_artifacts": {key: value for key, value in inputs.items() if key.endswith("_sha256")},
        "evaluator_entry_point": code[development.EVALUATOR],
        "evaluator_project_helper_modules": {
            key: value for key, value in code.items() if key != development.EVALUATOR
        },
    }
    if record.get("fingerprints") != expected:
        raise PermissionError("Study 2 authorization fingerprint mismatch")
    for field, value in {
        "label": data.LABEL,
        "methodology_commit": data.METHODOLOGY_COMMIT,
        "status": "pending_independent_development_review",
        "amendment_sha256": data.AMENDMENT_SHA256,
        "configuration_sha256": data.CONFIG_SHA256,
        "split_definition_sha256": expected["split_definition"],
        "input_fingerprints": inputs,
        "project_source_sha256": code,
        "dependency_versions": study1.dependency_versions(),
    }.items():
        if selection.get(field) != value:
            raise PermissionError(f"Frozen selection mismatch: {field}")
    selected_id = selection["selection"]["selected_id"]
    eligible = [item for item in models.candidates(config) if item.feature_set != "set_a"]
    selected = next((item for item in eligible if item.id == selected_id), None)
    if selected is None or selection["selected_specification"] != development.specification(
        config, selected
    ):
        raise PermissionError("Selected specification is not the frozen eligible candidate")
    if (
        selected.family not in models.BASELINES
        and record.get("permutation_diagnostic_scoring") is not True
    ):
        raise PermissionError(
            "Selected ML model requires explicit permutation scoring authorization"
        )
    return selected, selection_hash


def _load_holdout_population(config: dict[str, Any]) -> data.Population:
    spec = config["temporal"]["holdout"]
    return data._read_population(
        spec["latest_eligible_training_application"],
        spec["evaluation_start_inclusive"],
        spec["evaluation_end_inclusive"],
        (),
    )


def permutation_importance(
    config: dict[str, Any],
    candidate: models.Candidate,
    model: Any,
    fold: data.Fold,
    unpermuted_mae: float,
) -> list[dict[str, Any]] | str:
    settings = config["permutation_importance"]
    if candidate.family in models.BASELINES:
        return settings["median_baseline_result"]
    names = models.predictor_names(config, candidate)
    if len(names) != 12:
        raise ValueError(
            "Permutation diagnostics require exactly the 12 approved original predictors"
        )
    source = fold.x_evaluation.loc[:, names]
    random = np.random.default_rng(settings["random_seed"])
    results = []
    for field in names:
        differences = []
        for _ in range(settings["repeats"]):
            permuted = source.copy()
            permuted[field] = source[field].iloc[random.permutation(len(source))].array
            predictions = models.predict(model, permuted, candidate)
            mae = np.mean(np.abs(fold.y_evaluation - predictions))
            differences.append(float(mae - unpermuted_mae))
        results.append(
            {
                "predictor": field,
                "mean_mae_increase_days": float(np.mean(differences)),
                "std_mae_increase_days": float(np.std(differences)),
            }
        )
    return results


def evaluate_fold(
    config: dict[str, Any], selected: models.Candidate, fold: data.Fold
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate each distinct authorized specification once, then interpret the winner."""
    requested = [
        selected,
        *(item for item in models.candidates(config) if item.family in models.BASELINES),
    ]
    predictions = pd.DataFrame({"actual_days": fold.y_evaluation})
    results: dict[str, Any] = {}
    selected_model = None
    for candidate in {item.id: item for item in requested}.values():
        model, predicted = models.fit_candidate(config, candidate, fold)
        if candidate.id == selected.id:
            selected_model = model
        predictions[candidate.id] = predicted
        results[candidate.id] = development.scoring_metrics(fold.y_evaluation, predicted)
    for value in results.values():
        value["baseline_comparisons"] = {}
        for baseline in models.BASELINES:
            reference = results[baseline]["mae_days"]
            value["baseline_comparisons"][baseline] = {
                "mae_improvement_days": reference - value["mae_days"],
                "relative_mae_improvement": models.relative_improvement(
                    reference, value["mae_days"]
                ),
            }
    cohort = fold.evaluation_applications.reset_index(drop=True)
    labels = cohort["RegressionLabelWithin18m"]
    predictions.index = cohort.index[labels]
    types = models._permit_types(cohort).replace("", pd.NA)
    groups = []
    for category, group in types.groupby(types, dropna=False):
        indexes = group.index
        eligible = predictions.loc[predictions.index.intersection(indexes)]
        groups.append(
            {
                "permit_category": None if pd.isna(category) else str(category),
                "applications": len(indexes),
                "qualifying_labels": len(eligible),
                "coverage": len(eligible) / len(indexes),
                "metrics": {
                    key: (
                        development.scoring_metrics(eligible["actual_days"], eligible[key])
                        if len(eligible)
                        else dict.fromkeys(("mae_days", "rmse_days", "r2"))
                    )
                    for key in results
                },
            }
        )
    importance = permutation_importance(
        config, selected, selected_model, fold, results[selected.id]["mae_days"]
    )
    return {
        "label": data.LABEL,
        "selected_id": selected.id,
        "counts": fold.counts,
        "coverage": fold.counts["evaluation_label"] / fold.counts["evaluation_application"],
        "metrics": results,
        "category_metrics": groups,
        "permutation_importance": importance,
    }, predictions


def run_authorized(
    authorization: Path = AUTHORIZATION,
    *,
    selection_path: Path = SELECTION,
    attempt_path: Path = ATTEMPT,
    predictions_path: Path = PREDICTIONS,
    output_path: Path = OUTPUT,
) -> None:
    record, authorization_hash = read_authorization(authorization)
    for output in (attempt_path, predictions_path, output_path):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Study 2 holdout record already exists: {output}")
    config = data.load_config()
    inputs = data.verify_input_fingerprints()
    code = development.source_fingerprints()
    selected, selection_hash = verify_authorized_selection(
        config, record, selection_path, inputs, code
    )
    receipt = {
        "label": data.LABEL,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "authorization_sha256": authorization_hash,
        "selection_sha256": selection_hash,
    }
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    with attempt_path.open("x", encoding="utf-8") as target:
        json.dump(receipt, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
    population = _load_holdout_population(config)
    fold = data.make_fold(population, config["temporal"]["holdout"], reconcile=False)
    metrics, predictions = evaluate_fold(config, selected, fold)
    temporal_splits._atomic_csv(predictions, predictions_path)
    study1._atomic_json(
        metrics
        | {
            "status": "completed",
            "receipt": receipt,
            "predictions_sha256": study1.sha256_file(predictions_path),
            "authorized_fingerprints": record["fingerprints"],
        },
        output_path,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, default=AUTHORIZATION)
    args = parser.parse_args(argv)
    try:
        run_authorized(args.authorization)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"HOLD: {error}") from error


if __name__ == "__main__":
    main()
