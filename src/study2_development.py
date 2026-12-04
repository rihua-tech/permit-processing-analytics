"""Run the frozen Study 2 development design without loading holdout outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src import phase3_regression as study1
from src import study2_data as data
from src import study2_models as models
from src import study2_reporting as reporting

REPORTS = Path("reports/study2")
LOCAL = Path("local/study2")
METRICS_NAME = "development_metrics.json"
SELECTION_NAME = "model_selection.json"
REPORT_NAME = "development_report.md"
EVALUATOR = "src/study2_holdout.py"
PROJECT_SOURCES = (
    "src/study2_data.py",
    "src/study2_models.py",
    "src/study2_development.py",
    "src/study2_reporting.py",
    EVALUATOR,
    "audit/phase0_audit.py",
    "src/phase1_cleaning.py",
    "src/phase2_features.py",
    "src/phase3_regression.py",
    "src/temporal_splits.py",
)


def scoring_metrics(actual: Any, predicted: Any) -> dict[str, Any]:
    result = study1.regression_metrics(actual, predicted)
    result.pop("baseline_relative_mae_improvement_percent")
    return result


def reproduction_check(
    config: dict[str, Any],
    folds: dict[str, data.Fold],
    versions: dict[str, str],
    frozen: dict[str, Any],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    required = config["matched_comparison"]["reproduction_check"]
    if versions != frozen["dependency_versions"]:
        raise ValueError("Development must use the pinned Study 1 environment")
    family, configuration, scale = required["frozen_candidate_id"].split("__")
    candidate = models.make_candidate(
        config,
        "set_a",
        {
            "family": family,
            "configuration_id": configuration,
            "target_scale": scale,
        },
    )
    fold = folds[required["fold"]]
    _, predicted = models.fit_candidate(config, candidate, fold)
    measured = scoring_metrics(fold.y_evaluation, predicted)["mae_days"]
    expected = required["expected_mae_days"]
    difference = measured - expected
    tolerance = required["absolute_tolerance_days"]
    if abs(difference) > tolerance:
        raise ValueError(f"Frozen Set A reproduction failed: {difference:.12g} days")
    return {
        "status": "pass",
        **required,
        "observed_mae_days": measured,
        "signed_difference_days": difference,
        "counts": fold.counts,
        "input_fingerprints": inputs,
        "study1_development_metrics_sha256": config["study1_reference"]["sha256"][
            config["matched_comparison"]["frozen_scores_path"]
        ],
    }


def evaluate_candidates(
    config: dict[str, Any], folds: dict[str, data.Fold]
) -> list[dict[str, Any]]:
    rows = []
    for candidate in models.candidates(config):
        per_fold = {}
        for name, fold in folds.items():
            _, prediction = models.fit_candidate(config, candidate, fold)
            per_fold[name] = scoring_metrics(fold.y_evaluation, prediction)
        mean = sum(row["mae_days"] for row in per_fold.values()) / len(per_fold)
        rows.append({**asdict(candidate), "fold_metrics": per_fold, "mean_mae_days": mean})
        print(f"{candidate.id}: mean MAE {mean:.6f} days", flush=True)
    return rows


def matched_comparisons(
    config: dict[str, Any], frozen: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_ids = config["matched_comparison"]["folds"]
    scores = {
        fold["name"]: {row["candidate_id"]: row for row in fold["candidates"]}
        for fold in frozen["development_folds"]
        if fold["name"] in fold_ids
    }
    index = {
        (row["feature_set"], row["family"], row["configuration_id"], row["target_scale"]): row
        for row in rows
    }

    def comparison(
        identifier: str, reference: dict[str, float], alternative: dict[str, float]
    ) -> dict[str, Any]:
        ref_mean = sum(reference.values()) / len(fold_ids)
        alt_mean = sum(alternative.values()) / len(fold_ids)
        return {
            "id": identifier,
            "reference_mae_days": reference,
            "alternative_mae_days": alternative,
            "reference_mean_mae_days": ref_mean,
            "alternative_mean_mae_days": alt_mean,
            "improvement_days": ref_mean - alt_mean,
            "relative_improvement": models.relative_improvement(ref_mean, alt_mean),
        }

    def values(row: dict[str, Any]) -> dict[str, float]:
        return {fold: row["fold_metrics"][fold]["mae_days"] for fold in fold_ids}

    def frozen_values(identifier: str) -> dict[str, float]:
        return {fold: scores[fold][identifier]["mae_days"] for fold in fold_ids}

    matched = []
    objectives = []
    for row in rows:
        if row["feature_set"] != "attribute_enhanced":
            continue
        family, option, scale = row["family"], row["configuration_id"], row["target_scale"]
        if family == "xgboost_absolute_error":
            reference = values(index["set_a", family, option, scale])
            objectives.extend(
                [
                    comparison(
                        f"set_a__{option}", frozen_values(f"xgboost__{option}__raw"), reference
                    ),
                    comparison(
                        f"attribute_enhanced__{option}",
                        values(index["attribute_enhanced", "xgboost_squared_error", option, scale]),
                        values(row),
                    ),
                ]
            )
        else:
            frozen_family = "xgboost" if family == "xgboost_squared_error" else family
            reference = frozen_values(f"{frozen_family}__{option}__{scale}")
        matched.append(comparison(row["id"], reference, values(row)))
    return matched, objectives


def split_fingerprint(config: dict[str, Any]) -> str:
    payload = json.dumps(config["temporal"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def source_fingerprints() -> dict[str, str]:
    return {name: study1.sha256_file(Path(name)) for name in PROJECT_SOURCES}


def specification(config: dict[str, Any], candidate: models.Candidate) -> dict[str, Any]:
    spec = asdict(candidate) | {"predictors": models.predictor_names(config, candidate)}
    if candidate.family in models.BASELINES:
        spec["baseline_rules"] = config["baselines"][candidate.family]
    return spec


def output_paths(output_dir: Path) -> tuple[Path, ...]:
    root = output_dir.resolve()
    if not any(root.is_relative_to(base.resolve()) for base in (REPORTS, LOCAL)):
        raise ValueError("Output directory must be within reports/study2 or local/study2")
    names = (METRICS_NAME, SELECTION_NAME, REPORT_NAME, *reporting.FIGURE_NAMES)
    paths = tuple(root / name for name in names)
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Study 2 development output already exists: {path}")
    return paths


def run_development(output_dir: Path) -> None:
    destinations = output_paths(output_dir)
    config = data.load_config()
    fingerprints = data.verify_input_fingerprints()
    code = source_fingerprints()
    versions = study1.dependency_versions()
    frozen = json.loads(
        Path(config["matched_comparison"]["frozen_scores_path"]).read_text(encoding="utf-8")
    )
    population = data.load_development_population(config)
    folds = {
        spec["id"]: data.make_fold(population, spec, reconcile=True)
        for spec in config["temporal"]["development_folds"]
    }
    reproduction = reproduction_check(config, folds, versions, frozen, fingerprints)
    print(
        f"Set A reproduction passed: difference {reproduction['signed_difference_days']:.12g} days",
        flush=True,
    )
    rows = evaluate_candidates(config, folds)
    matched, objectives = matched_comparisons(config, frozen, rows)
    choice = models.select(config, rows)
    selected = next(item for item in models.candidates(config) if item.id == choice["selected_id"])
    provenance = {
        "label": data.LABEL,
        "methodology_commit": data.METHODOLOGY_COMMIT,
        "amendment_sha256": data.AMENDMENT_SHA256,
        "configuration_sha256": data.CONFIG_SHA256,
        "split_definition_sha256": split_fingerprint(config),
        "input_fingerprints": fingerprints,
        "project_source_sha256": code,
        "dependency_versions": versions,
    }
    metrics = provenance | {
        "study1_reproduction": reproduction,
        "fold_counts": {name: fold.counts for name, fold in folds.items()},
        "candidates": rows,
        "selection": choice,
        "matched_feature_comparisons": matched,
        "objective_comparisons": objectives,
    }
    selection = provenance | {
        "status": "pending_independent_development_review",
        "selected_specification": specification(config, selected),
        "selected_development_result": next(row for row in rows if row["id"] == selected.id),
        "selection": choice,
    }
    with tempfile.TemporaryDirectory() as staging:
        directory = Path(staging)
        staged = [directory / p.name for p in destinations]
        study1._atomic_json(metrics, staged[0])
        study1._atomic_json(selection, staged[1])
        staged[2].write_text(reporting.render_report(metrics), encoding="utf-8", newline="\n")
        reporting.write_figures(metrics, directory)
        study1.publish_development_outputs(staged, destinations)
    print(f"Selected {selected.id}. Results written to {output_dir}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORTS)
    args = parser.parse_args(argv)
    try:
        run_development(args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"HOLD: {error}") from error


if __name__ == "__main__":
    main()
