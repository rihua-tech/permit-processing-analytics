import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import phase2_features, temporal_splits
from src import phase3_final_evaluation as final_evaluation
from src import phase3_regression as regression


def synthetic_features(rows=8):
    values = np.arange(rows)
    return pd.DataFrame(
        {
            "application_month": values % 12 + 1,
            "application_day_of_week": values % 7,
            "application_quarter": values % 4 + 1,
            "applications_prior_7d": values + 2,
            "applications_prior_30d": values + 4,
            "applications_prior_90d": values + 6,
            "issuances_prior_30d": values + 1,
            "issuances_prior_90d": values + 3,
        }
    ).astype("int64")


def synthetic_metadata():
    applied = pd.to_datetime(
        [
            "2020-06-29",
            "2020-06-30",
            "2020-07-01",
            "2020-07-02",
            "2022-01-01",
            "2022-01-02",
            "2022-01-03",
            "2022-02-01",
        ]
    )
    days = pd.Series([0, 10, 20, 30, 5, 15, 25, 35], dtype="Int64")
    return pd.DataFrame(
        {
            "feature_row_index": np.arange(8, dtype="int64"),
            "PermitNum": pd.Series([f"P{i}" for i in range(8)], dtype="string"),
            "AppliedDate": applied,
            "IssuedDate": applied + pd.to_timedelta(days.astype(int), unit="D"),
            "ValidIssuance": True,
            "IssuanceOutcome18m": "issued_within",
            "RegressionLabelWithin18m": True,
            "DaysToIssuance": days,
            "PermitTypeDesc": pd.Series(["A", "B"] * 4, dtype="string"),
        }
    )


def synthetic_fold_and_assignments(metadata):
    fold = {
        "name": "synthetic",
        "role": "development",
        "prediction_origin": "2022-01-01",
        "evaluation_start": "2022-01-01",
        "evaluation_end_inclusive": "2022-02-28",
        "expected_counts": {
            "training_applications": 2,
            "training_labels": 2,
            "evaluation_applications": 4,
            "evaluation_labels": 4,
        },
    }
    masks = temporal_splits.fold_masks(metadata, fold)
    assignments = pd.DataFrame({"feature_row_index": metadata["feature_row_index"]})
    for role, mask in masks.items():
        assignments[f"synthetic__{role}"] = mask
    return fold, assignments


def test_regression_config_uses_exact_predictor_allowlist_and_candidate_space():
    config = regression.load_regression_config()
    candidates = regression.build_candidates(config)

    assert tuple(config["predictors"]["allowlist"]) == phase2_features.FEATURE_SET_A
    assert len(candidates) == 13
    assert {candidate.family for candidate in candidates} == set(regression.APPROVED_FAMILIES)


@pytest.fixture
def development_destinations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "scratch"
    argv = [
        "--metrics-output",
        str(run / "metrics.json"),
        "--selection-output",
        str(run / "selection.json"),
        "--report-output",
        str(run / "report.md"),
        "--figure-dir",
        str(run / "figures"),
    ]
    return run, argv


@pytest.mark.parametrize(
    ("option", "artifact"),
    [
        (None, None),
        ("--selection-output", "reports/phase3_model_selection.json"),
        ("--metrics-output", "reports/phase3_development_metrics.json"),
        ("--report-output", "reports/phase3_regression_report.md"),
        ("--metrics-output", "reports/phase3_final_test_metrics.json"),
        ("--report-output", "local/phase3_final_test_predictions.csv"),
        ("--selection-output", "local/phase3_final_test_authorization.json"),
        ("--selection-output", "local/phase3_final_test_authorization.attempt.json"),
        ("--figure-dir", "reports/figures"),
    ],
)
def test_development_cli_rejects_overwrites_without_changing_outputs(
    development_destinations, monkeypatch, option, artifact
):
    run, argv = development_destinations
    originals = {}
    for name in (
        regression.DEFAULT_SELECTION_PATH,
        regression.DEFAULT_METRICS_PATH,
        regression.DEFAULT_REPORT_PATH,
        final_evaluation.DEFAULT_OUTPUT_PATH,
        final_evaluation.DEFAULT_PREDICTIONS_PATH,
        final_evaluation.DEFAULT_AUTHORIZATION_PATH,
        final_evaluation.DEFAULT_AUTHORIZATION_PATH.with_suffix(".attempt.json"),
        *(regression.DEFAULT_FIGURE_DIR / name for name in regression.DEVELOPMENT_FIGURE_NAMES),
        regression.DEFAULT_FIGURE_DIR / "phase3_final_actual_durations.png",
    ):
        name.parent.mkdir(parents=True, exist_ok=True)
        originals[name] = str(name).encode()
        name.write_bytes(originals[name])

    def forbidden(*args):
        pytest.fail("Development CLI read model inputs before rejecting a conflict")

    monkeypatch.setattr(regression, "load_regression_config", forbidden)
    if option is None:
        argv = []
    else:
        argv[argv.index(option) + 1] = artifact
    with pytest.raises(SystemExit, match="Development output already exists"):
        regression.main(argv)
    assert {path: path.read_bytes() for path in originals} == originals
    assert not run.exists()


@pytest.mark.parametrize(
    ("option", "path", "message"),
    [
        ("--report-output", "local/phase3_final_test_predictions.csv", "official artifact"),
        ("--selection-output", "scratch/../scratch/metrics.json", "must be distinct"),
        ("--figure-dir", "scratch/report.md", "directory conflicts with a file"),
    ],
)
def test_development_cli_rejects_collisions_before_opening_inputs(
    development_destinations, option, path, message
):
    run, argv = development_destinations
    argv[argv.index(option) + 1] = path
    with pytest.raises(SystemExit, match=message):
        regression.main(argv)
    assert not run.exists()


def test_development_outputs_publish_to_separate_directory_and_preserve_late_conflict(
    development_destinations, tmp_path
):
    _, argv = development_destinations
    paths = regression.development_output_paths(regression.build_parser().parse_args(argv))
    sources = []
    for index in range(len(paths)):
        source = tmp_path / f"staged-{index}"
        source.write_bytes(bytes([index]))
        sources.append(source)
    paths[-1].parent.mkdir(parents=True)
    paths[-1].write_bytes(b"appeared after preflight")
    with pytest.raises(FileExistsError):
        regression.publish_development_outputs(sources, paths)
    assert paths[-1].read_bytes() == b"appeared after preflight"
    assert not any(path.exists() for path in paths[:-1])

    # A second scratch directory accepts every staged output.
    other_paths = tuple(tmp_path / "other-run" / path.name for path in paths)
    regression.publish_development_outputs(sources, other_paths)
    assert [path.read_bytes() for path in other_paths] == [path.read_bytes() for path in sources]


def test_artifact_alignment_rejects_reordered_assignments(tmp_path):
    features = synthetic_features()
    metadata = synthetic_metadata()
    _, assignments = synthetic_fold_and_assignments(metadata)
    feature_path = tmp_path / "features.csv"
    metadata_path = tmp_path / "metadata.csv"
    assignments_path = tmp_path / "assignments.csv"
    features.to_csv(feature_path, index=False)
    metadata.to_csv(metadata_path, index=False)
    assignments.to_csv(assignments_path, index=False)

    loaded = regression.read_and_validate_artifacts(feature_path, metadata_path, assignments_path)
    assert [len(frame) for frame in loaded] == [8, 8, 8]

    assignments.iloc[::-1].to_csv(assignments_path, index=False)
    with pytest.raises(ValueError, match="reordered or misaligned"):
        regression.read_and_validate_artifacts(feature_path, metadata_path, assignments_path)


def test_input_fingerprints_reject_changed_phase2_artifact(tmp_path):
    paths = {}
    for name, content in {
        "features": b"features\n",
        "metadata": b"metadata\n",
        "assignments": b"assignments\n",
    }.items():
        paths[name] = tmp_path / f"{name}.csv"
        paths[name].write_bytes(content)
    raw = tmp_path / "raw.csv"
    raw.write_bytes(b"raw snapshot")
    summary = {
        "reproducibility": {
            "feature_matrix_sha256": regression.sha256_file(paths["features"]),
            "metadata_sha256": regression.sha256_file(paths["metadata"]),
            "split_assignments_sha256": regression.sha256_file(paths["assignments"]),
        },
        "snapshot": {
            "bytes": raw.stat().st_size,
            "sha256": regression.sha256_file(raw),
        },
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    verified = regression.verify_input_fingerprints(
        summary_path,
        paths["features"],
        paths["metadata"],
        paths["assignments"],
        raw,
    )
    assert verified["raw_csv_bytes"] == len(b"raw snapshot")

    paths["features"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact fingerprint mismatch"):
        regression.verify_input_fingerprints(
            summary_path,
            paths["features"],
            paths["metadata"],
            paths["assignments"],
            raw,
        )


def test_development_fold_enforces_strict_maturity_and_no_overlap():
    metadata = synthetic_metadata()
    fold, assignments = synthetic_fold_and_assignments(metadata)

    masks = regression.development_fold_masks(metadata, assignments, fold)
    assert masks["training_label"].sum() == 2
    assert not (masks["training_application"] & masks["evaluation_application"]).any()
    assert not masks["training_application"].iloc[2]

    assignments.loc[4, "synthetic__training_application"] = True
    with pytest.raises(ValueError, match="overlap"):
        regression.development_fold_masks(metadata, assignments, fold)


def test_development_fold_rejects_training_issuance_at_origin():
    metadata = synthetic_metadata()
    fold, assignments = synthetic_fold_and_assignments(metadata)
    metadata.loc[0, "IssuedDate"] = pd.Timestamp("2022-01-01")

    with pytest.raises(ValueError, match="unavailable or invalid"):
        regression.development_fold_masks(metadata, assignments, fold)


def test_ridge_preprocessing_is_fit_on_training_rows_only():
    config = regression.load_regression_config()
    candidate = next(
        item
        for item in regression.build_candidates(config)
        if item.family == "ridge" and item.target_scale == "raw"
    )
    train = synthetic_features(4)
    evaluation = synthetic_features(2) + 1000
    estimator, predictions = regression.fit_predict_candidate(
        candidate, config, train, np.array([0.0, 1.0, 2.0, 3.0]), evaluation
    )
    scaler = estimator.named_steps["preprocessing"].named_transformers_["workload"]

    np.testing.assert_allclose(
        scaler.mean_, train.loc[:, list(phase2_features.FEATURE_SET_A[3:])].mean()
    )
    assert len(predictions) == len(evaluation)


def test_historical_median_uses_training_labels_only():
    config = regression.load_regression_config()
    candidate = regression.build_candidates(config)[0]
    _, predictions = regression.fit_predict_candidate(
        candidate,
        config,
        synthetic_features(3),
        np.array([0.0, 10.0, 100.0]),
        synthetic_features(2),
    )

    np.testing.assert_allclose(predictions, [10.0, 10.0])


def test_zero_day_and_log1p_round_trip_are_preserved():
    values = np.array([0.0, 1.0, 30.0])
    transformed = regression.transform_target(values, "log1p")
    restored = regression.postprocess_predictions(transformed, "log1p")

    assert transformed[0] == 0
    np.testing.assert_allclose(restored, values)


def test_prediction_postprocessing_clips_negative_and_rejects_nonfinite():
    np.testing.assert_allclose(
        regression.postprocess_predictions(np.array([-2.5, 3.5]), "raw"), [0.0, 3.5]
    )
    with pytest.raises(ValueError, match="nonfinite"):
        regression.postprocess_predictions(np.array([np.inf]), "raw")


def test_regression_metrics_include_negative_baseline_improvement():
    metrics = regression.regression_metrics(
        np.array([0.0, 2.0]), np.array([2.0, 4.0]), baseline_mae=1.0
    )

    assert metrics["mae_days"] == 2.0
    assert metrics["rmse_days"] == 2.0
    assert metrics["r2"] == -3.0
    assert metrics["baseline_relative_mae_improvement_percent"] == -100.0


def test_model_selection_ties_favor_simpler_then_raw_then_configuration_order():
    rows = [
        {
            "candidate_id": "complex",
            "mean_mae_days": 5.0,
            "simplicity_rank": 2,
            "target_scale": "raw",
            "configuration_order": 0,
        },
        {
            "candidate_id": "log",
            "mean_mae_days": 5.0,
            "simplicity_rank": 1,
            "target_scale": "log1p",
            "configuration_order": 0,
        },
        {
            "candidate_id": "raw-second",
            "mean_mae_days": 5.0,
            "simplicity_rank": 1,
            "target_scale": "raw",
            "configuration_order": 1,
        },
        {
            "candidate_id": "raw-first",
            "mean_mae_days": 5.0,
            "simplicity_rank": 1,
            "target_scale": "raw",
            "configuration_order": 0,
        },
    ]

    assert regression.select_candidate(rows)["candidate_id"] == "raw-first"


@pytest.mark.parametrize(
    "family",
    ["historical_median", "ridge", "random_forest", "xgboost"],
)
def test_all_approved_model_families_have_synthetic_smoke_test(family):
    config = regression.load_regression_config()
    candidate = next(
        item
        for item in regression.build_candidates(config)
        if item.family == family and item.target_scale == "raw"
    )
    if family == "random_forest":
        candidate = replace(candidate, parameters={**candidate.parameters, "n_estimators": 8})
    if family == "xgboost":
        candidate = replace(candidate, parameters={**candidate.parameters, "n_estimators": 8})
    features = synthetic_features(8)
    _, predictions = regression.fit_predict_candidate(
        candidate,
        config,
        features.iloc[:6],
        np.array([0.0, 2.0, 4.0, 8.0, 16.0, 32.0]),
        features.iloc[6:],
    )

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


@pytest.mark.parametrize("family", ["random_forest", "xgboost"])
def test_fixed_seed_reproduces_tree_predictions(family):
    config = regression.load_regression_config()
    candidate = next(
        item
        for item in regression.build_candidates(config)
        if item.family == family and item.target_scale == "raw"
    )
    candidate = replace(candidate, parameters={**candidate.parameters, "n_estimators": 8})
    features = synthetic_features(8)
    arguments = (
        candidate,
        config,
        features.iloc[:6],
        np.arange(6, dtype=float),
        features.iloc[6:],
    )

    first = regression.fit_predict_candidate(*arguments)[1]
    second = regression.fit_predict_candidate(*arguments)[1]
    np.testing.assert_allclose(first, second, rtol=0, atol=0)


def test_development_fold_loader_never_returns_protected_final_test():
    split_config = temporal_splits.load_split_config()
    folds = regression.development_folds(split_config)

    assert [fold["name"] for fold in folds] == ["2022_h1", "2022_h2", "2023_h1"]
    assert all(fold["role"] == "development" for fold in folds)


def test_final_entry_point_requires_separate_matching_authorization(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("version: 1\n", encoding="utf-8")
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps({"configuration_sha256": regression.sha256_file(config_path)}),
        encoding="utf-8",
    )
    authorization_path = tmp_path / "authorization.json"

    with pytest.raises(PermissionError, match="authorization is missing"):
        final_evaluation.validate_final_authorization(
            authorization_path, selection_path, config_path
        )

    authorization = {
        "authorized": True,
        "authorization_scope": final_evaluation.AUTHORIZATION_SCOPE,
        "model_selection_sha256": regression.sha256_file(selection_path),
        "configuration_sha256": regression.sha256_file(config_path),
        "approved_by": "technical-reviewer",
        "approved_on": "2026-12-04",
    }
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
    validated = final_evaluation.validate_final_authorization(
        authorization_path, selection_path, config_path
    )
    assert validated["configuration_sha256"] == regression.sha256_file(config_path)

    authorization["model_selection_sha256"] = "0" * 64
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
    with pytest.raises(PermissionError, match="does not match"):
        final_evaluation.validate_final_authorization(
            authorization_path, selection_path, config_path
        )


def test_guarded_final_evaluator_runs_only_on_synthetic_fixture(tmp_path, monkeypatch):
    config = regression.load_regression_config()
    features = synthetic_features()
    metadata = synthetic_metadata()
    fold, assignments = synthetic_fold_and_assignments(metadata)
    fold["role"] = "protected_final_test"
    split_config = {"regression": {"folds": [fold]}}
    baseline = regression.build_candidates(config)[0]
    selection = synthetic_selection(config)
    calls = []
    original_fit = regression.fit_predict_candidate

    def count_fits(candidate, *args):
        calls.append(candidate)
        return original_fit(candidate, *args)

    monkeypatch.setattr(regression, "fit_predict_candidate", count_fits)
    predictions_path = tmp_path / "predictions.csv"

    results = final_evaluation.evaluate_authorized_final_test(
        config,
        split_config,
        selection,
        features,
        metadata,
        assignments,
        expected_latest_application="2020-06-30",
        predictions_path=predictions_path,
    )

    assert calls == [baseline]
    assert results["fitted_constant_days"] == 5.0
    assert results["selected_metrics"]["baseline_relative_mae_improvement_percent"] == 0
    assert results["split"]["latest_eligible_training_application"] == "2020-06-30"
    saved = pd.read_csv(predictions_path)
    assert list(saved.columns) == ["actual", "predicted"]
    assert saved["actual"].tolist() == [5, 15, 25, 35]
    assert saved["predicted"].tolist() == [5] * 4
    assert results["candidate_id"] == baseline.candidate_id
    assert results["counts"]["evaluation_labels"] == 4
    assert results["selected_metrics"]["mae_days"] >= 0
    assert {row["permit_category"] for row in results["permit_category_metrics"]} == {
        "A",
        "B",
    }


def synthetic_selection(config):
    candidate = regression.build_candidates(config)[0]
    return {
        "predictor_allowlist": config["predictors"]["allowlist"],
        "selected": regression.candidate_specification(candidate, config),
    }


@pytest.fixture
def final_cli_inputs(tmp_path, monkeypatch):
    config = regression.load_regression_config()
    args = final_evaluation.build_parser().parse_args([])
    for field in ("authorization", "model_selection", "output"):
        setattr(args, field, tmp_path / f"{field}.json")
    for field in ("features", "metadata", "assignments", "raw_csv", "predictions"):
        path = tmp_path / f"{field}.csv"
        if field != "predictions":
            path.write_bytes(field.encode())
        setattr(args, field, path)
    summary = {
        "reproducibility": {
            "feature_matrix_sha256": regression.sha256_file(args.features),
            "metadata_sha256": regression.sha256_file(args.metadata),
            "split_assignments_sha256": regression.sha256_file(args.assignments),
        },
        "snapshot": {
            "bytes": args.raw_csv.stat().st_size,
            "sha256": regression.sha256_file(args.raw_csv),
        },
    }
    args.phase2_summary = tmp_path / "phase2_summary.json"
    args.phase2_summary.write_text(json.dumps(summary), encoding="utf-8")
    selection = synthetic_selection(config)
    selection["configuration_sha256"] = regression.sha256_file(args.config)
    selection["approved_input_artifact_fingerprints"] = {
        **regression.verify_input_fingerprints(
            args.phase2_summary, args.features, args.metadata, args.assignments, args.raw_csv
        ),
        "feature_configuration_sha256": regression.sha256_file(args.feature_config),
        "split_configuration_sha256": regression.sha256_file(args.split_config),
    }

    def authorize():
        args.model_selection.write_text(json.dumps(selection), encoding="utf-8")
        args.authorization.write_text(
            json.dumps(
                {
                    "authorized": True,
                    "authorization_scope": final_evaluation.AUTHORIZATION_SCOPE,
                    "model_selection_sha256": regression.sha256_file(args.model_selection),
                    "configuration_sha256": regression.sha256_file(args.config),
                    "approved_by": "synthetic reviewer",
                    "approved_on": "2026-12-03",
                }
            ),
            encoding="utf-8",
        )

    def forbidden(*args, **kwargs):
        pytest.fail("Protected artifacts or modeling arrays were accessed")

    monkeypatch.setattr(regression, "read_and_validate_artifacts", forbidden)
    monkeypatch.setattr(regression, "_fold_arrays", forbidden)
    cli_args = [
        value
        for field, path in vars(args).items()
        for value in (f"--{field.replace('_', '-')}", str(path))
    ]
    return args, selection, summary, authorize, cli_args


def test_final_attempt_cannot_be_repeated_even_without_outputs(final_cli_inputs):
    args, _, _, authorize, _ = final_cli_inputs
    authorize()
    selection = final_evaluation.validate_final_authorization(
        args.authorization, args.model_selection, args.config
    )
    started = final_evaluation.claim_evaluation(args, selection)
    receipt = json.loads(args.authorization.with_suffix(".attempt.json").read_text())
    assert receipt["started_at_utc"] == started
    assert receipt["model_selection_sha256"] == selection["model_selection_sha256"]
    assert not args.output.exists()
    assert not args.predictions.exists()
    with pytest.raises(FileExistsError):
        final_evaluation.claim_evaluation(args, selection)


def test_latest_application_mismatch_stops_before_modeling_arrays(monkeypatch):
    config = regression.load_regression_config()
    metadata = synthetic_metadata()
    fold, assignments = synthetic_fold_and_assignments(metadata)
    fold["role"] = "protected_final_test"

    def forbidden(*args):
        pytest.fail("Modeling arrays were accessed before split reconciliation")

    monkeypatch.setattr(regression, "_fold_arrays", forbidden)
    with pytest.raises(ValueError, match="Latest eligible training application"):
        final_evaluation.evaluate_authorized_final_test(
            config,
            {"regression": {"folds": [fold]}},
            synthetic_selection(config),
            synthetic_features(),
            metadata,
            assignments,
            expected_latest_application="2020-07-01",
        )


def test_saved_prediction_reporting_checks_hash_and_error_direction(tmp_path):
    from src import phase3_final_reporting as reporting

    path = tmp_path / "predictions.csv"
    pd.DataFrame({"actual": [2, 5, 12], "predicted": [5, 5, 5]}).to_csv(path, index=False)
    results = {
        "local_predictions_sha256": regression.sha256_file(path),
        "counts": {"evaluation_labels": 3},
        "fitted_constant_days": 5,
    }
    rows = reporting.load_saved_predictions(path, results)
    errors = reporting.summarize_errors(rows)
    assert errors["mean_signed_error"] == pytest.approx(4 / 3)
    assert (
        errors["underpredictions"] == errors["overpredictions"] == errors["exact_predictions"] == 1
    )
    assert errors["absolute_error_quantiles"][0.5] == 3
    assert errors["absolute_error_quantiles"][1.0] == 7
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        reporting.load_saved_predictions(path, results)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_id", "unapproved-model"),
        ("model_family", "ridge"),
        ("configuration_id", "unapproved-configuration"),
        ("hyperparameters", {"alpha": 1}),
        ("target_scale", "log1p"),
        ("predictor_allowlist", ["PermitTypeDesc"]),
        ("preprocessing", {"type": "scaling"}),
        ("prediction_postprocessing", {"rounding_for_metrics": "integer"}),
        ("random_seed", 123),
    ],
)
def test_invalid_candidate_fails_before_protected_access(final_cli_inputs, field, value):
    _, selection, _, authorize, argv = final_cli_inputs
    selection["selected"][field] = value
    authorize()
    with pytest.raises(SystemExit, match="Frozen candidate"):
        final_evaluation.main(argv)


def test_invalid_candidate_fails_before_protected_masks(monkeypatch):
    config = regression.load_regression_config()
    selection = synthetic_selection(config)
    selection["predictor_allowlist"] = ["PermitTypeDesc"]

    def forbidden(*args):
        pytest.fail("Protected fold masks were accessed")

    monkeypatch.setattr(final_evaluation, "protected_fold_masks", forbidden)
    with pytest.raises(ValueError, match="top-level predictor allowlist"):
        final_evaluation.evaluate_authorized_final_test(config, {}, selection, None, None, None)


@pytest.mark.parametrize("file", ["model_selection", "config"])
def test_changed_authorized_bytes_fail_before_protected_access(final_cli_inputs, tmp_path, file):
    args, _, _, authorize, argv = final_cli_inputs
    if file == "config":
        changed_path = tmp_path / "regression.yaml"
        changed_path.write_bytes(args.config.read_bytes())
        args.config = changed_path
        argv[argv.index("--config") + 1] = str(changed_path)
    authorize()
    path = getattr(args, file)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="authorization is invalid"):
        final_evaluation.main(argv)


@pytest.mark.parametrize(
    ("artifact", "registry_key", "fingerprint"),
    [
        ("features", "feature_matrix_sha256", "features_sha256"),
        ("metadata", "metadata_sha256", "metadata_sha256"),
        ("assignments", "split_assignments_sha256", "assignments_sha256"),
        ("raw_csv", "sha256", "raw_csv_sha256"),
        ("phase2_summary", None, "phase2_summary_sha256"),
        ("feature_config", None, "feature_configuration_sha256"),
        ("split_config", None, "split_configuration_sha256"),
    ],
)
def test_frozen_fingerprints_fail_before_protected_access(
    final_cli_inputs, tmp_path, artifact, registry_key, fingerprint
):
    args, _, summary, authorize, argv = final_cli_inputs
    authorize()
    path = getattr(args, artifact)
    if artifact in {"feature_config", "split_config"}:
        copy = tmp_path / path.name
        copy.write_bytes(path.read_bytes())
        argv[argv.index(f"--{artifact.replace('_', '-')}") + 1] = str(copy)
        path = copy
    path.write_bytes(path.read_bytes() + b"\n")
    if registry_key:
        if artifact == "raw_csv":
            summary["snapshot"]["sha256"] = regression.sha256_file(path)
            summary["snapshot"]["bytes"] = path.stat().st_size
        else:
            summary["reproducibility"][registry_key] = regression.sha256_file(path)
        args.phase2_summary.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"Frozen input fingerprint mismatch:.*{fingerprint}"):
        final_evaluation.main(argv)


@pytest.mark.parametrize("actual", [[5.0], [5.0, 5.0]])
def test_undefined_r2_preserves_other_metrics_and_serializes_as_null(actual, tmp_path):
    metrics = regression.regression_metrics(np.asarray(actual), np.zeros(len(actual)))
    assert metrics["r2"] is None
    assert metrics["mae_days"] == metrics["rmse_days"] == 5.0
    assert regression._markdown_number(metrics["r2"]) == "N/A"
    path = tmp_path / "metrics.json"
    regression._atomic_json(metrics, path)
    assert '"r2": null' in path.read_text(encoding="utf-8")


def test_subgroup_coverage_includes_unlabeled_applications_and_missing_categories(tmp_path):
    config = regression.load_regression_config()
    metadata = synthetic_metadata()
    metadata.loc[4:7, "PermitTypeDesc"] = ["A", "A", "B", pd.NA]
    metadata.loc[[5, 7], "RegressionLabelWithin18m"] = False
    fold, assignments = synthetic_fold_and_assignments(metadata)
    fold["role"] = "protected_final_test"
    fold["expected_counts"]["evaluation_labels"] = 2
    results = final_evaluation.evaluate_authorized_final_test(
        config,
        {"regression": {"folds": [fold]}},
        synthetic_selection(config),
        synthetic_features(),
        metadata,
        assignments,
    )
    path = tmp_path / "metrics.json"
    regression._atomic_json(results, path)
    rows = json.loads(path.read_text(encoding="utf-8"))["permit_category_metrics"]
    by_category = {row["permit_category"]: row for row in rows}
    assert by_category["A"]["applications"] == 2
    assert by_category["A"]["labels"] == 1
    assert by_category["A"]["label_coverage"] == 0.5
    assert by_category["A"]["r2"] is None
    assert by_category["A"]["mae_days"] == by_category["A"]["rmse_days"] == 0.0
    assert by_category[None]["labels"] == by_category[None]["label_coverage"] == 0
    assert by_category[None]["mae_days"] is None
