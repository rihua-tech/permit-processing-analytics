import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src import phase3_regression as study1
from src import study2_data as data
from src import study2_development as development
from src import study2_holdout as holdout
from src import study2_models as models


@pytest.fixture
def config():
    return data.load_config()


def test_scope_filters_before_validating_outcomes(tmp_path):
    dates = ["2020-06-30", "2020-07-01", "2022-01-01", "2024-07-01", "2025-01-01"]
    ids = [f"p{i}" for i in range(len(dates))]
    metadata = pd.DataFrame(
        {
            "AppliedDate": dates,
            "PermitNum": ids,
            "feature_row_index": range(len(dates)),
            "IssuedDate": ["2021-12-30", "2020-07-01", "2023-07-01", "PROTECTED", "CONSUMED"],
            "DaysToIssuance": [548, 0, 546, "PROTECTED", "CONSUMED"],
            "PermitTypeDesc": ["T"] * len(dates),
            "ValidIssuance": [True, True, True, "PROTECTED", "CONSUMED"],
            "RegressionLabelWithin18m": [True, True, True, "PROTECTED", "CONSUMED"],
        }
    )
    features = pd.DataFrame(
        0, index=range(len(dates)), columns=study1.phase2_features.FEATURE_SET_A
    )
    assignments = pd.DataFrame({"feature_row_index": range(len(dates))})
    for role, values in zip(
        data.FOLD_ROLES, ([1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]), strict=True
    ):
        assignments[f"2022_h1__{role}"] = [*map(bool, values), "PROTECTED", "CONSUMED"]
    raw = pd.DataFrame(
        {
            "AppliedDate": dates,
            "PermitNum": ids,
            "PermitTypeMapped": "Building",
            "PermitTypeDesc": "T",
            "PermitClass": "C",
            "OriginalZip": "98103",
            "EstProjectCost": "0",
            "IssuedDate": "NEVER A PREDICTOR",
        }
    )
    paths = {}
    for kind, frame in (
        ("metadata", metadata),
        ("features", features),
        ("assignments", assignments),
        ("raw", raw),
    ):
        paths[f"{kind}_path"] = tmp_path / f"{kind}.csv"
        frame.to_csv(paths[f"{kind}_path"], index=False)
    population = data._read_population(
        "2020-07-01", "2022-01-01", "2022-06-30", ("2022_h1",), **paths
    )
    assert population.metadata["PermitNum"].tolist() == ids[:3]
    fold = data.make_fold(
        population,
        {
            "id": "2022_h1",
            "origin": "2022-01-01",
            "evaluation_start_inclusive": "2022-01-01",
            "evaluation_end_inclusive": "2022-06-30",
            "latest_eligible_training_application": "2020-06-30",
            "frozen_training_label_count": 1,
            "frozen_scored_label_count": 1,
        },
        reconcile=True,
    )
    assert fold.y_train.tolist() == [548.0]
    assert fold.y_evaluation.tolist() == [546.0]
    assert "IssuedDate" not in fold.x_evaluation


def test_type_median_support_threshold_and_global_fallback():
    frame = pd.DataFrame({"PermitTypeDesc": ["A"] * 30 + ["B"] * 29 + [""]})
    model = models.HistoricalMedian(30).fit(frame, np.array([2] * 30 + [10] * 30))
    scored = pd.DataFrame({"PermitTypeDesc": [" A ", "B", "C", None]})
    assert model.predict(scored).tolist() == [2, 6, 6, 6]
    assert (
        models.HistoricalMedian().fit(frame, np.arange(60)).predict(scored).tolist() == [29.5] * 4
    )


def test_attribute_category_transform_reserves_buckets_and_ignores_evaluation_support():
    fit = pd.DataFrame(
        {
            "PermitTypeDesc": ["Other"] * 30 + ["rare"],
            "PermitClass": ["A"] * 31,
            "OriginalZip": ["98103"] * 31,
        }
    )
    encoder = models.PermitCategories(30, r"[0-9]{5}").fit(fit)
    score = pd.DataFrame(
        {
            "PermitTypeDesc": ["Other", "rare", "unseen", None],
            "PermitClass": ["A"] * 4,
            "OriginalZip": [" 98103 ", "98103-1234", "98104", ""],
        }
    )
    result = encoder.transform(score)
    assert result[:, :3].tolist() == [[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]]
    assert result[:, -3:].tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0]]
    assert encoder.supported_["PermitTypeDesc"] == {"Other"}


def test_cost_preprocessing_preserves_zero_and_uses_fold_local_imputation():
    fit = pd.DataFrame({"EstProjectCost": ["0", "1,000", "-20", "Inf", "NaN", ""]})
    scored = pd.DataFrame({"EstProjectCost": ["0", "", "500000"]})
    cost = models.ProjectCost(False, 0).fit(fit)
    median = np.log1p(1000) / 2
    np.testing.assert_allclose(cost.transform(scored), [[0, 0], [median, 1], [np.log1p(500000), 0]])
    all_missing = models.ProjectCost(True, 0).fit(fit.iloc[2:])
    np.testing.assert_allclose(all_missing.transform(scored)[:, 1], [0, 1, 0])
    assert all_missing.median_ == 0 and all_missing.scaler_.mean_.tolist() == [0]
    with pytest.raises(ValueError, match="parse failures"):
        cost.transform(pd.DataFrame({"EstProjectCost": ["unexpected"]}))


def _selection_row(candidate, h1, h2):
    return asdict(candidate) | {
        "mean_mae_days": (h1 + h2) / 2,
        "fold_metrics": {"2022_h1": {"mae_days": h1}, "2022_h2": {"mae_days": h2}},
    }


def test_selection_enforces_both_wins_two_percent_and_exact_tie_rule(config):
    g, t, raw, log, later, *_ = models.candidates(config)
    diagnostic = models.candidates(config)[-1]
    rows = [
        _selection_row(g, 101, 101),
        _selection_row(t, 100, 100),
        _selection_row(raw, 98, 98),
        _selection_row(log, 98, 98),
        _selection_row(later, 98, 98),
        _selection_row(diagnostic, 1, 1),
    ]
    choice = models.select(config, rows)
    assert choice["strongest_baseline_id"] == t.id
    assert choice["selected_id"] == raw.id
    assert choice["comparisons_to_strongest_baseline"][raw.id]["relative_improvement"] == 0.02
    assert diagnostic.id not in choice["qualifying_ml_ids"]
    rows[2:] = [_selection_row(raw, 90, 100), _selection_row(log, 99, 99)]
    assert models.select(config, rows)["selected_id"] == t.id
    assert (
        models.select(config, [_selection_row(t, 0, 0), _selection_row(g, 0, 0)])["selected_id"]
        == g.id
    )


def _fold(config):
    frame = pd.DataFrame(
        {
            **{name: np.arange(35) % 3 for name in config["predictors"]["set_a"]},
            "PermitTypeDesc": ["A"] * 35,
            "PermitClass": ["C"] * 35,
            "OriginalZip": ["98103"] * 35,
            "EstProjectCost": [str(i * 100) for i in range(35)],
        }
    )
    return data.Fold(
        frame.iloc[:30].copy(),
        np.arange(30.0),
        frame.iloc[30:].reset_index(drop=True),
        np.arange(5.0),
        pd.DataFrame(
            {
                "PermitTypeDesc": ["A", "A", "A", "A", "A", ""],
                "RegressionLabelWithin18m": [True, True, True, True, True, False],
            }
        ),
        {
            "training_application": 30,
            "training_label": 30,
            "evaluation_application": 6,
            "evaluation_label": 5,
        },
    )


def test_holdout_requires_authorization_before_reads(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Unauthorized path read protected data")

    monkeypatch.setattr(holdout, "_load_holdout_population", forbidden)
    monkeypatch.setattr(data, "verify_input_fingerprints", forbidden)
    with pytest.raises(PermissionError, match="authorization is absent"):
        holdout.run_authorized(tmp_path / "missing.json")


def _authorization_fixture(config, candidate, tmp_path):
    inputs = {"raw_csv_sha256": "synthetic"}
    code = {development.EVALUATOR: "code", "src/study2_data.py": "helpers"}
    split = development.split_fingerprint(config)
    selection = {
        "label": data.LABEL,
        "methodology_commit": data.METHODOLOGY_COMMIT,
        "status": "pending_independent_development_review",
        "amendment_sha256": data.AMENDMENT_SHA256,
        "configuration_sha256": data.CONFIG_SHA256,
        "split_definition_sha256": split,
        "input_fingerprints": inputs,
        "project_source_sha256": code,
        "dependency_versions": study1.dependency_versions(),
        "selected_specification": development.specification(config, candidate),
        "selection": {"selected_id": candidate.id},
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    auth = {
        "authorized": True,
        "one_time_scope": holdout.SCOPE,
        "owner": "Synthetic Owner",
        "approval_date": "2026-12-04",
        "independent_development_review": "Synthetic review",
        "permutation_diagnostic_scoring": True,
        "fingerprints": {
            "approved_amendment": data.AMENDMENT_SHA256,
            "candidate_configuration": data.CONFIG_SHA256,
            "split_definition": split,
            "selection_specification": study1.sha256_file(selection_path),
            "input_artifacts": inputs,
            "evaluator_entry_point": "code",
            "evaluator_project_helper_modules": {"src/study2_data.py": "helpers"},
        },
    }
    return auth, selection_path, inputs, code


def test_holdout_rejects_changed_evaluator_or_missing_diagnostic_scope(config, tmp_path):
    candidate = models.candidates(config)[2]
    auth, selection, inputs, code = _authorization_fixture(config, candidate, tmp_path)
    with pytest.raises(PermissionError, match="fingerprint mismatch"):
        holdout.verify_authorized_selection(
            config, auth, selection, inputs, code | {development.EVALUATOR: "changed"}
        )
    auth["permutation_diagnostic_scoring"] = False
    with pytest.raises(PermissionError, match="permutation scoring authorization"):
        holdout.verify_authorized_selection(config, auth, selection, inputs, code)


def test_synthetic_holdout_writes_receipt_before_load_and_cannot_repeat(
    config, tmp_path, monkeypatch
):
    selected = models.candidates(config)[2]
    auth, selection, inputs, code = _authorization_fixture(config, selected, tmp_path)
    authorization, attempt = tmp_path / "authorization.json", tmp_path / "attempt.json"
    predictions, output = tmp_path / "predictions.csv", tmp_path / "metrics.json"
    authorization.write_text(json.dumps(auth), encoding="utf-8")
    monkeypatch.setattr(data, "load_config", lambda: config)
    monkeypatch.setattr(data, "verify_input_fingerprints", lambda: inputs)
    monkeypatch.setattr(development, "source_fingerprints", lambda: code)
    monkeypatch.setattr(data, "make_fold", lambda *args, **kwargs: _fold(config))
    calls = []

    def load(_):
        assert attempt.exists()
        calls.append("load")

    def score(*args):
        calls.append(args[1].id)
        return original(*args)

    original = models.fit_candidate
    monkeypatch.setattr(holdout, "_load_holdout_population", load)
    monkeypatch.setattr(models, "fit_candidate", score)
    paths = dict(
        selection_path=selection,
        attempt_path=attempt,
        predictions_path=predictions,
        output_path=output,
    )
    holdout.run_authorized(authorization, **paths)
    assert calls == ["load", selected.id, *models.BASELINES]
    result = json.loads(output.read_text(encoding="utf-8"))
    assert len(result["permutation_importance"]) == 12
    assert all(
        set(row) == {"predictor", "mean_mae_increase_days", "std_mae_increase_days"}
        for row in result["permutation_importance"]
    )
    assert result["coverage"] == 5 / 6
    assert result["category_metrics"][-1]["qualifying_labels"] == 0
    assert len(pd.read_csv(predictions)) == 5
    with pytest.raises(FileExistsError, match="already exists"):
        holdout.run_authorized(authorization, **paths)
    assert calls == ["load", selected.id, *models.BASELINES]


def test_synthetic_holdout_deduplicates_selected_baseline(config, monkeypatch):
    selected = models.candidates(config)[1]
    calls = []
    original = models.fit_candidate

    def score(*args):
        calls.append(args[1].id)
        return original(*args)

    monkeypatch.setattr(models, "fit_candidate", score)
    result, _ = holdout.evaluate_fold(config, selected, _fold(config))
    assert len(calls) == 2 and set(calls) == set(models.BASELINES)
    assert result["permutation_importance"] == "Not Applicable"
