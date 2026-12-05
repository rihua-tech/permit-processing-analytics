from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src import phase4_final_evaluation as final_evaluation
from src import phase4_forecasting as forecasting


def synthetic_config() -> dict:
    config = copy.deepcopy(forecasting.load_forecasting_config())
    for option in config["models"]["xgboost_configurations"]:
        option["parameters"]["n_estimators"] = 5
    return config


def synthetic_counts(start: str = "2019-01-13", end: str = "2025-12-28") -> pd.Series:
    index = pd.date_range(start, end, freq="W-SUN")
    values = 90 + (np.arange(len(index)) % 17) + 8 * np.sin(np.arange(len(index)) / 8)
    return pd.Series(np.rint(values).astype(int), index=index, name="actual")


def test_complete_week_counts_retains_zero_weeks_and_sunday_labels():
    dates = pd.Series(
        pd.to_datetime(
            [
                "2024-01-01",
                "2024-01-01",
                "2024-01-07",
                "2024-01-15",
            ]
        )
    )
    counts = forecasting.complete_week_counts(
        dates, pd.Timestamp("2024-01-07"), pd.Timestamp("2024-01-21")
    )
    assert counts.to_dict() == {
        pd.Timestamp("2024-01-07"): 3,
        pd.Timestamp("2024-01-14"): 0,
        pd.Timestamp("2024-01-21"): 1,
    }
    assert all(index.dayofweek == 6 for index in counts.index)


def test_read_events_filters_protected_dates_before_aggregation(tmp_path):
    path = tmp_path / "cleaned.csv"
    pd.DataFrame(
        {
            "AppliedDate": ["2024-12-29", "2025-01-05", "2024-12-29"],
            "ForecastingBuildingEvent": [True, True, False],
        }
    ).to_csv(path, index=False)
    dates = forecasting.read_building_application_dates(
        path,
        earliest_week_end=pd.Timestamp("2024-12-29"),
        latest_week_end=pd.Timestamp("2024-12-29"),
        chunksize=1,
    )
    assert dates.tolist() == [pd.Timestamp("2024-12-29")]


def test_lags_and_rolling_means_exclude_target_and_future():
    index = pd.date_range("2023-01-01", periods=60, freq="W-SUN")
    counts = pd.Series(np.arange(60), index=index, name="actual")
    features = forecasting.build_feature_frame(counts)
    target = index[55]
    assert features.at[target, "lag_1"] == counts.iloc[54]
    assert features.at[target, "lag_2"] == counts.iloc[53]
    assert features.at[target, "lag_4"] == counts.iloc[51]
    assert features.at[target, "lag_52"] == counts.iloc[3]
    assert features.at[target, "rolling_mean_4"] == pytest.approx(counts.iloc[51:55].mean())
    assert features.at[target, "rolling_mean_13"] == pytest.approx(counts.iloc[42:55].mean())

    changed = counts.copy()
    changed.loc[target:] = 999_999
    changed_features = forecasting.build_feature_frame(changed)
    historical_columns = [
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_52",
        "rolling_mean_4",
        "rolling_mean_8",
        "rolling_mean_13",
    ]
    pd.testing.assert_series_equal(
        features.loc[target, historical_columns],
        changed_features.loc[target, historical_columns],
    )


def test_locked_temporal_boundaries_have_identical_week_sets():
    config = forecasting.load_forecasting_config()
    training = forecasting._week_range(config, "initial_training_week_ends")
    development = forecasting._week_range(config, "rolling_development_week_ends")
    protected = forecasting._week_range(config, "protected_final_test_week_ends")
    assert len(training) == 208
    assert len(development) == len(protected) == 52
    assert training.min() == pd.Timestamp("2020-01-12")
    assert training.max() == pd.Timestamp("2023-12-31")
    assert development.min() == pd.Timestamp("2024-01-07")
    assert development.max() == pd.Timestamp("2024-12-29")
    assert protected.min() == pd.Timestamp("2025-01-05")
    assert protected.max() == pd.Timestamp("2025-12-28")
    assert training.intersection(development).empty
    assert development.intersection(protected).empty


def test_metrics_use_unrounded_forecasts_and_actual_minus_predicted_bias():
    index = pd.date_range("2024-01-07", periods=3, freq="W-SUN")
    actual = pd.Series([10.0, 20.0, 30.0], index=index)
    predicted = pd.Series([8.5, 21.5, 25.25], index=index)
    metrics = forecasting.forecast_metrics(actual, predicted, peak_threshold=20)
    assert metrics["mae"] == pytest.approx((1.5 + 1.5 + 4.75) / 3)
    assert metrics["wape"] == pytest.approx((1.5 + 1.5 + 4.75) / 60)
    assert metrics["bias_actual_minus_predicted"] == pytest.approx((1.5 - 1.5 + 4.75) / 3)
    assert metrics["peak_weeks"] == 2
    assert metrics["peak_underprediction_rate"] == 0.5


def test_weekly_xgboost_refits_with_expanding_history_only(monkeypatch):
    config = synthetic_config()
    features = forecasting.build_feature_frame(synthetic_counts(end="2024-12-29"))
    target_weeks = forecasting._week_range(config, "rolling_development_week_ends")
    candidate = next(
        item
        for item in forecasting.build_candidates(config)
        if item.candidate_id == "xgboost_A__conservative"
    )
    latest_training_weeks = []

    class RecordingEstimator:
        def fit(self, x, y):
            latest_training_weeks.append(x.index.max())
            self.value = float(np.mean(y))
            return self

        def predict(self, x):
            return np.full(len(x), self.value)

    monkeypatch.setattr(
        forecasting, "_make_estimator", lambda candidate, config: RecordingEstimator()
    )
    predicted = forecasting.rolling_predictions(features, target_weeks, candidate, config)
    assert len(predicted) == 52
    assert latest_training_weeks == [week - pd.Timedelta(days=7) for week in target_weeks]


def test_development_uses_identical_weeks_for_all_candidates():
    config = synthetic_config()
    features = forecasting.build_feature_frame(synthetic_counts(end="2024-12-29"))
    results, predictions = forecasting.run_development(features, config)
    expected = forecasting._week_range(config, "rolling_development_week_ends")
    assert len(results["candidates"]) == 8
    assert all(series.index.equals(expected) for series in predictions.values())
    assert all(row["metrics"]["weeks"] == 52 for row in results["candidates"])
    assert results["scope"]["protected_2025_outcomes_accessed"] is False
    assert results["selected_candidate_id"] in predictions


def test_final_authorization_fails_before_protected_access(tmp_path, monkeypatch):
    authorization = tmp_path / "authorization.json"
    authorization.write_text(json.dumps({"authorized": False}), encoding="utf-8")
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")

    def forbidden(*args, **kwargs):
        pytest.fail("Protected inputs were accessed before authorization validation")

    monkeypatch.setattr(forecasting, "verify_development_inputs", forbidden)
    monkeypatch.setattr(forecasting, "read_building_application_dates", forbidden)
    with pytest.raises(SystemExit, match="authorization is invalid"):
        final_evaluation.main(
            [
                "--authorization",
                str(authorization),
                "--selection",
                str(selection),
                "--config",
                str(forecasting.DEFAULT_CONFIG_PATH),
            ]
        )


def test_final_evaluation_implementation_runs_on_synthetic_series_only():
    config = synthetic_config()
    features = forecasting.build_feature_frame(synthetic_counts())
    candidate = next(
        item
        for item in forecasting.build_candidates(config)
        if item.candidate_id == "xgboost_A__conservative"
    )
    selection = {
        "selected_candidate_id": candidate.candidate_id,
        "peak_week_definition": {"threshold_applications": 105},
    }
    results, predictions = final_evaluation.evaluate_final_series(features, config, selection)
    assert results["week_ends"] == ["2025-01-05", "2025-12-28"]
    assert len(predictions) == 52
    assert list(predictions.columns) == [
        "actual",
        "naive",
        "seasonal_naive",
        candidate.candidate_id,
    ]


def test_final_attempt_receipt_is_one_time(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    attempt = tmp_path / "attempt.json"
    output = tmp_path / "output.json"
    predictions = tmp_path / "predictions.csv"
    started = final_evaluation.claim_final_attempt(attempt, output, predictions, selection)
    receipt = json.loads(attempt.read_text(encoding="utf-8"))
    assert receipt["started_at_utc"] == started
    with pytest.raises(FileExistsError):
        final_evaluation.claim_final_attempt(attempt, output, predictions, selection)
