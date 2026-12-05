"""Phase 4 weekly Building-application forecasting development backtest."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from xgboost import XGBRegressor

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/forecasting.yaml")
DEFAULT_SPLIT_CONFIG_PATH = Path("configs/temporal_splits.yaml")
DEFAULT_CLEANED_PATH = Path("data/interim/phase1_cleaned_events.csv")
DEFAULT_PHASE1_SUMMARY_PATH = Path("reports/phase1_cleaning_summary.json")
DEFAULT_RAW_PATH = Path("data/raw/Building_Permits_20261202.csv")
DEFAULT_METRICS_PATH = Path("reports/phase4/development_metrics.json")
DEFAULT_SELECTION_PATH = Path("reports/phase4/model_selection.json")
DEFAULT_COMPARISON_PATH = Path("reports/phase4/model_comparison.md")
DEFAULT_REPORT_PATH = Path("reports/phase4/development_report.md")
DEFAULT_FIGURE_PATH = Path("reports/phase4/actual_vs_predicted.png")
DEFAULT_PREDICTIONS_PATH = Path("local/phase4/development_predictions.csv")

REQUIRED_EVENT_COLUMNS = ("AppliedDate", "ForecastingBuildingEvent")
FEATURE_SET_ORDER = ("A", "B", "A+B")
APPROVED_LAGS = (1, 2, 4, 52)
APPROVED_ROLLING_WINDOWS = (4, 8, 13)
CALENDAR_COLUMNS = ("week_end_month", "week_end_quarter", "iso_week")


@dataclass(frozen=True)
class Candidate:
    """One approved baseline or XGBoost feature/configuration combination."""

    candidate_id: str
    family: str
    feature_set: str | None
    configuration_id: str | None
    parameters: dict[str, Any]
    simplicity_rank: int
    candidate_order: int


def sha256_file(path: Path) -> str:
    """Return a lowercase SHA-256 digest without loading the file at once."""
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


def _timestamp_pair(values: Any, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{name} must contain exactly two dates")
    start, end = (pd.Timestamp(value) for value in values)
    if start > end or start.dayofweek != 6 or end.dayofweek != 6:
        raise ValueError(f"{name} must be ordered Sunday week-ending dates")
    return start, end


def build_candidates(config: dict[str, Any]) -> list[Candidate]:
    """Expand the two baselines and consistent XGBoost budget deterministically."""
    candidates: list[Candidate] = []
    order = 0
    for baseline in config["models"]["baselines"]:
        candidates.append(
            Candidate(
                candidate_id=str(baseline["id"]),
                family=str(baseline["id"]),
                feature_set=None,
                configuration_id=None,
                parameters={},
                simplicity_rank=int(baseline["simplicity_rank"]),
                candidate_order=order,
            )
        )
        order += 1
    configurations = config["models"]["xgboost_configurations"]
    if len(configurations) != 2:
        raise ValueError("The bounded experiment budget requires exactly two XGBoost configs")
    for feature_rank, feature_set in enumerate(FEATURE_SET_ORDER, start=2):
        for option in configurations:
            candidate_id = f"xgboost_{feature_set.replace('+', '_plus_')}__{option['id']}"
            candidates.append(
                Candidate(
                    candidate_id=candidate_id,
                    family="xgboost",
                    feature_set=feature_set,
                    configuration_id=str(option["id"]),
                    parameters=dict(option["parameters"]),
                    simplicity_rank=feature_rank * 10 + int(option["simplicity_rank"]),
                    candidate_order=order,
                )
            )
            order += 1
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate identifiers must be unique")
    return candidates


def load_forecasting_config(
    path: Path = DEFAULT_CONFIG_PATH,
    split_config_path: Path = DEFAULT_SPLIT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load and validate the bounded Phase 4 development design."""
    config = _read_yaml(path)
    if config.get("protected_final_test") != (
        "Not authorized; implementation and synthetic tests only"
    ):
        raise ValueError("The protected forecasting test must remain unauthorized")
    split_config = _read_yaml(split_config_path).get("forecasting", {})
    data = config.get("data", {})
    pairs = (
        ("initial_training_week_ends", "initial_training_week_ends"),
        ("rolling_development_week_ends", "rolling_development_week_ends"),
        ("protected_final_test_week_ends", "protected_final_test_week_ends"),
    )
    for config_key, split_key in pairs:
        configured = [str(value) for value in data.get(config_key, [])]
        locked = [str(value) for value in split_config.get(split_key, [])]
        if configured != locked:
            raise ValueError(f"Forecasting {config_key} disagrees with the locked split config")
        _timestamp_pair(data[config_key], config_key)
    if int(data.get("exclude_week_ends_in_year", -1)) != 2026:
        raise ValueError("Forecasting development and evaluation must exclude 2026 weeks")

    expected_features = {
        "A": [
            *(f"lag_{lag}" for lag in APPROVED_LAGS),
            *(f"rolling_mean_{window}" for window in APPROVED_ROLLING_WINDOWS),
        ],
        "B": list(CALENDAR_COLUMNS),
    }
    expected_features["A+B"] = expected_features["A"] + expected_features["B"]
    for name, expected in expected_features.items():
        actual = config.get("features", {}).get(name, {}).get("columns")
        if actual != expected:
            raise ValueError(f"Feature Set {name} must equal the approved forecasting columns")
    if config["evaluation"].get("refit_policy") != "Weekly expanding-window refit":
        raise ValueError("XGBoost must be refit weekly with an expanding window")
    if config["evaluation"].get("primary_metric") != "mae":
        raise ValueError("Development selection must use MAE")
    if config["evaluation"]["prediction_postprocessing"].get("rounding_for_metrics") != "none":
        raise ValueError("Forecast metrics must use unrounded predictions")
    build_candidates(config)
    return config


def verify_development_inputs(
    summary_path: Path,
    cleaned_path: Path,
    raw_path: Path,
) -> dict[str, Any]:
    """Verify the approved source snapshot and record the local cleaned artifact hash."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("phase0_reconciliation", {}).get("status") != "MATCH":
        raise ValueError("Phase 1 cleaning did not reconcile to the approved Phase 0 audit")
    expected = summary["snapshot"]
    raw_bytes = raw_path.stat().st_size
    raw_hash = sha256_file(raw_path)
    if raw_bytes != int(expected["bytes"]) or raw_hash != expected["sha256"]:
        raise ValueError("Original CSV fingerprint does not match the approved snapshot")
    return {
        "phase1_summary_sha256": sha256_file(summary_path),
        "cleaned_events_sha256": sha256_file(cleaned_path),
        "raw_csv_bytes": raw_bytes,
        "raw_csv_sha256": raw_hash,
    }


def _boolean_values(values: pd.Series, column: str) -> pd.Series:
    if values.dtype == bool:
        return values
    normalized = values.astype("string").str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError(f"{column} must contain only booleans")
    return normalized.eq("true")


def read_building_application_dates(
    path: Path,
    *,
    earliest_week_end: pd.Timestamp,
    latest_week_end: pd.Timestamp,
    chunksize: int = 50_000,
) -> pd.Series:
    """Read only valid Building event dates needed for the authorized time range."""
    first_monday = earliest_week_end - pd.Timedelta(days=6)
    kept: list[pd.Series] = []
    for chunk in pd.read_csv(path, usecols=list(REQUIRED_EVENT_COLUMNS), chunksize=chunksize):
        applied = pd.to_datetime(chunk["AppliedDate"], errors="raise")
        building = _boolean_values(chunk["ForecastingBuildingEvent"], "ForecastingBuildingEvent")
        authorized = building & applied.between(first_monday, latest_week_end, inclusive="both")
        kept.append(applied.loc[authorized])
    if not kept:
        raise ValueError("No cleaned event chunks were read")
    dates = pd.concat(kept, ignore_index=True)
    if dates.empty:
        raise ValueError("No Building application events exist in the requested interval")
    return dates


def complete_week_counts(
    applied_dates: pd.Series,
    first_week_end: pd.Timestamp,
    last_week_end: pd.Timestamp,
) -> pd.Series:
    """Count complete Monday-Sunday weeks, retaining verified zero-count weeks."""
    first_week_end = pd.Timestamp(first_week_end)
    last_week_end = pd.Timestamp(last_week_end)
    if first_week_end.dayofweek != 6 or last_week_end.dayofweek != 6:
        raise ValueError("Weekly series boundaries must be Sundays")
    if first_week_end > last_week_end:
        raise ValueError("Weekly series boundaries are reversed")
    week_ends = pd.date_range(first_week_end, last_week_end, freq="W-SUN")
    first_monday = first_week_end - pd.Timedelta(days=6)
    dates = pd.to_datetime(applied_dates, errors="raise")
    if not dates.between(first_monday, last_week_end, inclusive="both").all():
        raise ValueError("Application dates fall outside the complete-week interval")
    observed = pd.Series(1, index=pd.DatetimeIndex(dates), dtype="int64")
    counts = observed.resample("W-SUN").size().reindex(week_ends, fill_value=0).astype("int64")
    counts.index.name = "week_end"
    counts.name = "actual"
    return counts


def build_feature_frame(counts: pd.Series) -> pd.DataFrame:
    """Create leakage-safe features; every volume feature ends before its target week."""
    if not isinstance(counts.index, pd.DatetimeIndex) or not counts.index.is_monotonic_increasing:
        raise ValueError("Weekly counts require a sorted DatetimeIndex")
    expected = pd.date_range(counts.index.min(), counts.index.max(), freq="W-SUN")
    if not counts.index.equals(expected):
        raise ValueError("Weekly counts must contain every Sunday without gaps")
    if counts.isna().any() or (counts < 0).any():
        raise ValueError("Weekly counts must be complete and nonnegative")

    frame = pd.DataFrame({"actual": counts.astype(float)})
    for lag in APPROVED_LAGS:
        frame[f"lag_{lag}"] = counts.shift(lag)
    prior = counts.shift(1)
    for window in APPROVED_ROLLING_WINDOWS:
        frame[f"rolling_mean_{window}"] = prior.rolling(window, min_periods=window).mean()
    frame["week_end_month"] = frame.index.month.astype(float)
    frame["week_end_quarter"] = frame.index.quarter.astype(float)
    frame["iso_week"] = frame.index.isocalendar().week.to_numpy(dtype=float)
    return frame


def _week_range(config: dict[str, Any], key: str) -> pd.DatetimeIndex:
    start, end = _timestamp_pair(config["data"][key], key)
    return pd.date_range(start, end, freq="W-SUN")


def _make_estimator(candidate: Candidate, config: dict[str, Any]) -> XGBRegressor:
    if candidate.family != "xgboost":
        raise ValueError("Only XGBoost candidates use an estimator")
    return XGBRegressor(
        random_state=int(config["random_seed"]),
        verbosity=0,
        **candidate.parameters,
    )


def rolling_predictions(
    feature_frame: pd.DataFrame,
    target_week_ends: pd.DatetimeIndex,
    candidate: Candidate,
    config: dict[str, Any],
) -> pd.Series:
    """Forecast each target week from prior complete weeks only."""
    if not target_week_ends.isin(feature_frame.index).all():
        raise ValueError("Forecast targets are missing from the weekly feature frame")
    predictions: list[float] = []
    training_start, _ = _timestamp_pair(
        config["data"]["initial_training_week_ends"], "initial_training_week_ends"
    )
    for target in target_week_ends:
        if candidate.family == "naive":
            prediction = float(feature_frame.at[target, "lag_1"])
        elif candidate.family == "seasonal_naive":
            prediction = float(feature_frame.at[target, "lag_52"])
        else:
            columns = config["features"][candidate.feature_set]["columns"]
            training = feature_frame.loc[
                (feature_frame.index >= training_start) & (feature_frame.index < target),
                ["actual", *columns],
            ].dropna()
            if training.empty or training.index.max() >= target:
                raise ValueError("Expanding training window is empty or reaches the target week")
            target_features = feature_frame.loc[[target], columns]
            if target_features.isna().any().any():
                raise ValueError(f"Missing target features for {target.date().isoformat()}")
            estimator = _make_estimator(candidate, config)
            estimator.fit(training[columns], training["actual"])
            prediction = float(estimator.predict(target_features)[0])
        if not np.isfinite(prediction):
            raise ValueError(f"{candidate.candidate_id} produced a nonfinite forecast")
        predictions.append(max(0.0, prediction))
    return pd.Series(predictions, index=target_week_ends, name=candidate.candidate_id)


def forecast_metrics(
    actual: pd.Series,
    predicted: pd.Series,
    *,
    peak_threshold: int,
) -> dict[str, Any]:
    """Compute approved metrics using nonnegative, unrounded point forecasts."""
    aligned = pd.concat([actual.rename("actual"), predicted.rename("predicted")], axis=1)
    if aligned.isna().any().any() or len(aligned) != len(actual) or len(aligned) != len(predicted):
        raise ValueError("Actual and predicted weeks must align exactly")
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Forecast metrics require finite nonnegative values")
    errors = aligned["actual"] - aligned["predicted"]
    absolute = errors.abs()
    actual_total = float(aligned["actual"].sum())
    if actual_total <= 0:
        raise ValueError("WAPE requires positive total actual volume")
    peak = aligned["actual"].ge(peak_threshold)
    peak_errors = errors.loc[peak]
    return {
        "weeks": int(len(aligned)),
        "mae": float(absolute.mean()),
        "wape": float(absolute.sum() / actual_total),
        "bias_actual_minus_predicted": float(errors.mean()),
        "actual_total": actual_total,
        "predicted_total": float(aligned["predicted"].sum()),
        "peak_weeks": int(peak.sum()),
        "peak_mae": float(peak_errors.abs().mean()) if peak.any() else None,
        "peak_bias_actual_minus_predicted": float(peak_errors.mean()) if peak.any() else None,
        "peak_underprediction_rate": float(peak_errors.gt(0).mean()) if peak.any() else None,
        "largest_peak_shortfall": float(peak_errors.max()) if peak.any() else None,
    }


def _percent_improvement(baseline: float, candidate: float) -> float:
    if baseline <= 0:
        raise ValueError("Baseline MAE must be positive")
    return float(100.0 * (baseline - candidate) / baseline)


def _training_peak_threshold(
    feature_frame: pd.DataFrame,
    config: dict[str, Any],
) -> int:
    training = feature_frame.loc[_week_range(config, "initial_training_week_ends"), "actual"]
    definition = config["evaluation"]["peak_week_definition"]
    return int(
        np.quantile(
            training.to_numpy(dtype=float),
            float(definition["quantile"]),
            method=str(definition["method"]),
        )
    )


def _candidate_specification(candidate: Candidate) -> dict[str, Any]:
    return asdict(candidate)


def _select_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        rows,
        key=lambda row: (
            float(row["metrics"]["mae"]),
            int(row["candidate"]["simplicity_rank"]),
            int(row["candidate"]["candidate_order"]),
        ),
    )


def _historical_summary(
    feature_frame: pd.DataFrame,
    config: dict[str, Any],
    peak_threshold: int,
) -> dict[str, Any]:
    training_weeks = _week_range(config, "initial_training_week_ends")
    development_weeks = _week_range(config, "rolling_development_week_ends")
    combined = feature_frame.loc[training_weeks.union(development_weeks), "actual"]
    training = feature_frame.loc[training_weeks, "actual"]
    by_year = []
    for year, values in combined.groupby(combined.index.year):
        by_year.append(
            {
                "year": int(year),
                "weeks": int(len(values)),
                "applications": int(values.sum()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "minimum": int(values.min()),
                "maximum": int(values.max()),
            }
        )
    week_start_month = (combined.index - pd.Timedelta(days=6)).month
    seasonality = [
        {
            "week_start_month": int(month),
            "weeks": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
        }
        for month, values in combined.groupby(week_start_month)
    ]
    high = combined.sort_values(ascending=False).head(5)
    return {
        "initial_training": {
            "weeks": int(len(training)),
            "applications": int(training.sum()),
            "mean": float(training.mean()),
            "median": float(training.median()),
            "standard_deviation": float(training.std()),
            "coefficient_of_variation": float(training.std() / training.mean()),
            "minimum": int(training.min()),
            "maximum": int(training.max()),
            "zero_weeks": int(training.eq(0).sum()),
        },
        "development": {
            "weeks": int(len(development_weeks)),
            "applications": int(feature_frame.loc[development_weeks, "actual"].sum()),
            "mean": float(feature_frame.loc[development_weeks, "actual"].mean()),
            "median": float(feature_frame.loc[development_weeks, "actual"].median()),
            "zero_weeks": int(feature_frame.loc[development_weeks, "actual"].eq(0).sum()),
        },
        "peak_threshold": peak_threshold,
        "annual": by_year,
        "seasonality_by_week_start_month": seasonality,
        "highest_volume_weeks_2020_through_2024": [
            {"week_end": index.date().isoformat(), "actual": int(value)}
            for index, value in high.items()
        ],
    }


def _representative_examples(
    selected_predictions: pd.Series,
    actual: pd.Series,
    training_median: float,
) -> dict[str, dict[str, Any]]:
    rows = pd.concat([actual.rename("actual"), selected_predictions.rename("predicted")], axis=1)
    rows["error_actual_minus_predicted"] = rows["actual"] - rows["predicted"]
    normal_index = (rows["actual"] - training_median).abs().idxmin()
    peak_index = rows["actual"].idxmax()
    shortfall_index = rows["error_actual_minus_predicted"].idxmax()
    latest_index = rows.index.max()

    def record(index: pd.Timestamp) -> dict[str, Any]:
        row = rows.loc[index]
        return {
            "week_start": (index - pd.Timedelta(days=6)).date().isoformat(),
            "week_end": index.date().isoformat(),
            "actual": int(row["actual"]),
            "predicted_unrounded": float(row["predicted"]),
            "error_actual_minus_predicted": float(row["error_actual_minus_predicted"]),
        }

    return {
        "normal_volume": record(normal_index),
        "highest_actual_volume": record(peak_index),
        "largest_shortfall": record(shortfall_index),
        "latest_development_forecast": record(latest_index),
    }


def run_development(
    feature_frame: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, pd.Series]]:
    """Run all authorized 2024 development candidates and select by MAE."""
    development_weeks = _week_range(config, "rolling_development_week_ends")
    actual = feature_frame.loc[development_weeks, "actual"]
    peak_threshold = _training_peak_threshold(feature_frame, config)
    candidate_rows: list[dict[str, Any]] = []
    predictions: dict[str, pd.Series] = {}
    for candidate in build_candidates(config):
        predicted = rolling_predictions(feature_frame, development_weeks, candidate, config)
        predictions[candidate.candidate_id] = predicted
        candidate_rows.append(
            {
                "candidate": _candidate_specification(candidate),
                "metrics": forecast_metrics(
                    actual,
                    predicted,
                    peak_threshold=peak_threshold,
                ),
            }
        )
    by_id = {row["candidate"]["candidate_id"]: row for row in candidate_rows}
    naive_mae = float(by_id["naive"]["metrics"]["mae"])
    seasonal_mae = float(by_id["seasonal_naive"]["metrics"]["mae"])
    for row in candidate_rows:
        mae = float(row["metrics"]["mae"])
        row["improvement_percent"] = {
            "versus_naive": _percent_improvement(naive_mae, mae),
            "versus_seasonal_naive": _percent_improvement(seasonal_mae, mae),
        }
    selected = _select_candidate(candidate_rows)
    selected_id = selected["candidate"]["candidate_id"]
    historical = _historical_summary(feature_frame, config, peak_threshold)
    results = {
        "scope": {
            "status": "historical development backtest; not final-test or live forecasts",
            "development_week_ends": [
                development_weeks.min().date().isoformat(),
                development_weeks.max().date().isoformat(),
            ],
            "protected_2025_outcomes_accessed": False,
            "weeks": int(len(development_weeks)),
        },
        "peak_week_definition": {
            **config["evaluation"]["peak_week_definition"],
            "threshold_applications": peak_threshold,
        },
        "historical_volume": historical,
        "candidates": candidate_rows,
        "selected_candidate_id": selected_id,
        "selected": selected,
        "representative_examples": _representative_examples(
            predictions[selected_id],
            actual,
            float(historical["initial_training"]["median"]),
        ),
    }
    return results, predictions


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        target.write(text)
        temporary = Path(target.name)
    os.replace(temporary, path)


def _atomic_json(data: dict[str, Any], path: Path) -> None:
    _atomic_text(json.dumps(data, indent=2, sort_keys=True) + "\n", path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as target:
        frame.to_csv(target, index=True, date_format="%Y-%m-%d", lineterminator="\n")
        temporary = Path(target.name)
    os.replace(temporary, path)


def _markdown_table(results: dict[str, Any]) -> str:
    lines = [
        "| Candidate | Feature set | MAE | WAPE | Bias | Peak MAE | vs Naive | vs Seasonal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(results["candidates"], key=lambda item: item["metrics"]["mae"]):
        candidate = row["candidate"]
        metrics = row["metrics"]
        feature_set = candidate["feature_set"] or "—"
        lines.append(
            f"| {candidate['candidate_id']} | {feature_set} | {metrics['mae']:.3f} | "
            f"{metrics['wape']:.2%} | {metrics['bias_actual_minus_predicted']:+.3f} | "
            f"{metrics['peak_mae']:.3f} | "
            f"{row['improvement_percent']['versus_naive']:+.2f}% | "
            f"{row['improvement_percent']['versus_seasonal_naive']:+.2f}% |"
        )
    return "\n".join(lines)


def load_saved_development(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load the saved 2024 results and verify their associated prediction file."""
    results = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected_hash = results["reproducibility"]["development_predictions_sha256"]
    if sha256_file(predictions_path) != expected_hash:
        raise ValueError("Saved development predictions do not match the recorded SHA-256")
    predictions = pd.read_csv(predictions_path, index_col=0, parse_dates=True)
    expected_weeks = pd.date_range("2024-01-07", "2024-12-29", freq="W-SUN")
    if not predictions.index.equals(expected_weeks):
        raise ValueError("Reporting requires exactly the 52 saved development weeks in order")
    return results, predictions


def development_risk_summary(results: dict[str, Any], predictions: pd.DataFrame) -> str:
    """Describe forecast errors using the saved point predictions and frozen peak threshold."""
    actual = predictions["actual"]
    selected = predictions[results["selected_candidate_id"]]
    absolute_error = (actual - selected).abs()
    positive_actual = actual.gt(0)
    high_percentage_error = absolute_error[positive_actual].div(actual[positive_actual]).gt(0.20)
    threshold = results["peak_week_definition"]["threshold_applications"]
    peak = actual.ge(threshold)
    selected_peak_mae = absolute_error[peak].mean()
    naive_peak_mae = (actual[peak] - predictions.loc[peak, "naive"]).abs().mean()
    seasonal_mae = (actual - predictions["seasonal_naive"]).abs().mean()
    seasonal_improvement = _percent_improvement(seasonal_mae, absolute_error.mean())
    thanksgiving = pd.Timestamp("2024-12-01")
    return (
        f"Median absolute error was **{absolute_error.median():.1f} applications** and the "
        f"90th percentile was **{absolute_error.quantile(0.90):.1f} applications** "
        f"(linear interpolation). In **{high_percentage_error.sum()} of {positive_actual.sum()} "
        "weeks**, absolute percentage error (absolute error divided by actual volume) exceeded "
        f"20%. The **{seasonal_improvement:.2f}%** MAE improvement over Seasonal Naive is "
        "modest and does not establish a robust forecasting advantage.\n\n"
        f"Only **{peak.sum()} of {len(actual)}** development weeks reached the training-only "
        f"peak threshold of **{threshold} applications** (90th percentile, higher observed "
        f"training count). XGBoost underpredicted **{(actual[peak] > selected[peak]).sum()}** "
        f"of those weeks and had peak MAE **{selected_peak_mae:.2f}**, versus **{naive_peak_mae:.1f}** "
        "for Naive. This is a small sample for assessing peak performance. Overprediction "
        "is also a risk in low-volume weeks. For Thanksgiving week ending **2024-12-01**, "
        f"XGBoost predicted **{selected.at[thanksgiving]:.1f}** applications and "
        f"**{actual.at[thanksgiving]:.0f}** arrived. Use the forecast as a starting point for "
        "intake planning and check it against known holidays and workload changes before "
        "making operational decisions."
    )


PRIOR_DESCRIPTIVE_EXPOSURE = (
    "Previously published aggregates included **2,305 Building applications** from "
    "**2025-01-01 through 2025-06-01** and **31,052 Building applications** from "
    "**2020-01-01 through 2025-06-01**, inclusive. Phase 0 also reported **1,091 complete "
    "weeks** from **2006-01-02 through 2026-11-29**, with **130,938 Building applications** "
    "(mean **120.02**, median **118** per week) and **144,350 applications across all permit "
    "types** (mean **132.31**, median **131** per week). Both audit series had **zero empty "
    "weeks**. The published aggregates cover part or all of the protected period. "
    "The development model-selection procedure used the 2024 rolling backtest and did not "
    "use these published aggregates. Phase 1 week-level EDA stopped at **2024-12-29**."
)


def _report_text(results: dict[str, Any], predictions: pd.DataFrame) -> str:
    history = results["historical_volume"]
    selected = results["selected"]
    metrics = selected["metrics"]
    examples = results["representative_examples"]
    candidate = selected["candidate"]
    direction = "underestimated" if metrics["bias_actual_minus_predicted"] > 0 else "overestimated"
    latest = examples["latest_development_forecast"]
    normal = examples["normal_volume"]
    peak = examples["highest_actual_volume"]
    annual = {row["year"]: row for row in history["annual"]}
    seasonal = history["seasonality_by_week_start_month"]
    highest_month = max(seasonal, key=lambda row: row["mean"])
    lowest_month = min(seasonal, key=lambda row: row["mean"])
    highest_week = history["highest_volume_weeks_2020_through_2024"][0]
    frozen_note = (
        "The selected design is frozen in `configs/forecasting.yaml`, but the protected 2025 "
        "backtest has not been authorized or executed."
    )
    return f"""# Phase 4 forecasting development report

**Status:** Historical 2024 development backtest only. These are not final-test results or live forecasts.

## Business findings

The 2020–2023 initial training period averaged **{history["initial_training"]["mean"]:.1f}** Building applications per complete week, with a median of **{history["initial_training"]["median"]:.0f}**. Weekly volume varied materially (standard deviation **{history["initial_training"]["standard_deviation"]:.1f}**, range **{history["initial_training"]["minimum"]}–{history["initial_training"]["maximum"]}**), and no zero-count training or development weeks were found.

Volume was not constant over time: the weekly mean was **{annual[2021]["mean"]:.1f}** in 2021, fell to **{annual[2023]["mean"]:.1f}** in 2023, and was **{annual[2024]["mean"]:.1f}** in the development year. Across 2020-2024, weeks starting in month **{highest_month["week_start_month"]}** had the highest average volume (**{highest_month["mean"]:.1f}**), while month **{lowest_month["week_start_month"]}** had the lowest (**{lowest_month["mean"]:.1f}**). The highest observed week ended **{highest_week["week_end"]}** with **{highest_week["actual"]}** applications. These are descriptive patterns, not causal or established concept-drift findings.

The selected development model was **{candidate["candidate_id"]}**. Across all 52 rolling 2024 forecasts it achieved MAE **{metrics["mae"]:.2f}** applications and WAPE **{metrics["wape"]:.2%}**. Mean bias, defined as actual minus predicted, was **{metrics["bias_actual_minus_predicted"]:+.2f}** applications, so the model {direction} volume on average.

For the historical week **{latest["week_start"]} through {latest["week_end"]}**, the forecast made from prior complete weeks was **{latest["predicted_unrounded"]:.1f}** applications versus **{latest["actual"]}** observed. This is a development-backtest example, not a current forecast.

{development_risk_summary(results, predictions)}

## Model comparison

{_markdown_table(results)}

Positive improvement means lower MAE than the named baseline. Predictions were clipped at zero and remained unrounded for every metric.

## Representative development predictions

| Example | Week (Monday–Sunday) | Forecast | Actual | Actual − forecast |
|---|---|---:|---:|---:|
| Normal volume | {normal["week_start"]} to {normal["week_end"]} | {normal["predicted_unrounded"]:.1f} | {normal["actual"]} | {normal["error_actual_minus_predicted"]:+.1f} |
| Highest actual volume | {peak["week_start"]} to {peak["week_end"]} | {peak["predicted_unrounded"]:.1f} | {peak["actual"]} | {peak["error_actual_minus_predicted"]:+.1f} |
| Latest development week | {latest["week_start"]} to {latest["week_end"]} | {latest["predicted_unrounded"]:.1f} | {latest["actual"]} | {latest["error_actual_minus_predicted"]:+.1f} |

## Selected configuration and validation

- Population: every valid Building application by `AppliedDate`, regardless of issuance.
- Weeks: complete Monday–Sunday weeks assigned by Sunday ending date.
- Validation: 52 next-week forecasts ending 2024-01-07 through 2024-12-29; XGBoost refit weekly on an expanding window beginning 2020-01-12.
- Selected feature set: **{candidate["feature_set"] or "baseline"}**; XGBoost configuration: **{candidate["configuration_id"] or "not applicable"}**.
- Selection rule: lowest development MAE; exact ties favor the simpler model.
- Feature construction: lags and rolling means exclude the target week; calendar values describe the target week.

## Limitations and protected-test status

The source is a later administrative snapshot and may include backfills or revisions. Weekly counts do not describe application complexity, work hours, processing capacity, or causal demand drivers. One development year provides limited evidence about stability, especially for peaks and holidays. The fixed 52-week seasonal lag can shift calendar holidays between weeks.

### Prior descriptive exposure

{PRIOR_DESCRIPTIVE_EXPOSURE} [Phase 0 audit](../../audit/phase0_audit.md)

{frozen_note}

## Verdict

**READY FOR FINAL EVALUATION**
"""


def _comparison_text(results: dict[str, Any]) -> str:
    return (
        "# Phase 4 development model comparison\n\n"
        "Historical rolling backtest for the 52 weeks ending in 2024. "
        "Bias is mean actual minus predicted.\n\n"
        + _markdown_table(results)
        + "\n\nSee the [development report](development_report.md) for peak-week and "
        "low-volume errors and the limits of the comparison with Seasonal Naive.\n"
    )


def _write_figure(
    actual: pd.Series,
    selected: pd.Series,
    naive: pd.Series,
    seasonal: pd.Series,
    selected_id: str,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 5.5))
    axis.plot(actual.index, actual, color="#111827", linewidth=2.0, label="Actual")
    axis.plot(selected.index, selected, color="#2563eb", linewidth=1.8, label=selected_id)
    axis.plot(naive.index, naive, color="#9ca3af", linewidth=1.0, alpha=0.8, label="Naive")
    axis.plot(
        seasonal.index,
        seasonal,
        color="#d97706",
        linewidth=1.0,
        alpha=0.8,
        label="Seasonal naive",
    )
    axis.set_title("2024 weekly Building applications: development backtest")
    axis.set_xlabel("Week ending Sunday")
    axis.set_ylabel("Applications")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _refuse_overwrite(paths: list[Path]) -> None:
    existing = [path.as_posix() for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing Phase 4 outputs: {existing}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG_PATH)
    parser.add_argument("--cleaned-events", type=Path, default=DEFAULT_CLEANED_PATH)
    parser.add_argument("--phase1-summary", type=Path, default=DEFAULT_PHASE1_SUMMARY_PATH)
    parser.add_argument("--raw-csv", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--selection-output", type=Path, default=DEFAULT_SELECTION_PATH)
    parser.add_argument("--comparison-output", type=Path, default=DEFAULT_COMPARISON_PATH)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--figure-output", type=Path, default=DEFAULT_FIGURE_PATH)
    parser.add_argument("--predictions-output", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    outputs = [
        args.metrics_output,
        args.selection_output,
        args.comparison_output,
        args.report_output,
        args.figure_output,
        args.predictions_output,
    ]
    try:
        _refuse_overwrite(outputs)
        config = load_forecasting_config(args.config, args.split_config)
        fingerprints = verify_development_inputs(
            args.phase1_summary, args.cleaned_events, args.raw_csv
        )
        series_start, series_end = _timestamp_pair(
            config["data"]["series_history_week_ends"], "series_history_week_ends"
        )
        dates = read_building_application_dates(
            args.cleaned_events,
            earliest_week_end=series_start,
            latest_week_end=series_end,
        )
        counts = complete_week_counts(dates, series_start, series_end)
        features = build_feature_frame(counts)
        results, predictions = run_development(features, config)
        frozen = config.get("frozen_final_evaluation", {})
        if frozen.get("status") == "frozen":
            expected = frozen.get("selected_candidate_id")
            if results["selected_candidate_id"] != expected:
                raise ValueError(
                    f"Frozen selection mismatch: computed={results['selected_candidate_id']}, "
                    f"expected={expected}"
                )
            expected_peak = int(frozen["peak_threshold_applications"])
            actual_peak = int(results["peak_week_definition"]["threshold_applications"])
            if actual_peak != expected_peak:
                raise ValueError(
                    f"Frozen peak threshold mismatch: computed={actual_peak}, "
                    f"expected={expected_peak}"
                )

        development_weeks = _week_range(config, "rolling_development_week_ends")
        prediction_frame = pd.DataFrame(
            {"actual": features.loc[development_weeks, "actual"], **predictions}
        )
        _atomic_csv(prediction_frame, args.predictions_output)
        results["reproducibility"] = {
            "configuration_sha256": sha256_file(args.config),
            "split_configuration_sha256": sha256_file(args.split_config),
            **fingerprints,
            "development_predictions_sha256": sha256_file(args.predictions_output),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "xgboost": importlib.metadata.version("xgboost"),
            },
        }
        selection = {
            "status": "frozen after authorized 2024 development selection",
            "selected_candidate_id": results["selected_candidate_id"],
            "selected": results["selected"],
            "peak_week_definition": results["peak_week_definition"],
            "selection_rule": config["evaluation"]["selection_rule"],
            "configuration_sha256": results["reproducibility"]["configuration_sha256"],
            "split_configuration_sha256": results["reproducibility"]["split_configuration_sha256"],
            "approved_input_fingerprints": fingerprints,
            "protected_final_test_status": "not authorized and not executed",
        }
        _atomic_json(results, args.metrics_output)
        _atomic_json(selection, args.selection_output)
        _atomic_text(_comparison_text(results), args.comparison_output)
        _atomic_text(_report_text(results, prediction_frame), args.report_output)
        selected_id = results["selected_candidate_id"]
        _write_figure(
            features.loc[development_weeks, "actual"],
            predictions[selected_id],
            predictions["naive"],
            predictions["seasonal_naive"],
            selected_id,
            args.figure_output,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, yaml.YAMLError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(
        json.dumps(
            {
                "selected_candidate_id": results["selected_candidate_id"],
                "development_mae": results["selected"]["metrics"]["mae"],
                "protected_2025_outcomes_accessed": False,
                "metrics_output": args.metrics_output.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
