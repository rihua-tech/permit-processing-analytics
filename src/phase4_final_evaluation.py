"""Authorization-gated Phase 4 protected rolling final evaluation."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src import phase4_forecasting as forecasting

AUTHORIZATION_SCOPE = "execute Phase 4 protected 2025 weekly forecasting backtest once"
DEFAULT_AUTHORIZATION_PATH = Path("local/phase4/final_evaluation_authorization.json")
DEFAULT_ATTEMPT_PATH = Path("local/phase4/final_evaluation_attempt.json")
DEFAULT_OUTPUT_PATH = Path("local/phase4/final_evaluation_metrics.json")
DEFAULT_PREDICTIONS_PATH = Path("local/phase4/final_evaluation_predictions.csv")


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def validate_final_authorization(
    authorization_path: Path,
    selection_path: Path,
    config_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate fresh owner approval and frozen bytes before protected data access."""
    authorization = _read_json(authorization_path)
    selection = _read_json(selection_path)
    required = {
        "authorized": True,
        "authorization_scope": AUTHORIZATION_SCOPE,
        "configuration_sha256": forecasting.sha256_file(config_path),
        "model_selection_sha256": forecasting.sha256_file(selection_path),
    }
    mismatches = {
        key: {"actual": authorization.get(key), "required": value}
        for key, value in required.items()
        if authorization.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Final evaluation authorization is invalid: {mismatches}")
    if not str(authorization.get("approved_by", "")).strip():
        raise ValueError("Final authorization must identify the approving Project Owner")
    if not str(authorization.get("approved_on", "")).strip():
        raise ValueError("Final authorization must record the approval date")
    if selection.get("configuration_sha256") != required["configuration_sha256"]:
        raise ValueError("Frozen model selection does not match the current configuration")
    if selection.get("protected_final_test_status") != "not authorized and not executed":
        raise ValueError("Frozen model selection has an invalid protected-test status")
    return authorization, selection


def claim_final_attempt(
    attempt_path: Path,
    output_path: Path,
    predictions_path: Path,
    selection_path: Path,
) -> str:
    """Atomically claim the one authorized attempt before protected outcomes are read."""
    existing = [
        path.as_posix() for path in (attempt_path, output_path, predictions_path) if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Protected final evaluation was already started: {existing}")
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    receipt = {
        "started_at_utc": started,
        "authorization_scope": AUTHORIZATION_SCOPE,
        "model_selection_sha256": forecasting.sha256_file(selection_path),
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(attempt_path, flags)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as target:
        json.dump(receipt, target, indent=2, sort_keys=True)
        target.write("\n")
    return started


def evaluate_final_series(
    feature_frame: pd.DataFrame,
    config: dict[str, Any],
    selection: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate the frozen selection and both baselines on synthetic or authorized data."""
    candidates = {
        candidate.candidate_id: candidate for candidate in forecasting.build_candidates(config)
    }
    selected_id = str(selection["selected_candidate_id"])
    if selected_id not in candidates:
        raise ValueError("Frozen selected candidate is absent from the approved candidate registry")
    target_weeks = forecasting._week_range(config, "protected_final_test_week_ends")
    actual = feature_frame.loc[target_weeks, "actual"]
    peak_threshold = int(selection["peak_week_definition"]["threshold_applications"])
    candidate_ids = ["naive", "seasonal_naive", selected_id]
    predictions: dict[str, pd.Series] = {}
    rows = []
    for candidate_id in dict.fromkeys(candidate_ids):
        candidate = candidates[candidate_id]
        predicted = forecasting.rolling_predictions(feature_frame, target_weeks, candidate, config)
        predictions[candidate_id] = predicted
        rows.append(
            {
                "candidate": forecasting._candidate_specification(candidate),
                "metrics": forecasting.forecast_metrics(
                    actual,
                    predicted,
                    peak_threshold=peak_threshold,
                ),
            }
        )
    by_id = {row["candidate"]["candidate_id"]: row for row in rows}
    selected_mae = float(by_id[selected_id]["metrics"]["mae"])
    for baseline in ("naive", "seasonal_naive"):
        by_id[selected_id].setdefault("improvement_percent", {})[f"versus_{baseline}"] = (
            forecasting._percent_improvement(float(by_id[baseline]["metrics"]["mae"]), selected_mae)
        )
    prediction_frame = pd.DataFrame({"actual": actual, **predictions})
    return (
        {
            "scope": "authorized protected 2025 rolling final backtest",
            "week_ends": [
                target_weeks.min().date().isoformat(),
                target_weeks.max().date().isoformat(),
            ],
            "selected_candidate_id": selected_id,
            "results": rows,
        },
        prediction_frame,
    )


def _atomic_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        json.dump(data, target, indent=2, sort_keys=True)
        target.write("\n")
        temporary = Path(target.name)
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as target:
        frame.to_csv(target, index=True, date_format="%Y-%m-%d", lineterminator="\n")
        temporary = Path(target.name)
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION_PATH)
    parser.add_argument("--attempt", type=Path, default=DEFAULT_ATTEMPT_PATH)
    parser.add_argument("--config", type=Path, default=forecasting.DEFAULT_CONFIG_PATH)
    parser.add_argument("--split-config", type=Path, default=forecasting.DEFAULT_SPLIT_CONFIG_PATH)
    parser.add_argument("--selection", type=Path, default=forecasting.DEFAULT_SELECTION_PATH)
    parser.add_argument("--cleaned-events", type=Path, default=forecasting.DEFAULT_CLEANED_PATH)
    parser.add_argument(
        "--phase1-summary", type=Path, default=forecasting.DEFAULT_PHASE1_SUMMARY_PATH
    )
    parser.add_argument("--raw-csv", type=Path, default=forecasting.DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        _, selection = validate_final_authorization(args.authorization, args.selection, args.config)
        config = forecasting.load_forecasting_config(args.config, args.split_config)
        frozen = config.get("frozen_final_evaluation", {})
        if frozen.get("status") != "frozen":
            raise ValueError("Forecasting configuration is not frozen for final evaluation")
        if frozen.get("selected_candidate_id") != selection.get("selected_candidate_id"):
            raise ValueError("Configuration and selection disagree on the frozen candidate")
        fingerprints = forecasting.verify_development_inputs(
            args.phase1_summary, args.cleaned_events, args.raw_csv
        )
        if selection.get("approved_input_fingerprints") != fingerprints:
            raise ValueError("Frozen input fingerprints changed before final evaluation")
        started = claim_final_attempt(args.attempt, args.output, args.predictions, args.selection)

        series_start, _ = forecasting._timestamp_pair(
            config["data"]["series_history_week_ends"], "series_history_week_ends"
        )
        _, final_end = forecasting._timestamp_pair(
            config["data"]["protected_final_test_week_ends"],
            "protected_final_test_week_ends",
        )
        dates = forecasting.read_building_application_dates(
            args.cleaned_events,
            earliest_week_end=series_start,
            latest_week_end=final_end,
        )
        counts = forecasting.complete_week_counts(dates, series_start, final_end)
        feature_frame = forecasting.build_feature_frame(counts)
        results, predictions = evaluate_final_series(feature_frame, config, selection)
        _atomic_csv(predictions, args.predictions)
        results["attempt_started_at_utc"] = started
        results["prediction_file_sha256"] = forecasting.sha256_file(args.predictions)
        _atomic_json(results, args.output)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(
        json.dumps({"output": args.output.as_posix(), "attempt_started_at_utc": started}, indent=2)
    )


if __name__ == "__main__":
    main()
