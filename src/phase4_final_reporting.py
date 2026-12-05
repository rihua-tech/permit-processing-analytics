"""Publish Phase 4 business outputs from the saved, authorized evaluation."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

from src import phase4_final_evaluation as evaluation
from src import phase4_forecasting as forecasting

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

OUTPUT_DIR = Path("reports/phase4")
FINAL_METRICS = OUTPUT_DIR / "final_evaluation_metrics.json"
FINAL_PROVENANCE = OUTPUT_DIR / "final_evaluation_provenance.json"
FINAL_REPORT = OUTPUT_DIR / "final_report.md"
FINAL_COMPARISON = OUTPUT_DIR / "final_model_comparison.md"
FINAL_WEEKLY = OUTPUT_DIR / "final_weekly_predictions.md"
FINAL_FIGURE = OUTPUT_DIR / "final_actual_vs_predicted.png"
LABELS = {
    "naive": "Naive (previous week)",
    "seasonal_naive": "Seasonal Naive (52 weeks earlier)",
    "xgboost_A__conservative": "XGBoost (Feature Set A)",
}


def load_saved_evaluation() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Check the saved result against its receipt, selection, and prediction file."""
    authorization, selection = evaluation.validate_final_authorization(
        evaluation.DEFAULT_AUTHORIZATION_PATH,
        forecasting.DEFAULT_SELECTION_PATH,
        forecasting.DEFAULT_CONFIG_PATH,
    )
    receipt = evaluation._read_json(evaluation.DEFAULT_ATTEMPT_PATH)
    metrics = evaluation._read_json(evaluation.DEFAULT_OUTPUT_PATH)
    prediction_hash = forecasting.sha256_file(evaluation.DEFAULT_PREDICTIONS_PATH)
    split_hash = forecasting.sha256_file(forecasting.DEFAULT_SPLIT_CONFIG_PATH)
    if (
        receipt["started_at_utc"] != metrics["attempt_started_at_utc"]
        or receipt["model_selection_sha256"] != authorization["model_selection_sha256"]
        or receipt["authorization_scope"] != authorization["authorization_scope"]
        or metrics["selected_candidate_id"] != selection["selected_candidate_id"]
        or metrics["prediction_file_sha256"] != prediction_hash
        or split_hash != selection["split_configuration_sha256"]
    ):
        raise ValueError("Saved evaluation artifacts do not match the frozen evaluation record")

    weekly = pd.read_csv(evaluation.DEFAULT_PREDICTIONS_PATH, index_col=0, parse_dates=True)
    expected_weeks = pd.date_range("2025-01-05", "2025-12-28", freq="W-SUN")
    if not weekly.index.equals(expected_weeks) or list(weekly.columns) != ["actual", *LABELS]:
        raise ValueError("Saved predictions must contain the 52 approved weeks and three models")

    provenance = {
        "methodology_commit": authorization["methodology_commit"],
        "scope": metrics["scope"],
        "week_ends": metrics["week_ends"],
        "authorization": authorization,
        "attempt_receipt": receipt,
        "input_fingerprints": {
            **selection["approved_input_fingerprints"],
            "configuration_sha256": authorization["configuration_sha256"],
            "model_selection_sha256": authorization["model_selection_sha256"],
            "split_configuration_sha256": split_hash,
        },
        "local_artifacts_sha256": {
            path.name: forecasting.sha256_file(path)
            for path in (
                evaluation.DEFAULT_AUTHORIZATION_PATH,
                evaluation.DEFAULT_ATTEMPT_PATH,
                evaluation.DEFAULT_OUTPUT_PATH,
                evaluation.DEFAULT_PREDICTIONS_PATH,
            )
        },
        "evaluation_time_software_versions": None,
        "evaluation_time_software_versions_note": (
            "The evaluator did not record runtime versions in the saved metrics or receipt. "
            "The methodology commit contains the pinned requirements."
        ),
        "report_generation_software_versions": {
            "python": platform.python_version(),
            **{
                package: importlib.metadata.version(package)
                for package in ("numpy", "pandas", "matplotlib")
            },
        },
    }
    return metrics, weekly, provenance


def model_table(metrics: dict[str, Any]) -> str:
    rows = [
        "| Model | MAE | WAPE | Bias | Peak MAE | Peak bias | Peak weeks underpredicted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["results"]:
        label = LABELS[row["candidate"]["candidate_id"]]
        m = row["metrics"]
        rows.append(
            f"| {label} | {m['mae']:.2f} | {m['wape']:.2%} | "
            f"{m['bias_actual_minus_predicted']:+.2f} | {m['peak_mae']:.2f} | "
            f"{m['peak_bias_actual_minus_predicted']:+.2f} | "
            f"{m['peak_underprediction_rate']:.0%} |"
        )
    return "\n".join(rows)


def weekly_table(weekly: pd.DataFrame, selected_id: str) -> str:
    lines = [
        "# Weekly application counts and forecasts\n",
        "Historical 2025 rolling backtest. Dates are week-ending Sundays. Forecasts are "
        "shown to one decimal place. Signed error is actual minus XGBoost forecast.\n",
        "| Week ending | Actual | XGBoost A | Naive | Seasonal Naive | Signed error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for week, row in weekly.iterrows():
        actual, forecast = row["actual"], row[selected_id]
        lines.append(
            f"| {week.date()} | {actual:.0f} | {forecast:.1f} | {row['naive']:.1f} | "
            f"{row['seasonal_naive']:.1f} | {actual - forecast:+.1f} |"
        )
    return "\n".join(lines) + "\n"


def business_report(
    metrics: dict[str, Any], weekly: pd.DataFrame, development: dict[str, Any]
) -> str:
    selected_id = metrics["selected_candidate_id"]
    selected_row = next(
        row for row in metrics["results"] if row["candidate"]["candidate_id"] == selected_id
    )
    scores = selected_row["metrics"]
    improvements = selected_row["improvement_percent"]
    development_seasonal_gain = development["selected"]["improvement_percent"][
        "versus_seasonal_naive"
    ]
    actual = weekly["actual"]
    forecast = weekly[selected_id]
    error = actual - forecast
    absolute = error.abs()
    positive_actual = actual.gt(0)
    high_ape = (absolute[positive_actual] / actual[positive_actual]).gt(0.20).sum()
    history = development["historical_volume"]["initial_training"]
    threshold = development["peak_week_definition"]["threshold_applications"]
    peaks = actual.ge(threshold)
    peak_naive = (actual[peaks] - weekly.loc[peaks, "naive"]).abs().mean()
    peak_seasonal = (actual[peaks] - weekly.loc[peaks, "seasonal_naive"]).abs().mean()
    largest_shortfall = error.idxmax()
    largest_overprediction = error.idxmin()

    def example(label: str, week: pd.Timestamp) -> str:
        start = week - pd.Timedelta(days=6)
        origin = week - pd.Timedelta(days=7)
        return (
            f"| {label} | {origin.date()} | {start.date()} to {week.date()} | "
            f"{forecast.at[week]:.1f} | {actual.at[week]:.0f} | {error.at[week]:+.1f} |"
        )

    examples = "\n".join(
        [
            example("Latest evaluated week", weekly.index[-1]),
            example(
                "Normal volume (nearest to training median)",
                (actual - history["median"]).abs().idxmin(),
            ),
            example("Peak volume and largest underprediction", largest_shortfall),
            example("Low volume and largest overprediction", largest_overprediction),
        ]
    )
    return f"""# How many Building permit applications will arrive next week?

For **December 22–28, 2025**, the frozen XGBoost model predicted **{forecast.iloc[-1]:.1f} Building permit applications** using data through December 21. **{actual.iloc[-1]:.0f} applications** arrived. All forecasts in this report come from historical backtests. A live estimate requires intake data through the latest complete Sunday.

## What is a typical week?

Weekly Building application volume in the 2020–2023 training period had a median of **{history["median"]:.0f}** and a mean of **{history["mean"]:.1f}**. In the 2025 backtest, the median was **{actual.median():.0f}** and the mean was **{actual.mean():.1f}**.

## How close were the forecasts?

Across all 52 final-test weeks, the average absolute miss was **{scores["mae"]:.2f} applications**. Half of the absolute errors were at or below **{absolute.median():.1f}**, and the 90th percentile was **{absolute.quantile(0.90):.1f}** (linear interpolation). In **{high_ape} of {positive_actual.sum()}** weeks, the absolute error exceeded 20% of actual volume. The model had **{scores["wape"]:.2%} WAPE** and mean actual-minus-predicted bias of **{scores["bias_actual_minus_predicted"]:+.2f} applications per week**. The small average bias can mask large misses in either direction.

| Historical example | Forecast origin Sunday | Target week | Forecast | Actual | Actual − forecast |
|---|---|---|---:|---:|---:|
{examples}

[All 52 weeks with both baselines](final_weekly_predictions.md) · [Actual-versus-predicted figure](final_actual_vs_predicted.png)

## What this means for workload planning

Use the weekly forecast as a starting point for intake planning. Check it against known holidays, closures, and unusual intake events. Review local capacity for busy weeks and revisit workload plans as actual receipts arrive. The two weeks at or above the frozen peak threshold of **{threshold} applications** were both underpredicted. XGBoost peak MAE was **{scores["peak_mae"]:.2f}**, compared with **{peak_naive:.2f}** for Naive and **{peak_seasonal:.2f}** for Seasonal Naive. The largest shortfall was **{error.max():.1f} applications** and the largest overprediction was **{-error.min():.1f} applications**. The two peak weeks provide limited evidence for planning around unusually high volume.

Weekly application counts measure intake. Workload and staffing decisions also require case complexity, open work, available capacity, and labor hours. The retrospective snapshot can include backfills or revisions to dates and counts. One final year provides limited evidence about future performance, and the observed error percentiles describe that year rather than defining forecast bounds.

## Final model comparison

{model_table(metrics)}

Against Seasonal Naive, XGBoost reduced MAE by **{development_seasonal_gain:.2f}% in 2024 development** and **{improvements["versus_seasonal_naive"]:.2f}% in the 2025 final test**. Future periods may show a different gain. In the final test, XGBoost reduced MAE by **{improvements["versus_naive"]:.2f}%** versus Naive. Both baselines had lower error on the two qualifying peak weeks. MAE and bias are in applications per week. WAPE is total absolute error divided by total actual applications. Metrics use the original unrounded, nonnegative forecasts.

## Evaluation design and provenance

The one-time backtest covered Sunday week endings **2025-01-05 through 2025-12-28**. It counted every valid Building application by intake date in complete Monday–Sunday weeks. The locked XGBoost Feature Set A configuration used only prior complete weeks for lags and rolling means, and refit each week on an expanding training window. The previous-week and fixed 52-week baselines used the same 52 forecast dates. Model selection used the 2024 development backtest.

{forecasting.PRIOR_DESCRIPTIVE_EXPOSURE} [Phase 0 audit](../../audit/phase0_audit.md)

The local one-time attempt receipt and predictions are preserved. The provenance records the authorization, source fingerprints, methodology commit, and software versions measured during report generation. The saved evaluation metrics and receipt contain no evaluation-time runtime version record. The methodology commit pins the evaluation dependencies. [Pinned requirements](../../requirements.txt)

[Final metrics](final_evaluation_metrics.json) · [Evaluation provenance](final_evaluation_provenance.json) · [Executed final notebook](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase4_final_evaluation.ipynb)
"""


def write_figure(weekly: pd.DataFrame, selected_id: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    for column, label, color, width in (
        ("naive", "Naive", "#9ca3af", 1.0),
        ("seasonal_naive", "Seasonal Naive", "#c77700", 1.1),
        (selected_id, "XGBoost A", "#2563eb", 1.9),
        ("actual", "Actual", "#111827", 2.1),
    ):
        axis.plot(weekly.index, weekly[column], label=label, color=color, linewidth=width)
    axis.set_title("Weekly Building applications | 2025 historical final backtest")
    axis.set(xlabel="Week ending Sunday", ylabel="Applications")
    axis.set_xlim(weekly.index.min(), weekly.index.max())
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=4, loc="upper left")
    figure.tight_layout()
    figure.savefig(FINAL_FIGURE, dpi=160)
    plt.close(figure)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    metrics, weekly, provenance = load_saved_evaluation()
    development = evaluation._read_json(forecasting.DEFAULT_METRICS_PATH)
    report = business_report(metrics, weekly, development)
    forecasting._atomic_json(metrics, FINAL_METRICS)
    forecasting._atomic_json(provenance, FINAL_PROVENANCE)
    forecasting._atomic_text(report, FINAL_REPORT)
    forecasting._atomic_text(
        "# Model comparison for the 2025 historical final backtest\n\n"
        "Bias is actual minus predicted. Peak weeks had at least 138 applications.\n\n"
        + model_table(metrics)
        + "\n",
        FINAL_COMPARISON,
    )
    forecasting._atomic_text(weekly_table(weekly, metrics["selected_candidate_id"]), FINAL_WEEKLY)
    write_figure(weekly, metrics["selected_candidate_id"])
    print(f"Published saved final evaluation results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
