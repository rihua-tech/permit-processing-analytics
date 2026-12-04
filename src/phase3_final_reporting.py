"""Generate final regression documentation and figures from saved evaluation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import phase3_regression as regression
from src.phase3_final_evaluation import DEFAULT_OUTPUT_PATH, DEFAULT_PREDICTIONS_PATH

FINAL_HEADING = "## Protected final evaluation"
FIGURE_NAMES = (
    "phase3_final_actual_durations.png",
    "phase3_final_absolute_error.png",
    "phase3_final_category_mae.png",
)


def load_saved_predictions(path: Path, results: dict[str, Any]) -> pd.DataFrame:
    """Verify the local rows against their recorded hash and aggregate result."""
    if regression.sha256_file(path) != results["local_predictions_sha256"]:
        raise ValueError("Saved predictions do not match the final evaluation fingerprint")
    rows = pd.read_csv(path)
    if list(rows) != ["actual", "predicted"] or len(rows) != results["counts"]["evaluation_labels"]:
        raise ValueError("Saved prediction schema or row count differs from final metrics")
    if (
        not np.isfinite(rows.to_numpy()).all()
        or not rows["predicted"].eq(results["fitted_constant_days"]).all()
    ):
        raise ValueError("Saved predictions must match the fitted constant and have finite values")
    return rows


def summarize_errors(rows: pd.DataFrame) -> dict[str, Any]:
    """Summarize residuals using actual days minus predicted days."""
    residuals = rows["actual"] - rows["predicted"]
    quantiles = residuals.abs().quantile([0.5, 0.75, 0.9, 0.95, 1.0])
    return {
        "mean_signed_error": float(residuals.mean()),
        "underpredictions": int(residuals.gt(0).sum()),
        "overpredictions": int(residuals.lt(0).sum()),
        "exact_predictions": int(residuals.eq(0).sum()),
        "absolute_error_quantiles": quantiles.to_dict(),
    }


def write_final_figures(rows: pd.DataFrame, results: dict[str, Any], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt = regression.plt
    constant = results["fitted_constant_days"]

    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    upper = (int(rows["actual"].max()) // 14 + 1) * 14
    axis.hist(rows["actual"], bins=np.arange(0, upper + 1, 14), color="#287C8E")
    axis.axvline(constant, color="#B54A23", linewidth=2, label=f"Fitted median ({constant:g} days)")
    axis.set(
        title="Actual time to issuance among qualifying final-test labels",
        xlabel="Actual calendar days",
        ylabel="Applications per 14-day bin",
        xlim=(0, upper),
    )
    axis.legend(frameon=False)
    figure.savefig(figure_dir / FIGURE_NAMES[0], dpi=160)
    plt.close(figure)

    absolute = np.sort((rows["actual"] - rows["predicted"]).abs().to_numpy())
    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    axis.ecdf(absolute, color="#287C8E", linewidth=2)
    axis.set(
        title="Share of labeled applications within each absolute error",
        xlabel="Absolute error in calendar days",
        ylabel="Share of applications",
        ylim=(0, 1.03),
    )
    axis.yaxis.set_major_formatter("{x:.0%}")
    axis.grid(alpha=0.22)
    figure.savefig(figure_dir / FIGURE_NAMES[1], dpi=160)
    plt.close(figure)

    categories = sorted(
        (row for row in results["permit_category_metrics"] if row["mae_days"] is not None),
        key=lambda row: row["mae_days"],
    )
    labels = [f"{_category_name(row)} (n={row['labels']:,})" for row in categories]
    figure, axis = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    bars = axis.barh(labels, [row["mae_days"] for row in categories], color="#287C8E")
    axis.bar_label(bars, fmt="%.1f", padding=4)
    axis.margins(x=0.15)
    axis.set(title="Final-test MAE by permit category", xlabel="MAE in calendar days")
    figure.savefig(figure_dir / FIGURE_NAMES[2], dpi=160)
    plt.close(figure)


def _category_name(row: dict[str, Any]) -> str:
    return row["permit_category"] or "(Missing category)"


def render_final_section(
    results: dict[str, Any], errors: dict[str, Any], development: dict[str, Any]
) -> str:
    metric = results["selected_metrics"]
    counts = results["counts"]
    fold = results["split"]
    selected = next(
        row
        for row in development["candidate_aggregates"]
        if row["candidate_id"] == results["candidate_id"]
    )
    mae_change = selected["mean_mae_days"] - metric["mae_days"]
    count = counts["evaluation_labels"]
    number = regression._markdown_number
    categories = results["permit_category_metrics"]
    category_table = "\n".join(
        f"| {_category_name(row)} | {row['applications']:,} | {row['labels']:,} | "
        f"{row['label_coverage']:.2%} | {number(row['mae_days'])} | "
        f"{number(row['rmse_days'])} | {number(row['r2'])} |"
        for row in categories
    )
    quantiles = errors["absolute_error_quantiles"]
    quantile_table = "\n".join(
        f"| {label} | {quantiles[q]:.1f} |"
        for label, q in (
            ("Median", 0.5),
            ("75th percentile", 0.75),
            ("90th percentile", 0.9),
            ("95th percentile", 0.95),
            ("Maximum", 1.0),
        )
    )
    patterns = "\n".join(
        f"| {name} | {errors[key]:,} | {errors[key] / count:.2%} |"
        for name, key in (
            ("Underpredicted", "underpredictions"),
            ("Overpredicted", "overpredictions"),
            ("Exact", "exact_predictions"),
        )
    )
    return f"""{FINAL_HEADING}

Final training used origin {fold["prediction_origin"]} and strict eligibility
`AppliedDate + 18 calendar months < T`. The latest eligible application was
{fold["latest_eligible_training_application"]}. The median of the {counts["training_labels"]:,}
qualifying labels from {counts["training_applications"]:,} eligible applications was
**{results["fitted_constant_days"]:g} calendar days**.

The test covers applications from {fold["evaluation_start"]} through
{fold["evaluation_end_inclusive"]}, inclusive. Valid issuance by the inclusive 18-calendar-month
anniversary provided **{count:,}** labels out of **{counts["evaluation_applications"]:,}**
applications, or **{results["label_coverage"]:.2%} coverage**.

| Metric | Mean across development folds | Protected final test |
|---|---:|---:|
| MAE (calendar days) | {number(selected["mean_mae_days"])} | **{number(metric["mae_days"])}** |
| RMSE (calendar days) | {number(selected["mean_rmse_days"])} | {number(metric["rmse_days"])} |
| R² | {number(selected["mean_r2"])} | {number(metric["r2"])} |

The selected model and Historical Median baseline are the same fitted predictor, so their
metrics are identical and relative MAE improvement is **0.000%**. Final MAE was
**{abs(mae_change):.3f} days {"lower" if mae_change >= 0 else "higher"}** than mean development
MAE. This is a descriptive comparison across cohorts and training windows. It does not establish
concept drift or identify a cause.

### Error distribution and direction

Signed error is **actual minus predicted days**. Positive values are underpredictions.
Mean signed error was **{errors["mean_signed_error"]:+.3f} calendar days**.

| Direction | Qualifying labels | Share |
|---|---:|---:|
{patterns}

| Absolute error statistic | Calendar days |
|---|---:|
{quantile_table}

### Errors by permit category

Category is used for evaluation grouping. Counts and coverage include all applications in the
category. Error metrics use qualifying labels. Undefined metrics appear as N/A and are stored
as JSON null. Category names follow the source.

| Permit category | Applications | Qualifying labels | Coverage | MAE (days) | RMSE (days) | R² |
|---|---:|---:|---:|---:|---:|---:|
{category_table}
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--figure-dir", type=Path, default=regression.DEFAULT_FIGURE_DIR)
    args = parser.parse_args(argv)
    results = json.loads(args.metrics.read_text(encoding="utf-8"))
    if results["evaluation"]["status"] != "completed":
        raise ValueError("Saved final evaluation is incomplete")
    rows = load_saved_predictions(args.predictions, results)
    development = json.loads(regression.DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    write_final_figures(rows, results, args.figure_dir)
    print(render_final_section(results, summarize_errors(rows), development))


if __name__ == "__main__":
    main()
