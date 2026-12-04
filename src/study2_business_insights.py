"""Create business-facing Study 2 summaries from saved authorized predictions."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from src import phase1_cleaning
from src import phase3_regression as study1
from src import study2_data as data
from src import study2_final_reporting as saved
from src import study2_holdout as holdout_evaluator
from src import study2_models as models

REPORTS = Path("reports/study2")
LOCAL = Path("local/study2")
REPORT_NAME = "business_insights.md"
SUMMARY_NAME = "business_summary.json"
FIGURE_NAME = "business_actual_vs_predicted_by_permit_type.png"
EXAMPLES_NAME = "business_prediction_examples.csv"
SMALL_SAMPLE_THRESHOLD = 50
EXAMPLE_COLUMNS = (
    "selection_reason",
    "permit_type",
    "estimated_project_cost",
    "cost_level",
    "predicted_processing_days",
    "actual_processing_days",
    "absolute_error_days",
)
QUANTILES = (
    ("minimum", 0.0),
    ("p10", 0.1),
    ("p25", 0.25),
    ("median", 0.5),
    ("p75", 0.75),
    ("p90", 0.9),
    ("maximum", 1.0),
)


def distribution(values: pd.Series) -> dict[str, float]:
    """Return the fixed business distribution summary in calendar days."""
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    if numeric.empty or not np.isfinite(numeric).all():
        raise ValueError("Distribution values must be nonempty and finite")
    result = {name: float(numeric.quantile(q)) for name, q in QUANTILES}
    result["mean"] = float(numeric.mean())
    return result


def _category_name(value: Any) -> str:
    return "(Missing)" if value is None or not str(value).strip() else str(value).strip()


def _parse_cost(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    text = text.mask(text.str.fullmatch(r"[+-]?nan", flags=re.IGNORECASE, na=False))
    parsed, _ = phase1_cleaning.parse_est_project_cost(text)
    return parsed.mask(parsed.lt(0))


def load_business_rows() -> tuple[dict[str, Any], pd.DataFrame]:
    """Reconcile saved predictions with their approved attributes without fitting a model."""
    holdout, _, _, predictions = saved.load_saved_outputs()
    config = data.load_config()
    data.verify_input_fingerprints()
    population = holdout_evaluator._load_holdout_population(config)
    fold = data.make_fold(population, config["temporal"]["holdout"], reconcile=False)
    selected = holdout["selected_id"]

    if not np.array_equal(predictions["actual_days"].to_numpy(), fold.y_evaluation):
        raise ValueError("Saved predictions do not align with approved holdout labels")
    if len(predictions) != len(fold.x_evaluation):
        raise ValueError("Saved predictions do not align with approved holdout attributes")

    rows = pd.DataFrame(
        {
            "source_row": np.arange(len(predictions), dtype=int),
            "permit_type": models._permit_types(fold.x_evaluation).replace("", "(Missing)"),
            "estimated_project_cost": _parse_cost(fold.x_evaluation["EstProjectCost"]),
            "actual_processing_days": predictions["actual_days"].to_numpy(dtype=float),
            "predicted_processing_days": predictions[selected].to_numpy(dtype=float),
        }
    )
    rows["absolute_error_days"] = (
        rows["actual_processing_days"] - rows["predicted_processing_days"]
    ).abs()
    if (
        not np.isfinite(
            rows[["actual_processing_days", "predicted_processing_days", "absolute_error_days"]]
        )
        .all()
        .all()
    ):
        raise ValueError("Business summary contains nonfinite durations or errors")
    _reconcile_categories(rows, fold.evaluation_applications, holdout)
    return holdout, rows


def _reconcile_categories(
    rows: pd.DataFrame, applications: pd.DataFrame, holdout: dict[str, Any]
) -> None:
    application_types = models._permit_types(applications).replace("", "(Missing)")
    observed = application_types.value_counts().to_dict()
    evaluable = rows["permit_type"].value_counts().to_dict()
    frozen = {
        _category_name(group["permit_category"]): (
            group["applications"],
            group["qualifying_labels"],
        )
        for group in holdout["category_metrics"]
    }
    measured = {
        category: (int(count), int(evaluable.get(category, 0)))
        for category, count in observed.items()
    }
    if measured != frozen:
        raise ValueError("Permit-type application or label counts do not match frozen results")


def build_summary(holdout: dict[str, Any], rows: pd.DataFrame) -> dict[str, Any]:
    """Build aggregate-only business results from reconciled row-level inputs."""
    selected = holdout["selected_id"]
    actual = rows["actual_processing_days"]
    predicted = rows["predicted_processing_days"]
    errors = rows["absolute_error_days"]
    residuals = actual - predicted
    measured_mae = float(errors.mean())
    frozen_mae = float(holdout["metrics"][selected]["mae_days"])
    if not np.isclose(measured_mae, frozen_mae, rtol=0, atol=1e-12):
        raise ValueError("Business summary MAE does not match frozen holdout result")

    frozen_groups = {
        _category_name(group["permit_category"]): group for group in holdout["category_metrics"]
    }
    category_rows = []
    for category, frozen in frozen_groups.items():
        group = rows.loc[rows["permit_type"].eq(category)]
        group_errors = group["absolute_error_days"]
        within_30_days = group_errors.le(30)
        group_residuals = residuals.loc[group.index]
        category_rows.append(
            {
                "permit_type": category,
                "applications": int(frozen["applications"]),
                "evaluable_samples": int(frozen["qualifying_labels"]),
                "label_coverage": float(frozen["coverage"]),
                "applications_without_qualifying_issuance": int(
                    frozen["applications"] - frozen["qualifying_labels"]
                ),
                "actual_processing_days": distribution(group["actual_processing_days"]),
                "predicted_processing_days": distribution(group["predicted_processing_days"]),
                "mean_absolute_error_days": float(group_errors.mean()),
                "mean_actual_minus_predicted_days": float(group_residuals.mean()),
                "overprediction_share": float(group_residuals.lt(0).mean()),
                "within_30_days_count": int(within_30_days.sum()),
                "within_30_days_share": float(within_30_days.mean()),
            }
        )

    counts = holdout["counts"]
    return {
        "status": "completed",
        "analysis_scope": "descriptive analysis of saved Study 2 holdout predictions only",
        "study_label": holdout["label"],
        "selected_model_id": selected,
        "holdout_window": "2024-07-01 through 2024-12-31",
        "source_fingerprints": {
            "holdout_metrics_sha256": study1.sha256_file(REPORTS / "holdout_metrics.json"),
            "saved_predictions_sha256": holdout["predictions_sha256"],
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "overall": {
            "applications": int(counts["evaluation_application"]),
            "evaluable_samples": int(counts["evaluation_label"]),
            "label_coverage": float(holdout["coverage"]),
            "applications_without_qualifying_issuance": int(
                counts["evaluation_application"] - counts["evaluation_label"]
            ),
            "actual_processing_days": distribution(actual),
            "predicted_processing_days": distribution(predicted),
            "prediction_error_days": {
                "mean_absolute_error": measured_mae,
                "median_absolute_error": float(errors.median()),
                "p75_absolute_error": float(errors.quantile(0.75)),
                "p90_absolute_error": float(errors.quantile(0.90)),
                "maximum_absolute_error": float(errors.max()),
                "mean_actual_minus_predicted": float(residuals.mean()),
                "median_actual_minus_predicted": float(residuals.median()),
                "within_30_days_count": int(errors.le(30).sum()),
                "within_30_days_share": float(errors.le(30).mean()),
                "within_60_days_count": int(errors.le(60).sum()),
                "within_60_days_share": float(errors.le(60).mean()),
                "within_90_days_count": int(errors.le(90).sum()),
                "within_90_days_share": float(errors.le(90).mean()),
                "rmse_days": float(holdout["metrics"][selected]["rmse_days"]),
                "r2": float(holdout["metrics"][selected]["r2"]),
            },
        },
        "by_permit_type": category_rows,
    }


def _cost_levels(rows: pd.DataFrame) -> pd.Series:
    positive = rows.loc[rows["estimated_project_cost"].gt(0), "estimated_project_cost"]
    if positive.empty:
        return pd.Series("Not reported or $0", index=rows.index, dtype="string")
    q25, q50, q75 = positive.quantile([0.25, 0.50, 0.75])

    def label(value: Any) -> str:
        if pd.isna(value) or value <= 0:
            return "Not reported or $0"
        if value <= q25:
            return "Low"
        if value <= q50:
            return "Moderate"
        if value <= q75:
            return "High"
        return "Very high"

    return rows["estimated_project_cost"].map(label).astype("string")


def representative_examples(rows: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    """Select private examples deterministically while covering types, errors, and costs."""
    if limit < 1 or rows.empty:
        raise ValueError("Representative examples require rows and a positive limit")
    work = rows.copy()
    work["cost_level"] = _cost_levels(work)
    chosen: list[tuple[int, str]] = []

    for _, group in work.groupby("permit_type", sort=True):
        target = group["absolute_error_days"].median()
        candidate = (
            group.assign(distance=(group["absolute_error_days"] - target).abs())
            .sort_values(["distance", "absolute_error_days", "source_row"])
            .iloc[0]
        )
        chosen.append((int(candidate["source_row"]), "Typical error for permit type"))
    chosen = chosen[:limit]

    for ascending, reason in (
        (True, "Most accurate overall"),
        (False, "Largest error overall"),
    ):
        if len(chosen) >= min(limit, len(work)):
            break
        used = {row for row, _ in chosen}
        candidate = (
            work.loc[~work["source_row"].isin(used)]
            .sort_values(["absolute_error_days", "source_row"], ascending=[ascending, True])
            .iloc[0]
        )
        chosen.append((int(candidate["source_row"]), reason))

    cost_order = ("Not reported or $0", "Low", "Moderate", "High", "Very high")
    while len(chosen) < min(limit, len(work)):
        used = {row for row, _ in chosen}
        represented = set(work.loc[work["source_row"].isin(used), "cost_level"])
        missing_level = next(
            (
                level
                for level in cost_order
                if level not in represented and work["cost_level"].eq(level).any()
            ),
            None,
        )
        candidates = work.loc[~work["source_row"].isin(used)]
        if missing_level is not None:
            candidates = candidates.loc[candidates["cost_level"].eq(missing_level)]
        target = work["absolute_error_days"].median()
        candidate = (
            candidates.assign(distance=(candidates["absolute_error_days"] - target).abs())
            .sort_values(["distance", "source_row"])
            .iloc[0]
        )
        reason = (
            f"Cost diversity: {missing_level}"
            if missing_level is not None
            else "Typical error overall"
        )
        chosen.append((int(candidate["source_row"]), reason))

    indexed = work.set_index("source_row")
    examples = indexed.loc[[row for row, _ in chosen]].reset_index(drop=True)
    examples["selection_reason"] = [reason for _, reason in chosen]
    examples = examples.rename(
        columns={
            "predicted_processing_days": "predicted_processing_days",
            "actual_processing_days": "actual_processing_days",
        }
    )
    examples["estimated_project_cost"] = examples["estimated_project_cost"].round(2)
    for column in (
        "predicted_processing_days",
        "actual_processing_days",
        "absolute_error_days",
    ):
        examples[column] = examples[column].round(3)
    return examples.loc[:, EXAMPLE_COLUMNS]


def _days(value: float) -> str:
    return f"{value:,.1f}"


def _table_row(*values: str) -> str:
    return "| " + " | ".join(values) + " |"


def render_report(summary: dict[str, Any]) -> str:
    """Render a concise business report without publishing individual records."""
    overall = summary["overall"]
    actual = overall["actual_processing_days"]
    predicted = overall["predicted_processing_days"]
    error = overall["prediction_error_days"]
    excluded = overall["applications_without_qualifying_issuance"]
    applications = overall["applications"]
    mean_gap = (predicted["mean"] - actual["mean"]) / actual["mean"] if actual["mean"] else 0
    by_type = {group["permit_type"]: group for group in summary["by_permit_type"]}
    category_notes = []
    if {"Addition/Alteration", "New", "Temporary"} <= by_type.keys():
        addition = by_type["Addition/Alteration"]
        new = by_type["New"]
        temporary = by_type["Temporary"]
        category_notes = [
            f"Addition/Alteration predictions were about "
            f"{addition['mean_actual_minus_predicted_days']:.0f} days short on average, driven by "
            "long-duration cases. Predictions were higher than actual duration for "
            f"{new['overprediction_share']:.0%} of New permits and "
            f"{temporary['overprediction_share']:.0%} of Temporary permits. New permit estimates "
            "already tend to run high, and individual errors can be substantial in either direction.",
            "",
            "The share without qualifying issuance was about "
            f"{1 - new['label_coverage']:.0%} for New permits and "
            f"{1 - temporary['label_coverage']:.0%} for Temporary permits.",
            "",
        ]
    category_rows = [
        _table_row(
            "**Overall**",
            f"{overall['evaluable_samples']:,}",
            _days(actual["p25"]),
            _days(actual["median"]),
            _days(actual["p75"]),
            _days(predicted["median"]),
            _days(error["mean_absolute_error"]),
            f"{error['within_30_days_share']:.1%}",
            f"{overall['label_coverage']:.2%}",
        )
    ]
    for group in summary["by_permit_type"]:
        group_actual = group["actual_processing_days"]
        samples = group["evaluable_samples"]
        permit_type = group["permit_type"]
        if samples < SMALL_SAMPLE_THRESHOLD:
            permit_type += " **(limited evidence)**"
        category_rows.append(
            _table_row(
                permit_type,
                f"{samples:,}",
                _days(group_actual["p25"]),
                _days(group_actual["median"]),
                _days(group_actual["p75"]),
                _days(group["predicted_processing_days"]["median"]),
                _days(group["mean_absolute_error_days"]),
                f"{group['within_30_days_share']:.1%}",
                f"{group['label_coverage']:.2%}",
            )
        )
    distribution_rows = []
    labels = {
        "minimum": "Minimum",
        "p10": "10th percentile",
        "p25": "25th percentile",
        "median": "Median",
        "mean": "Mean",
        "p75": "75th percentile",
        "p90": "90th percentile",
        "maximum": "Maximum",
    }
    for key in ("minimum", "p10", "p25", "median", "mean", "p75", "p90", "maximum"):
        distribution_rows.append(_table_row(labels[key], _days(actual[key]), _days(predicted[key])))

    return "\n".join(
        [
            "# Study 2 business insights: predicted permit processing time",
            "",
            "## Direct answer",
            "",
            "The saved Study 2 model provides a rough retrospective planning estimate for "
            "building permits with valid issuance within 18 calendar months. In the "
            f"{overall['evaluable_samples']:,} evaluable 2024 H2 permits, historical actual "
            f"processing averaged **{_days(actual['mean'])} days** with a median of "
            f"**{_days(actual['median'])} days**. Model predictions averaged "
            f"**{_days(predicted['mean'])} days** with a median of "
            f"**{_days(predicted['median'])} days**. The predicted mean was about "
            f"{abs(mean_gap):.0%} {'lower' if mean_gap < 0 else 'higher'} than the observed mean.",
            "",
            f"Prediction error averaged **{_days(error['mean_absolute_error'])} days** in "
            "absolute terms. Half of the predictions were within "
            f"**{_days(error['median_absolute_error'])} days**, "
            f"{error['within_30_days_share']:.1%} were within 30 days, "
            f"{error['within_60_days_share']:.1%} were within 60 days, and 90% of absolute "
            f"errors were no more than **{_days(error['p90_absolute_error'])} days**.",
            "",
            f"{excluded:,} of {applications:,} applications ({excluded / applications:.2%}) had "
            "no valid issuance within 18 calendar months. This group can include later issuances. "
            "The duration estimates apply only to the qualifying cohort.",
            "",
            "## Overall actual and predicted processing-time distributions",
            "",
            "All values are calendar days.",
            "",
            "| Distribution point | Historical actual | Model predicted |",
            "|---|---:|---:|",
            *distribution_rows,
            "",
            "Historical actual time is the observed interval from acceptance to valid issuance. "
            "Model-predicted time is the saved estimate made from the approved Study 2 fields. "
            "Prediction error is the difference between those two values for an evaluable permit.",
            "",
            "## Processing time by permit type",
            "",
            "| Permit type | Evaluable samples | Actual P25 (days) | Median actual days | "
            "Actual P75 (days) | Median predicted days | MAE (days) | Within 30 days | Label coverage |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *category_rows,
            "",
            "P25–P75 spans the middle half of observed historical processing times. "
            "These percentiles describe variability across past permits and do not define a "
            "prediction interval for an individual permit. Within 30 days is the share of "
            "evaluable predictions with an absolute error of 30 calendar days or less. "
            "It describes reliability on the saved holdout and played no role in model selection.",
            "",
            f"Rows with fewer than {SMALL_SAMPLE_THRESHOLD} evaluable permits are flagged as "
            "limited evidence. Use those figures cautiously for planning.",
            "",
            *category_notes,
            "Absolute-error training favors a conditional median. That objective does not "
            "target the conditional mean or guarantee unbiased predictions.",
            "",
            "Tenant Improvment (source spelling) had the lowest category MAE at 25.4 days. "
            "New permits had the highest at 75.8 days. The selected model improved on both prespecified "
            "baselines for Addition/Alteration, New, and Change of Use Only. The permit-type "
            "historical median remained more accurate for Temporary and Tenant Improvment.",
            "",
            f"![Median actual and predicted processing days by permit type]({FIGURE_NAME})",
            "",
            "## Representative real predictions",
            "",
            "Eight real examples were selected deterministically from the saved predictions: one "
            "typical-error case per observed permit type, the most accurate remaining case, the "
            "largest-error remaining case, and a final case chosen to broaden estimated-cost "
            "coverage. The private table includes permit type, estimated cost, cost level, "
            "predicted days, actual days, absolute error, and the selection reason. It contains "
            "no permit identifiers or addresses and remains under `local/study2/`; individual "
            "values are intentionally not published in this report.",
            "",
            "## Business use and recommendations",
            "",
            "1. Give applicants a rough estimate alongside the historical range for similar "
            "permits. Use case-specific information to assess scheduling risk.",
            "2. For aggregate planning, start with historical actual duration distributions by "
            "permit type. A sum of median-oriented predictions can misstate total elapsed time. "
            "Elapsed time includes periods awaiting applicant action. Staffing decisions require "
            "separate data on labor hours and available capacity.",
            "3. Before operational use, verify that every Study 2 attribute reflects the value "
            "available at intake, then validate the frozen approach prospectively on untouched data.",
            "4. Monitor coverage and category-level error; retain human review for unusual, costly, "
            "or high-impact applications.",
            "",
            "## Limitations",
            "",
            "- The target is conditional time-to-issuance for permits receiving valid issuance "
            "within 18 calendar months; it does not predict whether a permit will be issued.",
            "- Study 2 uses the retrospective, field-availability assumption. Historical "
            "intake-time attribute values remain unverified and may include later revisions.",
            "- The 2024 H2 holdout had prior descriptive exposure and is consumed; it cannot be "
            "used for further model selection, tuning, or evaluation.",
            "- Individual prediction errors remain substantial, including long underpredictions.",
            "- Historical estimates are not guaranteed issuance dates and do not establish "
            "causal effects or operational readiness.",
            "",
            "This analysis uses only saved authorized predictions and approved attributes. It "
            "does not retrain a model, generate new predictions, or begin Phase 4.",
            "",
        ]
    )


def write_figure(summary: dict[str, Any], path: Path) -> None:
    groups = sorted(
        summary["by_permit_type"],
        key=lambda group: group["actual_processing_days"]["median"],
    )
    labels = [f"{group['permit_type']} (n={group['evaluable_samples']:,})" for group in groups]
    actual = [group["actual_processing_days"]["median"] for group in groups]
    predicted = [group["predicted_processing_days"]["median"] for group in groups]
    y = np.arange(len(groups))
    figure, axis = study1.plt.subplots(figsize=(10, 5.2), layout="constrained")
    axis.barh(y - 0.18, actual, height=0.34, color="#315f72", label="Historical actual median")
    axis.barh(y + 0.18, predicted, height=0.34, color="#d88a3d", label="Model predicted median")
    axis.set_yticks(y, labels)
    axis.set_xlabel("Calendar days from application acceptance to issuance")
    axis.set_title("Typical processing time by permit type\nStudy 2 retrospective 2024 H2 holdout")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(loc="lower right")
    for values, offset in ((actual, -0.18), (predicted, 0.18)):
        for position, value in enumerate(values):
            axis.text(value + 3, position + offset, f"{value:.1f}", va="center", fontsize=9)
    maximum = max(actual + predicted)
    axis.set_xlim(0, maximum * 1.18)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    study1.plt.close(figure)


def _atomic_text(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        target.write(content)
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        frame.to_csv(target, index=False, lineterminator="\n")
    os.replace(temporary, path)


def _write_outputs(
    summary: dict[str, Any],
    examples: pd.DataFrame,
    output_dir: Path,
    examples_path: Path,
) -> None:
    local_root = LOCAL.resolve()
    if not examples_path.resolve().is_relative_to(local_root):
        raise ValueError("Private examples output must remain under local/study2")
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_text(render_report(summary), output_dir / REPORT_NAME)
    _atomic_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        output_dir / SUMMARY_NAME,
    )
    with tempfile.NamedTemporaryFile(suffix=".png", dir=output_dir, delete=False) as target:
        temporary_figure = Path(target.name)
    try:
        write_figure(summary, temporary_figure)
        os.replace(temporary_figure, output_dir / FIGURE_NAME)
    finally:
        temporary_figure.unlink(missing_ok=True)
    _atomic_csv(examples, examples_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORTS)
    parser.add_argument("--examples", type=Path, default=LOCAL / EXAMPLES_NAME)
    args = parser.parse_args(argv)
    try:
        holdout, rows = load_business_rows()
        summary = build_summary(holdout, rows)
        examples = representative_examples(rows)
        _write_outputs(summary, examples, args.output_dir, args.examples)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"HOLD: {error}") from error
    versions = summary["runtime_versions"]
    print(
        f"READY: {summary['overall']['evaluable_samples']:,} saved predictions summarized; "
        f"Python {versions['python']}, pandas {versions['pandas']}, NumPy {versions['numpy']}, "
        f"Matplotlib {versions['matplotlib']}"
    )


if __name__ == "__main__":
    main()
