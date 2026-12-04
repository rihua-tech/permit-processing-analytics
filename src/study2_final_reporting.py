"""Render Study 2 final reporting from saved authorized outputs only."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import phase3_regression as study1
from src.study2_data import LABEL

REPORTS = Path("reports/study2")
LOCAL = Path("local/study2")
GLOBAL = "global_historical_median"
PERMIT = "permit_type_historical_median"
REPORT = "final_report.md"
FIGURES = (
    "holdout_category_mae.png",
    "holdout_residuals.png",
    "holdout_permutation_importance.png",
)


def load_saved_outputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Reject inconsistent artifacts before reading private saved predictions."""
    holdout = json.loads((REPORTS / "holdout_metrics.json").read_bytes())
    development = json.loads((REPORTS / "development_metrics.json").read_bytes())
    selection_path = REPORTS / "model_selection.json"
    selection = json.loads(selection_path.read_bytes())
    selection_sha = study1.sha256_file(selection_path)
    receipt = json.loads((LOCAL / "holdout_attempt.json").read_bytes())
    predictions = LOCAL / "holdout_predictions.csv"
    selected = selection["selected_specification"]["id"]
    if (
        holdout["status"] != "completed"
        or holdout["receipt"] != receipt
        or receipt["selection_sha256"] != selection_sha
        or receipt["authorization_sha256"]
        != study1.sha256_file(LOCAL / "holdout_authorization.json")
        or holdout["predictions_sha256"] != study1.sha256_file(predictions)
        or holdout["selected_id"] != selected
        or development["selection"]["selected_id"] != selected
        or set(holdout["metrics"]) != {GLOBAL, PERMIT, selected}
    ):
        raise ValueError("Saved Study 2 holdout artifacts do not reconcile")
    rows = pd.read_csv(predictions)
    if (
        set(rows) != {"actual_days", *holdout["metrics"]}
        or len(rows) != holdout["counts"]["evaluation_label"]
    ):
        raise ValueError("Saved prediction schema or label count mismatch")
    if not np.isfinite(rows.to_numpy()).all():
        raise ValueError("Saved predictions or labels contain nonfinite values")
    return holdout, development, selection, rows


def names(selected: str) -> dict[str, str]:
    return {GLOBAL: "Global Median", PERMIT: "Permit-Type Median", selected: "Selected XGBoost"}


def _number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _row(*values: str) -> str:
    return "| " + " | ".join(values) + " |"


def render_report(
    holdout: dict[str, Any],
    development: dict[str, Any],
    selection: dict[str, Any],
    predictions: pd.DataFrame,
) -> str:
    selected = holdout["selected_id"]
    labels = names(selected)
    counts = holdout["counts"]
    metrics = holdout["metrics"]
    by_id = {row["id"]: row["mean_mae_days"] for row in development["candidates"]}
    scores = []
    residuals = []
    for key, label in labels.items():
        metric = metrics[key]
        scores.append(
            _row(
                label,
                _number(by_id[key]),
                _number(metric["mae_days"]),
                _number(metric["rmse_days"]),
                _number(metric["r2"]),
            )
        )
        errors = predictions["actual_days"] - predictions[key]
        residuals.append(
            _row(
                label,
                f"{errors.mean():+.3f}",
                f"{errors.median():+.3f}",
                f"{errors.gt(0).sum():,}",
                f"{errors.lt(0).sum():,}",
                f"{errors.eq(0).sum():,}",
                f"{errors.abs().quantile(0.9):.3f}",
            )
        )
    gains = []
    for subject, baseline in ((PERMIT, GLOBAL), (selected, PERMIT), (selected, GLOBAL)):
        comparison = metrics[subject]["baseline_comparisons"][baseline]
        gains.append(
            _row(
                labels[subject],
                labels[baseline],
                _number(comparison["mae_improvement_days"]),
                f"{comparison['relative_mae_improvement']:.2%}",
            )
        )
    categories = []
    for group in holdout["category_metrics"]:
        categories.append(
            _row(
                group["permit_category"] or "(Missing)",
                f"{group['applications']:,}",
                f"{group['qualifying_labels']:,}",
                f"{group['coverage']:.2%}",
                *(_number(group["metrics"][key]["mae_days"]) for key in labels),
                _number(group["metrics"][selected]["rmse_days"]),
                _number(group["metrics"][selected]["r2"]),
            )
        )
    importance = sorted(
        holdout["permutation_importance"],
        key=lambda row: row["mean_mae_increase_days"],
        reverse=True,
    )
    lines = [
        "# Study 2 retrospective holdout results",
        "",
        f"**{LABEL}**",
        "",
        "## Selection and cohort",
        "",
        "The frozen development selection was attribute-enhanced XGBoost with the absolute-error "
        "objective, depth 3, and raw-day targets. Selection used 2022 H1 and H2 development MAE. "
        "The Project Owner separately authorized one 2024 H2 evaluation and post-selection "
        "permutation diagnostics after independent review.",
        "",
        "The scoring window was July 1 through December 31, 2024. Strict 18-calendar-month training "
        f"maturity at July 1, 2024 limited training to applications through December 31, 2022. "
        f"Training had {counts['training_label']:,} qualifying labels from "
        f"{counts['training_application']:,} applications. The holdout scored "
        f"{counts['evaluation_label']:,} qualifying labels from {counts['evaluation_application']:,} "
        f"applications ({holdout['coverage']:.2%}). Coverage counts valid issuance within the "
        "inclusive 18-calendar-month window.",
        "",
        "## Development and holdout metrics",
        "",
        f"*{LABEL}*",
        "",
        "| Model | 2022 development mean MAE | Holdout MAE | Holdout RMSE | Holdout R² |",
        "|---|---:|---:|---:|---:|",
        *scores,
        "",
        "MAE and RMSE are in calendar days. Development MAE is the equal-weight average of the "
        "two folds. Holdout is a separate cohort with a later training window.",
        "",
        "| Holdout comparison | Reference | MAE reduction (days) | Relative reduction |",
        "|---|---|---:|---:|",
        *gains,
        "",
        "Permit type alone accounts for the first improvement. The ML gain beyond the strongest "
        "baseline is the second comparison. Their day reductions add to the total gain over "
        "Global Median. The percentages have different denominators.",
        "",
        "The matched Set A feature comparisons and the squared-error versus absolute-error "
        "comparisons are descriptive development results. The two Set A absolute-error "
        "references were diagnostic fits made in Study 2. The frozen Study 1 comparison "
        "scores come from the original model and objective grid. No matched Set A model was "
        "scored on the Study 2 holdout.",
        "",
        "## Permit-category performance",
        "",
        f"*{LABEL}*",
        "",
        "| Permit category | Applications | Labels | Coverage | Global MAE | Type MAE | XGBoost MAE | XGBoost RMSE | XGBoost R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *categories,
        "",
        "The selected model lowered MAE relative to both baselines for Addition/Alteration, "
        "New, and Change of Use Only. Permit-Type Median still had lower MAE for Temporary "
        "and Tenant Improvment (the source spelling). Temporary and Change of Use Only have "
        "small labeled samples, and coverage varies by category. These slices support review "
        "of uneven performance. They do not authorize a category-specific model switch.",
        "",
        "## Residual analysis",
        "",
        f"*{LABEL}*",
        "",
        "Residual is actual minus predicted calendar days. Positive residuals indicate underprediction.",
        "",
        "| Model | Mean residual | Median residual | Under | Over | Exact | P90 absolute error |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *residuals,
        "",
        "The selected model overpredicted more often than it underpredicted, but the positive "
        "mean residual shows that long underpredictions outweighed those overpredictions in days. "
        "The 90th percentile absolute error is still about 136 days. A point estimate is not a "
        "reliable promise for an individual applicant.",
        "",
        "## Post-selection permutation importance",
        "",
        f"*{LABEL}*",
        "",
        "Each of the 12 original predictors was permuted separately before fixed preprocessing, "
        "with 10 repeats and seed 20261203. Values are changes in MAE from the unpermuted "
        "holdout score. Standard deviations describe variation across repeats, not confidence intervals.",
        "",
        "| Predictor | Mean MAE increase (days) | SD (days) |",
        "|---|---:|---:|",
        *(
            _row(
                row["predictor"],
                _number(row["mean_mae_increase_days"]),
                _number(row["std_mae_increase_days"]),
            )
            for row in importance
        ),
        "",
        "Estimated cost and permit subtype had the largest measured importance for this fitted "
        "model. Correlated predictors can mask or redistribute apparent importance. The results "
        "describe reliance on snapshot values and cannot establish causation or historical "
        "availability at intake. This diagnostic did not change model selection.",
        "",
        "## Business interpretation and limitations",
        "",
        "Use Permit-Type Median as a transparent retrospective benchmark. The selected model "
        "demonstrates incremental accuracy for the labeled cohort, especially for New and "
        "Addition/Alteration permits, and merits review for planning use. Before operational "
        "use, verify which attribute values actually exist at intake and validate the model "
        "with those values. Review error by permit category and retain human judgment for "
        "long or atypical cases.",
        "",
        "The target describes time to issuance conditional on valid issuance within 18 months. "
        "It does not estimate issuance probability or durations for applications without qualifying "
        "labels. The 2024 H2 period had prior pooled descriptive exposure. Historical values may "
        "reflect revisions or backfills, and zero cost may mean not collected. The consumed Study 1 "
        "2025 H1 test supplied no Study 2 scores. The two studies' holdout MAEs are from different "
        "cohorts and are not a head-to-head comparison.",
        "",
        "## Provenance and figures",
        "",
        f"- Frozen development specification: `{selection['selected_specification']['id']}`.",
        f"- Holdout attempt started at `{holdout['receipt']['started_at_utc']}`.",
        f"- Selection SHA-256: `{holdout['receipt']['selection_sha256']}`.",
        f"- Aggregate holdout metrics SHA-256: `{study1.sha256_file(REPORTS / 'holdout_metrics.json')}`.",
        f"- Local prediction SHA-256: `{holdout['predictions_sha256']}`.",
        *[f"- [{figure}]({figure})" for figure in FIGURES],
        "",
    ]
    return "\n".join(lines)


def write_figures(holdout: dict[str, Any], rows: pd.DataFrame, directory: Path) -> None:
    plt = study1.plt
    selected = holdout["selected_id"]
    labels = names(selected)
    colors = ("#8292a1", "#2b8097", "#235a49")
    category = holdout["category_metrics"]
    y = np.arange(len(category))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for i, (key, label) in enumerate(labels.items()):
        values = [group["metrics"][key]["mae_days"] for group in category]
        ax.barh(
            y + (i - 1) * 0.24,
            [np.nan if v is None else v for v in values],
            height=0.23,
            label=label,
            color=colors[i],
        )
    ax.set_yticks(
        y,
        [
            f"{group['permit_category'] or '(Missing)'} (n={group['qualifying_labels']:,})"
            for group in category
        ],
    )
    ax.invert_yaxis()
    ax.set(xlabel="MAE in calendar days", title=f"Holdout error by permit category\n{LABEL}")
    ax.legend()
    fig.savefig(directory / FIGURES[0], dpi=150)
    plt.close(fig)

    residuals = {key: rows["actual_days"] - rows[key] for key in labels}
    bins = np.arange(
        25 * np.floor(min(res.min() for res in residuals.values()) / 25),
        25 * np.ceil(max(res.max() for res in residuals.values()) / 25) + 25,
        25,
    )
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for (key, label), color in zip(labels.items(), colors, strict=True):
        ax.hist(residuals[key], bins=bins, histtype="step", linewidth=1.7, label=label, color=color)
    ax.axvline(0, color="#35434b", linestyle="--", linewidth=1)
    ax.set(
        xlabel="Actual minus predicted calendar days (positive = underprediction)",
        ylabel="Qualifying applications per 25-day bin",
        title=f"Holdout residuals\n{LABEL}",
    )
    ax.legend()
    fig.savefig(directory / FIGURES[1], dpi=150)
    plt.close(fig)

    importance = sorted(
        holdout["permutation_importance"], key=lambda r: r["mean_mae_increase_days"]
    )
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    ax.barh(
        [r["predictor"] for r in importance],
        [r["mean_mae_increase_days"] for r in importance],
        xerr=[r["std_mae_increase_days"] for r in importance],
        color=colors[2],
        capsize=3,
    )
    ax.axvline(0, color="#35434b", linewidth=0.9)
    ax.set(
        xlabel="Mean increase in MAE (days), bars show ±1 repeat SD",
        title=f"Original-predictor permutation importance\n{LABEL}",
    )
    fig.savefig(directory / FIGURES[2], dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORTS)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if not any(output.is_relative_to(root.resolve()) for root in (REPORTS, LOCAL)):
        raise SystemExit("Output directory must be under reports/study2 or local/study2")
    paths = tuple(output / name for name in (REPORT, *FIGURES))
    if any(path.exists() or path.is_symlink() for path in paths):
        raise SystemExit("Study 2 final report or figure already exists")
    holdout, development, selection, predictions = load_saved_outputs()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        (directory / REPORT).write_text(
            render_report(holdout, development, selection, predictions),
            encoding="utf-8",
            newline="\n",
        )
        write_figures(holdout, predictions, directory)
        study1.publish_development_outputs([directory / p.name for p in paths], paths)


if __name__ == "__main__":
    main()
