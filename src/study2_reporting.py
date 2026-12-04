"""Study 2 development tables and figures from aggregate results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src import phase3_regression as study1
from src.study2_data import LABEL

FIGURE_NAMES = (
    "development_mae.png",
    "matched_feature_improvement.png",
    "objective_comparison.png",
)


def name(identifier: str) -> str:
    baselines = {
        "global_historical_median": "Global Median",
        "permit_type_historical_median": "Permit-Type Median",
    }
    if identifier in baselines:
        return baselines[identifier]
    parts = identifier.split("__")
    return " / ".join(part.replace("_", " ") for part in parts[1:]) + (
        " (Set A)" if parts[0] == "set_a" else ""
    )


def _num(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _candidate_table(metrics: dict[str, Any]) -> list[str]:
    heading = (
        "| Candidate | H1 MAE | H1 RMSE | H1 R² | H2 MAE | H2 RMSE | H2 R² | Mean MAE | Qualifies |"
    )
    lines = [heading, "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in sorted(metrics["candidates"], key=lambda row: row["mean_mae_days"]):
        values = [
            _num(row["fold_metrics"][fold][metric])
            for fold in ("2022_h1", "2022_h2")
            for metric in ("mae_days", "rmse_days", "r2")
        ]
        if row["id"] in metrics["selection"]["qualifying_ml_ids"]:
            status = "Yes"
        elif row["feature_set"] == "attribute_enhanced":
            status = "No"
        else:
            status = "Baseline" if row["feature_set"] == "baseline" else "Diagnostic only"
        lines.append(
            "| " + " | ".join([name(row["id"]), *values, _num(row["mean_mae_days"]), status]) + " |"
        )
    return lines


def _comparison_table(rows: list[dict[str, Any]], *, objective: bool = False) -> list[str]:
    lines = [
        "| Comparison | Reference MAE | Alternative MAE | H1 gain | H2 gain | Mean gain | Relative gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        identifier = (
            row["id"].replace("__", " / ").replace("_", " ") if objective else name(row["id"])
        )
        gains = [
            row["reference_mae_days"][fold] - row["alternative_mae_days"][fold]
            for fold in ("2022_h1", "2022_h2")
        ]
        relative = row["relative_improvement"]
        percentage = "N/A" if relative is None else f"{relative:.2%}"
        lines.append(
            f"| {identifier} | {row['reference_mean_mae_days']:.3f} | "
            f"{row['alternative_mean_mae_days']:.3f} | {gains[0]:+.3f} | {gains[1]:+.3f} | "
            f"{row['improvement_days']:+.3f} | {percentage} |"
        )
    return lines


def render_report(metrics: dict[str, Any]) -> str:
    selected = metrics["selection"]
    rows = {row["id"]: row for row in metrics["candidates"]}
    winner = rows[selected["selected_id"]]
    strongest = rows[selected["strongest_baseline_id"]]
    global_mae = rows["global_historical_median"]["mean_mae_days"]
    type_mae = rows["permit_type_historical_median"]["mean_mae_days"]
    best_match = max(
        metrics["matched_feature_comparisons"], key=lambda row: row["improvement_days"]
    )
    positive_matches = sum(
        row["improvement_days"] > 0 for row in metrics["matched_feature_comparisons"]
    )
    positive_objectives = sum(
        row["improvement_days"] > 0 for row in metrics["objective_comparisons"]
    )
    reproduction = metrics["study1_reproduction"]
    if winner["id"] in selected["qualifying_ml_ids"]:
        gain = selected["comparisons_to_strongest_baseline"][winner["id"]]["relative_improvement"]
        rationale = (
            f"It improved mean MAE by {gain:.2%} against the strongest baseline and won both folds."
        )
    else:
        rationale = "No eligible ML candidate both improved mean MAE by at least 2% and won both folds against the strongest baseline."

    return "\n".join(
        [
            "# Study 2 permit attributes development results",
            "",
            f"**{LABEL}**",
            "",
            f"**Selected specification: {name(winner['id'])}**, with {winner['mean_mae_days']:.3f} "
            f"days mean MAE. The strongest baseline was {name(strongest['id'])} "
            f"at {strongest['mean_mae_days']:.3f} days. {rationale}",
            "",
            "The question is whether snapshot permit attributes help estimate calendar days to issuance "
            "for Building applications with valid issuance within the inclusive 18-month window. "
            "The two selection folds cover 2022 H1 and H2. The frozen Study 1 Set A Ridge check "
            f"reproduced MAE {reproduction['observed_mae_days']:.12f} days, a difference of "
            f"{reproduction['signed_difference_days']:.3g} days against the 1e-6-day absolute tolerance.",
            "",
            "## Development model comparison",
            "",
            f"*{LABEL}*",
            "",
            "MAE and RMSE are in calendar days. Mean MAE weights the two folds equally. The Set A "
            "absolute-error variants support the objective comparison and are ineligible for selection.",
            "",
            *_candidate_table(metrics),
            "",
            "## Matched feature comparisons",
            "",
            f"*{LABEL}*",
            "",
            "Each pair uses the same development rows, estimator configuration, objective, and target "
            "scale. Reference is Set A and alternative is attribute-enhanced. The original Set A "
            "scores are frozen Study 1 fold results. Positive gains denote lower MAE, in days.",
            "",
            *_comparison_table(metrics["matched_feature_comparisons"]),
            "",
            "## Squared-error versus absolute-error comparisons",
            "",
            f"*{LABEL}*",
            "",
            "Reference is squared error and alternative is absolute error, both with raw-day targets. "
            "Pairs match the feature set, fold, and XGBoost configuration.",
            "",
            *_comparison_table(metrics["objective_comparisons"], objective=True),
            "",
            "## Interpretation and limits",
            "",
            f"Global Median averaged {global_mae:.3f} days MAE and Permit-Type Median averaged "
            f"{type_mae:.3f} days. Permit subtype offers a simple way to summarize the supported "
            "training cases. Sparse or unseen types use the global training median.",
            "",
            f"Attributes lowered mean MAE in {positive_matches} of 14 matched comparisons. The largest "
            f"gain was {best_match['improvement_days']:+.3f} days for {name(best_match['id'])}. The "
            f"absolute-error objective lowered mean MAE in {positive_objectives} of the four raw-day "
            "comparisons. These development comparisons describe the two historical folds.",
            "",
            "This target concerns issuance duration conditional on qualifying issuance, so it cannot "
            "estimate issuance probability. The snapshot does not verify historical intake values. ZIP, "
            "subtype, class, and cost could have been updated, and zero reported cost can mean not "
            "collected. Prior descriptive exposure limits the interpretation of the retrospective 2024 "
            "H2 holdout. Development gains cannot establish causation or intake-time performance.",
            "",
            "The selection is frozen for independent development review. The 2024 H2 holdout remains "
            "protected and unauthorized. The consumed 2025 H1 test supplied no Study 2 scores.",
            "",
            "## Figures",
            "",
            *(f"- [{figure}]({figure})" for figure in FIGURE_NAMES),
            "",
        ]
    )


def _bar_figure(
    labels: list[str], values: list[float], path: Path, title: str, units: str, *, signed: bool
) -> None:
    plt = study1.plt
    fig, axis = plt.subplots(figsize=(10, max(3, 0.33 * len(labels) + 1.4)))
    axis.barh(labels, values, color=["#26766a" if value >= 0 else "#b35b3a" for value in values])
    axis.invert_yaxis()
    if signed:
        axis.axvline(0, color="#344653", linewidth=0.9)
    axis.set_xlabel(units)
    axis.set_title(f"{title}\n{LABEL}", loc="left")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_figures(metrics: dict[str, Any], directory: Path) -> None:
    rows = sorted(metrics["candidates"], key=lambda row: row["mean_mae_days"])
    _bar_figure(
        [name(row["id"]) for row in rows],
        [row["mean_mae_days"] for row in rows],
        directory / FIGURE_NAMES[0],
        "2022 development candidate comparison",
        "Mean MAE (calendar days, lower is better)",
        signed=False,
    )
    matched = sorted(
        metrics["matched_feature_comparisons"], key=lambda row: -row["improvement_days"]
    )
    _bar_figure(
        [name(row["id"]) for row in matched],
        [row["improvement_days"] for row in matched],
        directory / FIGURE_NAMES[1],
        "Matched permit-attribute gains",
        "Set A MAE minus enhanced MAE (calendar days)",
        signed=True,
    )
    objective = metrics["objective_comparisons"]
    _bar_figure(
        [row["id"].replace("__", " / ").replace("_", " ") for row in objective],
        [row["improvement_days"] for row in objective],
        directory / FIGURE_NAMES[2],
        "XGBoost objective comparison on raw days",
        "Squared-error MAE minus absolute-error MAE (calendar days)",
        signed=True,
    )
