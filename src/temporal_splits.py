"""Reusable leakage-aware temporal splits for the locked regression design."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from audit import phase0_audit as audit

DEFAULT_CONFIG_PATH = Path("configs/temporal_splits.yaml")
DEFAULT_METADATA_PATH = Path("data/processed/phase2_feature_metadata.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/phase2_temporal_split_assignments.csv")

FOLD_IDENTITIES = {
    "2022 H1": ("2022_h1", "development"),
    "2022 H2": ("2022_h2", "development"),
    "2023 H1": ("2023_h1", "development"),
    "Final test": ("2025_final_test", "protected_final_test"),
}


def load_split_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    """Load the split configuration and verify that every approved fold is present."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    regression = config.get("regression") if isinstance(config, dict) else None
    folds = regression.get("folds") if isinstance(regression, dict) else None
    if not isinstance(folds, list) or not all(
        isinstance(fold, dict) and isinstance(fold.get("name"), str) for fold in folds
    ):
        raise ValueError(
            "Temporal split configuration must contain a list of named regression folds"
        )

    approved = {
        FOLD_IDENTITIES[label][0]: (FOLD_IDENTITIES[label][1], start, end)
        for label, start, end in audit.EVALUATION_WINDOWS
    }
    names = [fold["name"] for fold in folds]
    if len(names) != len(approved) or set(names) != set(approved):
        raise ValueError("Temporal split configuration must contain exactly the approved fold set")

    for fold in folds:
        name = fold["name"]
        role, start, end = approved[name]
        for field, expected in (
            ("role", role),
            ("prediction_origin", start),
            ("evaluation_start", start),
            ("evaluation_end_inclusive", end),
        ):
            if str(fold.get(field)) != expected:
                raise ValueError(f"Fold {name} must use the approved {field}: {expected}")
    return config


def maturity_date(applied: pd.Series) -> pd.Series:
    """Return each application's 18-calendar-month anniversary."""
    return applied + pd.DateOffset(months=18)


def fold_masks(metadata: pd.DataFrame, fold: dict[str, object]) -> dict[str, pd.Series]:
    """Return application and qualifying-label masks for one temporal fold."""
    applied = pd.to_datetime(metadata["AppliedDate"], errors="raise")
    issued = pd.to_datetime(metadata["IssuedDate"], errors="coerce")
    labels = metadata["RegressionLabelWithin18m"].astype(bool)
    origin = pd.Timestamp(fold["prediction_origin"])
    evaluation_start = pd.Timestamp(fold["evaluation_start"])
    evaluation_end = pd.Timestamp(fold["evaluation_end_inclusive"])

    training_applications = maturity_date(applied).lt(origin)
    training_labels = training_applications & labels
    evaluation_applications = applied.between(evaluation_start, evaluation_end, inclusive="both")
    evaluation_labels = evaluation_applications & labels

    if (training_applications & evaluation_applications).any():
        raise ValueError(f"Training/evaluation overlap in fold {fold['name']}")
    unavailable = training_labels & (issued.isna() | issued.ge(origin))
    if unavailable.any():
        raise ValueError(
            f"Fold {fold['name']} contains {int(unavailable.sum())} unavailable training labels"
        )
    nonqualifying = labels & (
        issued.isna() | issued.lt(applied) | issued.gt(maturity_date(applied))
    )
    if nonqualifying.any():
        raise ValueError(
            f"Fold {fold['name']} contains {int(nonqualifying.sum())} invalid qualifying labels"
        )
    return {
        "training_application": training_applications,
        "training_label": training_labels,
        "evaluation_application": evaluation_applications,
        "evaluation_label": evaluation_labels,
    }


def build_temporal_splits(
    metadata: pd.DataFrame,
    config: dict[str, object],
    *,
    reconcile: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Build row-level assignments and aggregate fold reconciliation results."""
    assignments = pd.DataFrame({"feature_row_index": metadata["feature_row_index"].astype("int64")})
    results = []
    for fold in config["regression"]["folds"]:
        masks = fold_masks(metadata, fold)
        for role, mask in masks.items():
            assignments[f"{fold['name']}__{role}"] = mask.to_numpy(dtype=bool)
        counts = {
            "training_applications": int(masks["training_application"].sum()),
            "training_labels": int(masks["training_label"].sum()),
            "evaluation_applications": int(masks["evaluation_application"].sum()),
            "evaluation_labels": int(masks["evaluation_label"].sum()),
        }
        expected = {key: int(value) for key, value in fold["expected_counts"].items()}
        matches = counts == expected
        if reconcile and not matches:
            raise ValueError(
                f"Temporal split reconciliation failed for {fold['name']}: "
                f"computed={counts}, expected={expected}"
            )
        latest = pd.to_datetime(
            metadata.loc[masks["training_application"], "AppliedDate"], errors="raise"
        ).max()
        results.append(
            {
                "name": fold["name"],
                "role": fold["role"],
                "prediction_origin": str(fold["prediction_origin"]),
                "evaluation_start": str(fold["evaluation_start"]),
                "evaluation_end_inclusive": str(fold["evaluation_end_inclusive"]),
                "latest_eligible_application": (
                    None if pd.isna(latest) else latest.date().isoformat()
                ),
                "counts": counts,
                "expected_counts": expected,
                "status": "MATCH" if matches else "MISMATCH",
            }
        )
    return assignments, results


def read_metadata(path: Path) -> pd.DataFrame:
    """Read the local Phase 2 metadata artifact with explicit types."""
    metadata = pd.read_csv(
        path,
        parse_dates=["AppliedDate", "IssuedDate"],
        dtype={"PermitNum": "string"},
    )
    values = metadata["RegressionLabelWithin18m"]
    if values.dtype != bool:
        normalized = values.astype("string").str.lower()
        if not normalized.isin(["true", "false"]).all():
            raise ValueError("RegressionLabelWithin18m must contain only booleans")
        metadata["RegressionLabelWithin18m"] = normalized.eq("true")
    return metadata


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        frame.to_csv(target, index=False, lineterminator="\n")
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        metadata = read_metadata(args.metadata)
        assignments, results = build_temporal_splits(metadata, load_split_config(args.config))
        _atomic_csv(assignments, args.output)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(json.dumps({"output": args.output.as_posix(), "folds": results}, indent=2))


if __name__ == "__main__":
    main()
