"""Read scoped Study 2 data from the fingerprint-verified Study 1 inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit import phase0_audit as audit
from src import phase3_regression as study1
from src import temporal_splits

CONFIG = Path("configs/study2_permit_attributes.yaml")
AMENDMENT = Path("docs/study2_amendment.md")
CONFIG_SHA256 = "7459a169f443de654c2661033582edbdc1ad8da1114ddc734c8ecd8c9bca0a31"
AMENDMENT_SHA256 = "2ab755b94da19b66340132c5536f903c745ccc07dd5b77013ca535b50b9e8bcc"
METHODOLOGY_COMMIT = "03fe84ffc371757c9f056be14d0ec73dadac1c97"
LABEL = "retrospective, field-availability assumption"
FOLD_ROLES = (
    "training_application",
    "training_label",
    "evaluation_application",
    "evaluation_label",
)
ATTRIBUTES = ("PermitTypeDesc", "PermitClass", "OriginalZip", "EstProjectCost")


@dataclass(frozen=True)
class Population:
    features: pd.DataFrame
    metadata: pd.DataFrame
    assignments: pd.DataFrame


@dataclass(frozen=True)
class Fold:
    x_train: pd.DataFrame
    y_train: np.ndarray
    x_evaluation: pd.DataFrame
    y_evaluation: np.ndarray
    evaluation_applications: pd.DataFrame
    counts: dict[str, int]


def load_config() -> dict[str, Any]:
    """Reject an unapproved method or changed Study 1 reference before analysis."""
    for path, expected in ((CONFIG, CONFIG_SHA256), (AMENDMENT, AMENDMENT_SHA256)):
        if study1.sha256_file(path) != expected:
            raise ValueError(f"Frozen Study 2 methodology fingerprint mismatch: {path}")
    config = study1._read_yaml(CONFIG)
    if config["approval"]["amendment_sha256"] != AMENDMENT_SHA256:
        raise ValueError("Configuration must refer to the approved amendment")
    for name, expected in config["study1_reference"]["sha256"].items():
        if study1.sha256_file(Path(name)) != expected:
            raise ValueError(f"Frozen Study 1 fingerprint mismatch: {name}")
    return config


def verify_input_fingerprints() -> dict[str, Any]:
    """Hash opaque input bytes without reading outcome values."""
    frozen = json.loads(study1.DEFAULT_SELECTION_PATH.read_text(encoding="utf-8"))
    fingerprints = study1.verify_input_fingerprints(
        study1.DEFAULT_PHASE2_SUMMARY_PATH,
        study1.DEFAULT_FEATURES_PATH,
        study1.DEFAULT_METADATA_PATH,
        study1.DEFAULT_ASSIGNMENTS_PATH,
        study1.DEFAULT_RAW_PATH,
    )
    fingerprints.update(
        feature_configuration_sha256=study1.sha256_file(study1.DEFAULT_FEATURE_CONFIG_PATH),
        split_configuration_sha256=study1.sha256_file(study1.DEFAULT_SPLIT_CONFIG_PATH),
    )
    if fingerprints != frozen["approved_input_artifact_fingerprints"]:
        raise ValueError(
            "Phase 2 or raw input fingerprint differs from the frozen Study 1 manifest"
        )
    return fingerprints


def _read_attributes(permits: pd.Series, path: Path) -> pd.DataFrame:
    # Select identifiers and predictors only. Issuance or target columns are never loaded here.
    columns = ["PermitNum", "AppliedDate", "PermitTypeMapped", *ATTRIBUTES]
    raw = pd.read_csv(path, usecols=columns, dtype="string", keep_default_na=False)
    rows = raw.loc[raw["PermitNum"].isin(permits)].set_index("PermitNum")
    if not rows.index.is_unique or set(rows.index) != set(permits):
        raise ValueError("Raw predictor attributes do not match the scoped Phase 2 permit IDs")
    return rows.loc[permits].reset_index(drop=True)


def _read_population(
    train_end: str,
    evaluation_start: str,
    evaluation_end: str,
    fold_ids: tuple[str, ...],
    *,
    metadata_path: Path = study1.DEFAULT_METADATA_PATH,
    features_path: Path = study1.DEFAULT_FEATURES_PATH,
    assignments_path: Path = study1.DEFAULT_ASSIGNMENTS_PATH,
    raw_path: Path = study1.DEFAULT_RAW_PATH,
) -> Population:
    # Read dates separately, then exclude out-of-scope rows at CSV ingestion for outcomes.
    dates = pd.read_csv(metadata_path, usecols=["AppliedDate"], dtype="string")["AppliedDate"]
    include = dates.le(train_end) | dates.between(evaluation_start, evaluation_end)
    excluded_lines = (np.flatnonzero(~include.to_numpy(dtype=bool)) + 1).tolist()
    meta = pd.read_csv(
        metadata_path, skiprows=excluded_lines, dtype={"PermitNum": "string"}, keep_default_na=False
    )
    features = pd.read_csv(features_path, skiprows=excluded_lines)
    columns = [
        "feature_row_index",
        *(f"{name}__{role}" for name in fold_ids for role in FOLD_ROLES),
    ]
    assignments = pd.read_csv(assignments_path, skiprows=excluded_lines, usecols=columns)
    assignments = study1._normalize_boolean_columns(assignments, columns[1:])
    meta = study1._normalize_boolean_columns(meta, ["ValidIssuance", "RegressionLabelWithin18m"])
    positions = np.flatnonzero(include.to_numpy(dtype=bool))
    if (
        not np.array_equal(meta["feature_row_index"], positions)
        or not np.array_equal(assignments["feature_row_index"], positions)
        or len(features) != len(meta)
        or not np.array_equal(meta["AppliedDate"], dates.loc[include])
    ):
        raise ValueError("Scoped Phase 2 artifacts failed row alignment")
    if tuple(features.columns) != study1.phase2_features.FEATURE_SET_A:
        raise ValueError("Scoped features do not match the approved Set A allowlist")
    if not np.isfinite(features.to_numpy(dtype=float)).all() or not features.ge(0).all().all():
        raise ValueError("Scoped Set A contains missing or invalid values")
    if not meta["PermitNum"].is_unique or meta["PermitNum"].str.strip().eq("").any():
        raise ValueError("Scoped permit identifiers are blank or nonunique")

    attrs = _read_attributes(meta["PermitNum"], raw_path)
    applied_from_raw = pd.to_datetime(attrs["AppliedDate"], format="ISO8601").dt.normalize()
    meta["AppliedDate"] = pd.to_datetime(meta["AppliedDate"], format="%Y-%m-%d")
    meta["IssuedDate"] = pd.to_datetime(meta["IssuedDate"], format="%Y-%m-%d")
    if (
        not applied_from_raw.equals(meta["AppliedDate"])
        or not attrs["PermitTypeMapped"].eq("Building").all()
    ):
        raise ValueError("Raw and Phase 2 application date or population mismatch")
    if not (attrs["PermitTypeDesc"] == meta["PermitTypeDesc"]).all():
        raise ValueError("Raw and Phase 2 permit subtypes differ")
    features = pd.concat([features, attrs[list(ATTRIBUTES)]], axis=1)
    return Population(features, meta, assignments)


def load_development_population(config: dict[str, Any]) -> Population:
    folds = config["temporal"]["development_folds"]
    return _read_population(
        max(f["latest_eligible_training_application"] for f in folds),
        min(f["evaluation_start_inclusive"] for f in folds),
        max(f["evaluation_end_inclusive"] for f in folds),
        tuple(f["id"] for f in folds),
    )


def make_fold(population: Population, spec: dict[str, Any], *, reconcile: bool) -> Fold:
    meta = population.metadata
    window = {
        "name": spec["id"],
        "prediction_origin": spec["origin"],
        "evaluation_start": spec["evaluation_start_inclusive"],
        "evaluation_end_inclusive": spec["evaluation_end_inclusive"],
    }
    masks = temporal_splits.fold_masks(meta, window)
    applied, issued = meta["AppliedDate"], meta["IssuedDate"]
    valid = issued.ge(applied) & issued.le(audit.CUTOFF)
    labels = valid & issued.le(temporal_splits.maturity_date(applied))
    if not valid.equals(meta["ValidIssuance"]) or not labels.equals(
        meta["RegressionLabelWithin18m"]
    ):
        raise ValueError("Phase 2 qualification flags do not match the approved target definition")
    if reconcile:
        for role, mask in masks.items():
            if not mask.equals(population.assignments[f"{spec['id']}__{role}"]):
                raise ValueError(f"Study 1 assignment mismatch: {spec['id']} {role}")
    latest = applied.loc[masks["training_application"]].max()
    if latest != pd.Timestamp(spec["latest_eligible_training_application"]):
        raise ValueError(f"Latest eligible training application mismatch: {spec['id']}")
    counts = {role: int(mask.sum()) for role, mask in masks.items()}
    if reconcile and (
        counts["training_label"] != spec["frozen_training_label_count"]
        or counts["evaluation_label"] != spec["frozen_scored_label_count"]
    ):
        raise ValueError(f"Frozen Study 1 label counts differ: {spec['id']}")
    if not counts["training_label"] or not counts["evaluation_label"]:
        raise ValueError("A fold must have training and evaluation labels")

    for role in ("training_label", "evaluation_label"):
        qualified = masks[role]
        stored = pd.to_numeric(meta.loc[qualified, "DaysToIssuance"], errors="raise")
        derived = (issued.loc[qualified] - applied.loc[qualified]).dt.days
        if not np.array_equal(stored, derived):
            raise ValueError("Stored labels do not match calendar days to issuance")
    x_train, y_train, x_evaluation, y_evaluation = study1._fold_arrays(
        population.features, meta, masks
    )
    return Fold(
        x_train,
        y_train,
        x_evaluation,
        y_evaluation,
        meta.loc[
            masks["evaluation_application"], ["PermitTypeDesc", "RegressionLabelWithin18m"]
        ].copy(),
        counts,
    )
