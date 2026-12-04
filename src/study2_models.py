"""Approved Study 2 estimators, fold-local preprocessing, and selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src import phase1_cleaning
from src import phase3_regression as study1
from src.study2_data import Fold

BASELINES = ("global_historical_median", "permit_type_historical_median")
MISSING = "missing:"
OTHER = "other:"


class PermitCategories(TransformerMixin, BaseEstimator):
    """Reserve explicit Missing/Other columns and learn support from fit rows only."""

    def __init__(self, minimum: int, zip_pattern: str):
        self.minimum = minimum
        self.zip_pattern = zip_pattern

    def _normalized(self, frame: pd.DataFrame) -> pd.DataFrame:
        values = frame.astype("string").apply(lambda col: col.str.strip()).fillna("")
        valid_zip = values["OriginalZip"].str.fullmatch(self.zip_pattern)
        values["OriginalZip"] = values["OriginalZip"].where(valid_zip, "")
        return values

    def fit(self, frame: pd.DataFrame, y: Any = None) -> PermitCategories:
        values = self._normalized(frame)
        self.supported_ = {}
        levels = []
        for field in values:
            counts = values[field][values[field].ne("")].value_counts()
            supported = sorted(counts[counts.ge(self.minimum)].index)
            self.supported_[field] = set(supported)
            levels.append([MISSING, OTHER, *(f"value:{v}" for v in supported)])
        self.encoder_ = OneHotEncoder(
            categories=levels, handle_unknown="ignore", sparse_output=False
        )
        self.encoder_.fit(self._bucket(values))
        return self

    def _bucket(self, values: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                field: ("value:" + values[field])
                .where(values[field].isin(self.supported_[field]), OTHER)
                .where(values[field].ne(""), MISSING)
                for field in values
            }
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.encoder_.transform(self._bucket(self._normalized(frame)))


class ProjectCost(TransformerMixin, BaseEstimator):
    """Transform cost before fold-local imputation and optional scaling."""

    def __init__(self, scale: bool, fallback: float):
        self.scale = scale
        self.fallback = fallback

    @staticmethod
    def _values(frame: pd.DataFrame) -> np.ndarray:
        text = frame["EstProjectCost"].astype("string").str.strip()
        # Explicit NaN tokens are nonfinite, whereas unexpected text is a parse error.
        text = text.mask(text.str.fullmatch(r"[+-]?nan", flags=re.IGNORECASE, na=False))
        parsed, _ = phase1_cleaning.parse_est_project_cost(text)
        amounts = parsed.to_numpy(dtype=float, na_value=np.nan)
        return np.log1p(np.where(np.isfinite(amounts) & (amounts >= 0), amounts, np.nan))

    def fit(self, frame: pd.DataFrame, y: Any = None) -> ProjectCost:
        values = self._values(frame)
        present = values[np.isfinite(values)]
        self.median_ = float(np.median(present)) if present.size else self.fallback
        if self.scale:
            self.scaler_ = StandardScaler().fit(self._imputed(values).reshape(-1, 1))
        return self

    def _imputed(self, values: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(values), self.median_, values)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = self._values(frame)
        imputed = self._imputed(values)
        if self.scale:
            imputed = self.scaler_.transform(imputed.reshape(-1, 1)).ravel()
        return np.column_stack([imputed, np.isnan(values)])


def _permit_types(frame: pd.DataFrame) -> pd.Series:
    return frame["PermitTypeDesc"].astype("string").str.strip().fillna("")


class HistoricalMedian(BaseEstimator):
    """Global or supported permit-type median with the global fallback."""

    def __init__(self, minimum_type_labels: int | None = None):
        self.minimum_type_labels = minimum_type_labels

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> HistoricalMedian:
        self.global_median_ = float(np.median(y))
        self.type_medians_ = {}
        if self.minimum_type_labels is not None:
            types = _permit_types(frame)
            labels = pd.DataFrame({"type": types.to_numpy(), "days": y})
            stats = (
                labels.loc[labels["type"].ne("")].groupby("type")["days"].agg(["size", "median"])
            )
            self.type_medians_ = stats.loc[
                stats["size"].ge(self.minimum_type_labels), "median"
            ].to_dict()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.type_medians_:
            return np.full(len(frame), self.global_median_)
        return (
            _permit_types(frame).map(self.type_medians_).fillna(self.global_median_).to_numpy(float)
        )


@dataclass(frozen=True)
class Candidate:
    id: str
    family: str
    feature_set: str
    configuration_id: str
    configuration_order: int
    target_scale: str
    parameters: dict[str, Any]


def make_candidate(config: dict[str, Any], feature_set: str, row: dict[str, str]) -> Candidate:
    family = row["family"]
    options = config["ml_families"][family]
    group = config["estimator_configurations"][options["configuration_group"]]
    index, entry = next(
        (idx, item)
        for idx, item in enumerate(group["configurations"])
        if item["id"] == row["configuration_id"]
    )
    params = group.get("shared_parameters", {}) | entry["parameters"]
    if "objective" in options:
        params["objective"] = options["objective"]
    scale = row["target_scale"]
    return Candidate(
        f"{feature_set}__{family}__{entry['id']}__{scale}",
        family,
        feature_set,
        entry["id"],
        index,
        scale,
        params,
    )


def candidates(config: dict[str, Any]) -> list[Candidate]:
    baselines = [Candidate(name, name, "baseline", name, 0, "raw", {}) for name in BASELINES]
    return baselines + [
        make_candidate(config, config[key]["feature_set"], row)
        for key in ("eligible_ml", "diagnostic_ml")
        for row in config[key]["candidates"]
    ]


def predictor_names(config: dict[str, Any], candidate: Candidate) -> list[str]:
    if candidate.family == BASELINES[0]:
        return []
    if candidate.family == BASELINES[1]:
        return ["PermitTypeDesc"]
    base = list(config["predictors"]["set_a"])
    if candidate.feature_set == "attribute_enhanced":
        base += list(config["predictors"]["attribute_enhanced"]["additions"])
    return base


def _preprocessing(config: dict[str, Any], candidate: Candidate) -> ColumnTransformer:
    transform = config["preprocessing"]
    ridge = candidate.family == "ridge"
    if ridge:
        base = transform["set_a"]["ridge"]
        columns = [
            (
                "calendar",
                OneHotEncoder(**base["calendar"]["parameters"]),
                base["calendar"]["fields"],
            ),
            ("workload", StandardScaler(), base["workload"]["fields"]),
        ]
    else:
        columns = [("set_a", "passthrough", list(config["predictors"]["set_a"]))]
    if candidate.feature_set == "attribute_enhanced":
        enhanced = transform["attribute_enhanced"]
        categories = enhanced["categorical"]
        cost = enhanced["project_cost"]
        columns.extend(
            [
                (
                    "categories",
                    PermitCategories(
                        categories["rare_nonmissing_training_count_below"],
                        config["predictors"]["attribute_enhanced"]["additions"]["OriginalZip"][
                            "fullmatch_pattern"
                        ],
                    ),
                    categories["fields"],
                ),
                (
                    "cost",
                    ProjectCost(ridge, cost["all_missing_training_fallback_on_transformed_scale"]),
                    [cost["field"]],
                ),
            ]
        )
    return ColumnTransformer(columns, remainder="drop")


def build_model(config: dict[str, Any], candidate: Candidate) -> Any:
    if candidate.family == BASELINES[0]:
        return HistoricalMedian()
    if candidate.family == BASELINES[1]:
        minimum = config["baselines"][candidate.family]["minimum_qualifying_training_labels"]
        return HistoricalMedian(minimum)
    estimator_type = {
        "ridge": Ridge,
        "random_forest": RandomForestRegressor,
        "xgboost_squared_error": XGBRegressor,
        "xgboost_absolute_error": XGBRegressor,
    }[candidate.family]
    return Pipeline(
        [
            ("preprocessing", _preprocessing(config, candidate)),
            ("regressor", estimator_type(**candidate.parameters)),
        ]
    )


def predict(model: Any, frame: pd.DataFrame, candidate: Candidate) -> np.ndarray:
    return study1.postprocess_predictions(model.predict(frame), candidate.target_scale)


def fit_candidate(
    config: dict[str, Any], candidate: Candidate, fold: Fold
) -> tuple[Any, np.ndarray]:
    columns = predictor_names(config, candidate)
    train = fold.x_train.loc[:, columns]
    model = build_model(config, candidate)
    model.fit(train, study1.transform_target(fold.y_train, candidate.target_scale))
    return model, predict(model, fold.x_evaluation.loc[:, columns], candidate)


def relative_improvement(reference: float, candidate: float) -> float | None:
    if reference == 0:
        return 0.0 if candidate == 0 else None
    return (reference - candidate) / reference


def select(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select full-precision lowest MAE after comparison with one strongest baseline."""
    rule = config["selection"]
    tie = rule["exact_ties"]
    folds = [fold["id"] for fold in config["temporal"]["development_folds"]]

    def order(row: dict[str, Any]) -> tuple[float, int, int, int]:
        return (
            row["mean_mae_days"],
            tie["family_order"].index(row["family"]),
            tie["target_scale_order"].index(row["target_scale"]),
            row["configuration_order"],
        )

    baseline = min((row for row in rows if row["family"] in BASELINES), key=order)
    limit = rule["minimum_ml_relative_improvement"]["fraction"]
    qualifying = []
    comparisons = {}
    for row in rows:
        if row["feature_set"] != "attribute_enhanced":
            continue
        delta = relative_improvement(baseline["mean_mae_days"], row["mean_mae_days"])
        wins = {
            fold: row["fold_metrics"][fold]["mae_days"] < baseline["fold_metrics"][fold]["mae_days"]
            for fold in folds
        }
        qualifies = baseline["mean_mae_days"] > 0 and delta >= limit and all(wins.values())
        comparisons[row["id"]] = {
            "relative_improvement": delta,
            "strict_fold_wins": wins,
            "qualifies": qualifies,
        }
        if qualifies:
            qualifying.append(row)
    selected = min(qualifying, key=order) if qualifying else baseline
    return {
        "selected_id": selected["id"],
        "strongest_baseline_id": baseline["id"],
        "qualifying_ml_ids": [row["id"] for row in sorted(qualifying, key=order)],
        "comparisons_to_strongest_baseline": comparisons,
        "reason": "lowest_mean_mae_among_qualifying_ml"
        if qualifying
        else "no_ml_candidate_qualified",
    }
