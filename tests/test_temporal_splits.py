from __future__ import annotations

import pandas as pd
import pytest
import yaml

from audit import phase0_audit as audit
from src import temporal_splits


def make_metadata(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.insert(0, "feature_row_index", range(len(frame)))
    return frame


@pytest.mark.parametrize(
    "field", ["prediction_origin", "evaluation_start", "evaluation_end_inclusive"]
)
def test_split_config_rejects_each_altered_date(tmp_path, field):
    config = temporal_splits.load_split_config()
    config["regression"]["folds"][0][field] = "2022-02-01"
    path = tmp_path / "splits.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match=f"approved {field}"):
        temporal_splits.load_split_config(path)


def test_split_config_rejects_altered_dates_with_updated_expected_counts(tmp_path):
    config = temporal_splits.load_split_config()
    fold = config["regression"]["folds"][-1]
    fold.update(
        prediction_origin="2025-02-01",
        evaluation_start="2025-02-01",
        evaluation_end_inclusive="2025-05-31",
        expected_counts=dict.fromkeys(fold["expected_counts"], 0),
    )
    path = tmp_path / "splits.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="2025_final_test.*approved prediction_origin"):
        temporal_splits.load_split_config(path)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "renamed"])
def test_split_config_requires_exact_approved_fold_set(tmp_path, change):
    config = temporal_splits.load_split_config()
    folds = config["regression"]["folds"]
    if change == "missing":
        folds.pop()
    elif change == "extra":
        folds.append({**folds[0], "name": "extra"})
    elif change == "duplicate":
        folds[-1] = folds[0].copy()
    else:
        folds[-1]["name"] = "renamed"
    path = tmp_path / "splits.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly the approved fold set"):
        temporal_splits.load_split_config(path)


def test_strict_calendar_month_maturity_handles_boundary_month_end_and_leap_year():
    applied = pd.Series(pd.to_datetime(["2020-06-30", "2020-07-01", "2020-08-31", "2020-02-29"]))
    anniversaries = temporal_splits.maturity_date(applied)

    assert anniversaries.tolist() == list(
        pd.to_datetime(["2021-12-30", "2022-01-01", "2022-02-28", "2021-08-29"])
    )
    assert anniversaries.lt(pd.Timestamp("2022-01-01")).tolist() == [True, False, False, True]
    assert not anniversaries.iloc[2] < pd.Timestamp("2022-02-28")
    assert anniversaries.iloc[2] < pd.Timestamp("2022-03-01")


def test_inclusive_anniversary_label_and_strict_training_origin_are_distinct():
    dates = pd.DataFrame(
        {
            "AppliedDate": pd.to_datetime(["2020-08-31", "2020-08-31"]),
            "IssuedDate": pd.to_datetime(["2022-02-28", "2022-03-01"]),
        }
    )
    outcomes = audit.outcome_masks(dates, pd.Series([True, True]), 18)

    assert outcomes["issued_within"].tolist() == [True, False]
    assert temporal_splits.maturity_date(dates["AppliedDate"]).lt(
        pd.Timestamp("2022-03-01")
    ).tolist() == [True, True]


def test_fold_masks_preserve_denominators_and_exclude_boundary_maturity():
    metadata = make_metadata(
        [
            {
                "AppliedDate": "2020-06-30",
                "IssuedDate": "2021-12-30",
                "RegressionLabelWithin18m": True,
            },
            {
                "AppliedDate": "2020-07-01",
                "IssuedDate": "2021-12-01",
                "RegressionLabelWithin18m": True,
            },
            {
                "AppliedDate": "2022-01-01",
                "IssuedDate": "2022-02-01",
                "RegressionLabelWithin18m": True,
            },
            {
                "AppliedDate": "2022-01-15",
                "IssuedDate": pd.NaT,
                "RegressionLabelWithin18m": False,
            },
        ]
    )
    fold = {
        "name": "test",
        "prediction_origin": "2022-01-01",
        "evaluation_start": "2022-01-01",
        "evaluation_end_inclusive": "2022-01-31",
    }

    masks = temporal_splits.fold_masks(metadata, fold)

    assert masks["training_application"].tolist() == [True, False, False, False]
    assert masks["training_label"].tolist() == [True, False, False, False]
    assert masks["evaluation_application"].tolist() == [False, False, True, True]
    assert masks["evaluation_label"].tolist() == [False, False, True, False]
    assert not (masks["training_application"] & masks["evaluation_application"]).any()


def test_unavailable_training_label_is_rejected():
    metadata = make_metadata(
        [
            {
                "AppliedDate": "2019-01-01",
                "IssuedDate": "2022-01-01",
                "RegressionLabelWithin18m": True,
            }
        ]
    )
    fold = {
        "name": "bad",
        "prediction_origin": "2022-01-01",
        "evaluation_start": "2022-01-01",
        "evaluation_end_inclusive": "2022-01-31",
    }

    with pytest.raises(ValueError, match="unavailable training labels"):
        temporal_splits.fold_masks(metadata, fold)


def test_label_after_inclusive_anniversary_is_rejected():
    metadata = make_metadata(
        [
            {
                "AppliedDate": "2020-01-01",
                "IssuedDate": "2021-07-02",
                "RegressionLabelWithin18m": True,
            }
        ]
    )
    fold = {
        "name": "bad-label",
        "prediction_origin": "2022-01-01",
        "evaluation_start": "2022-01-01",
        "evaluation_end_inclusive": "2022-01-31",
    }

    with pytest.raises(ValueError, match="invalid qualifying labels"):
        temporal_splits.fold_masks(metadata, fold)


def test_split_assignment_and_reconciliation_are_reproducible():
    metadata = make_metadata(
        [
            {
                "AppliedDate": "2020-06-30",
                "IssuedDate": "2021-12-30",
                "RegressionLabelWithin18m": True,
            },
            {
                "AppliedDate": "2022-01-01",
                "IssuedDate": "2022-01-02",
                "RegressionLabelWithin18m": True,
            },
            {
                "AppliedDate": "2022-01-02",
                "IssuedDate": pd.NaT,
                "RegressionLabelWithin18m": False,
            },
        ]
    )
    config = {
        "regression": {
            "folds": [
                {
                    "name": "synthetic",
                    "role": "development",
                    "prediction_origin": "2022-01-01",
                    "evaluation_start": "2022-01-01",
                    "evaluation_end_inclusive": "2022-01-31",
                    "expected_counts": {
                        "training_applications": 1,
                        "training_labels": 1,
                        "evaluation_applications": 2,
                        "evaluation_labels": 1,
                    },
                }
            ]
        }
    }

    first_assignments, first_results = temporal_splits.build_temporal_splits(metadata, config)
    second_assignments, second_results = temporal_splits.build_temporal_splits(
        metadata.copy(), config
    )

    pd.testing.assert_frame_equal(first_assignments, second_assignments)
    assert first_results == second_results
    assert first_results[0]["status"] == "MATCH"
    assert first_results[0]["counts"]["evaluation_applications"] == 2
