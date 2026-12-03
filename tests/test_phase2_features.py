from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from audit import phase0_audit as audit
from src import phase1_cleaning as cleaning
from src import phase2_features as features


def make_cleaned(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "PermitNum": "",
        "PermitTypeDesc": "Test",
        "AppliedDate": "2019-01-01",
        "IssuedDate": pd.NaT,
        "ValidIssuance": False,
        "IssuanceOutcome18m": "issuance_not_observed",
        "DaysToIssuance": pd.NA,
        "RegressionStudyPopulation": False,
        "RegressionLabelWithin18m": False,
        "ForecastingBuildingEvent": True,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def independent_window_count(
    frame: pd.DataFrame, event_date: str, prediction_date: pd.Timestamp, days: int
) -> int:
    dates = pd.to_datetime(frame[event_date])
    building = frame["ForecastingBuildingEvent"].astype(bool)
    eligible = building
    if event_date == "IssuedDate":
        eligible &= frame["ValidIssuance"].astype(bool)
    return int(
        (
            eligible
            & dates.ge(prediction_date - pd.Timedelta(days=days))
            & dates.lt(prediction_date)
        ).sum()
    )


def test_feature_registry_has_exact_allowlists_and_excludes_prohibited_columns():
    config = features.load_feature_config(Path("configs/features.yaml"))
    set_a = tuple(config["feature_sets"]["A"]["predictor_allowlist"])
    set_b = tuple(config["feature_sets"]["B"]["predictor_allowlist"])

    assert set_a == features.FEATURE_SET_A
    assert set_b == features.FEATURE_SET_A + features.FEATURE_SET_B_ADDITIONS
    assert set(config["prohibited_predictors"]) == set(audit.PROHIBITED_FIELDS)
    assert not set(set_b) & set(config["prohibited_predictors"])


def test_calendar_and_continuous_historical_windows_obey_exact_boundaries():
    prediction_date = pd.Timestamp("2020-04-01")
    frame = make_cleaned(
        [
            {"PermitNum": "APP-91", "AppliedDate": prediction_date - pd.Timedelta(days=91)},
            {"PermitNum": "APP-90", "AppliedDate": prediction_date - pd.Timedelta(days=90)},
            {"PermitNum": "APP-30", "AppliedDate": prediction_date - pd.Timedelta(days=30)},
            {"PermitNum": "APP-7", "AppliedDate": prediction_date - pd.Timedelta(days=7)},
            {"PermitNum": "APP-1-NO-ISSUE", "AppliedDate": prediction_date - pd.Timedelta(days=1)},
            {
                "PermitNum": "LATE-ISSUE-30",
                "AppliedDate": "2017-01-01",
                "IssuedDate": prediction_date - pd.Timedelta(days=30),
                "ValidIssuance": True,
                "IssuanceOutcome18m": "issued_later",
                "DaysToIssuance": 1156,
            },
            {
                "PermitNum": "ISSUE-31",
                "AppliedDate": "2018-01-01",
                "IssuedDate": prediction_date - pd.Timedelta(days=31),
                "ValidIssuance": True,
                "IssuanceOutcome18m": "issued_later",
                "DaysToIssuance": 790,
            },
            {
                "PermitNum": "INVALID-ISSUE",
                "AppliedDate": "2019-01-01",
                "IssuedDate": prediction_date - pd.Timedelta(days=1),
                "ValidIssuance": False,
                "IssuanceOutcome18m": "invalid_issuance_date",
            },
            {
                "PermitNum": "NON-BUILDING",
                "AppliedDate": prediction_date - pd.Timedelta(days=1),
                "IssuedDate": prediction_date - pd.Timedelta(days=1),
                "ValidIssuance": True,
                "ForecastingBuildingEvent": False,
            },
            {
                "PermitNum": "MODEL-A",
                "AppliedDate": prediction_date,
                "IssuedDate": prediction_date,
                "ValidIssuance": True,
                "IssuanceOutcome18m": "issued_within",
                "DaysToIssuance": 0,
                "RegressionStudyPopulation": True,
                "RegressionLabelWithin18m": True,
            },
            {
                "PermitNum": "MODEL-B",
                "AppliedDate": prediction_date,
                "RegressionStudyPopulation": True,
            },
            {"PermitNum": "FUTURE", "AppliedDate": prediction_date + pd.Timedelta(days=1)},
        ]
    )

    matrix, metadata = features.build_feature_set_a(frame)

    assert tuple(matrix.columns) == features.FEATURE_SET_A
    assert matrix["application_month"].tolist() == [4, 4]
    assert matrix["application_day_of_week"].tolist() == [2, 2]
    assert matrix["application_quarter"].tolist() == [2, 2]
    for days in (7, 30, 90):
        expected = independent_window_count(frame, "AppliedDate", prediction_date, days)
        assert matrix[f"applications_prior_{days}d"].tolist() == [expected, expected]
    for days in (30, 90):
        expected = independent_window_count(frame, "IssuedDate", prediction_date, days)
        assert matrix[f"issuances_prior_{days}d"].tolist() == [expected, expected]
    assert matrix["applications_prior_90d"].iloc[0] > matrix["applications_prior_30d"].iloc[0]
    assert matrix["issuances_prior_30d"].iloc[0] == 1
    assert matrix["issuances_prior_90d"].iloc[0] == 2
    assert metadata["PermitNum"].tolist() == ["MODEL-A", "MODEL-B"]
    assert all(pd.api.types.is_integer_dtype(dtype) for dtype in matrix.dtypes)
    assert matrix.ge(0).all().all()


def test_future_events_do_not_change_earlier_features():
    base = make_cleaned(
        [
            {"PermitNum": "HISTORY", "AppliedDate": "2019-12-31"},
            {
                "PermitNum": "MODEL",
                "AppliedDate": "2020-01-10",
                "RegressionStudyPopulation": True,
            },
        ]
    )
    changed = pd.concat(
        [
            base,
            make_cleaned(
                [
                    {
                        "PermitNum": "FUTURE-1",
                        "AppliedDate": "2020-02-01",
                        "IssuedDate": "2020-02-02",
                        "ValidIssuance": True,
                    },
                    {
                        "PermitNum": "FUTURE-2",
                        "AppliedDate": "2025-01-01",
                        "IssuedDate": "2025-01-01",
                        "ValidIssuance": True,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )

    first_matrix, first_metadata = features.build_feature_set_a(base)
    second_matrix, second_metadata = features.build_feature_set_a(changed)

    pd.testing.assert_frame_equal(first_matrix, second_matrix)
    pd.testing.assert_frame_equal(first_metadata, second_metadata)
    assert features.frame_sha256(first_matrix) == features.frame_sha256(second_matrix)


def test_feature_generation_is_reproducible_and_keeps_metadata_separate():
    frame = make_cleaned(
        [
            {"PermitNum": "PRE-2020", "AppliedDate": "2019-12-31"},
            {
                "PermitNum": "MODEL",
                "AppliedDate": "2020-01-02",
                "IssuedDate": "2020-01-03",
                "ValidIssuance": True,
                "IssuanceOutcome18m": "issued_within",
                "DaysToIssuance": 1,
                "RegressionStudyPopulation": True,
                "RegressionLabelWithin18m": True,
            },
        ]
    )

    first = features.build_feature_set_a(frame)
    second = features.build_feature_set_a(frame.copy())

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert "PermitNum" not in first[0]
    assert "AppliedDate" not in first[0]
    assert "DaysToIssuance" not in first[0]
    assert list(first[1]["feature_row_index"]) == [0]
    assert first[0].loc[0, "applications_prior_7d"] == 1


def test_reconciliation_tolerates_only_machine_level_float_noise():
    within_tolerance = {
        "checks": 1,
        "matched": 0,
        "mismatches": {
            "weekly": {
                "phase1": {"count": 10, "coefficient": 0.2500000000000001},
                "phase0": {"count": 10, "coefficient": 0.25},
            }
        },
        "status": "MISMATCH",
    }
    normalized, tolerance_only = features.normalize_phase0_reconciliation(within_tolerance)

    assert normalized["status"] == "MATCH"
    assert normalized["mismatches"] == {}
    assert tolerance_only == ["weekly"]

    material = {
        **within_tolerance,
        "mismatches": {
            "weekly": {
                "phase1": {"count": 11, "coefficient": 0.25},
                "phase0": {"count": 10, "coefficient": 0.25},
            }
        },
    }
    normalized, tolerance_only = features.normalize_phase0_reconciliation(material)
    assert normalized["status"] == "MISMATCH"
    assert tolerance_only == []


@pytest.mark.parametrize("failed_phase", [0, 1])
def test_cli_reconciliation_failure_preserves_existing_outputs(tmp_path, monkeypatch, failed_phase):
    row = dict.fromkeys(audit.EXPECTED_COLUMNS, "")
    row.update(
        PermitNum="SYNTHETIC",
        PermitTypeMapped="Building",
        AppliedDate="2020-01-01",
        IssuedDate="2020-01-01",
    )
    raw = pd.DataFrame([row], dtype="string")
    snapshot = {"bytes": 1, "sha256": "synthetic", "rows": 1}
    monkeypatch.setattr(audit, "read_snapshot", lambda path: (raw, snapshot))

    phase0_path = tmp_path / "phase0.json"
    phase1_path = tmp_path / "phase1.json"
    phase0 = audit.summarize(raw, snapshot)
    phase0_path.write_text(json.dumps(phase0), encoding="utf-8")
    _, phase1 = cleaning.clean_frame(raw, snapshot)
    phase1["phase0_reconciliation"] = cleaning.reconcile_phase0(phase1, phase0_path)
    assert phase1["phase0_reconciliation"]["status"] == "MATCH"
    if failed_phase == 0:
        phase0["main_study"]["applications"] += 1
        phase0_path.write_text(json.dumps(phase0), encoding="utf-8")
    else:
        phase1["regression_population"]["applications"] += 1
    phase1_path.write_text(json.dumps(phase1), encoding="utf-8")

    summary_path = tmp_path / "summary.json"
    outputs = [
        tmp_path / features.FEATURES_FILENAME,
        tmp_path / features.METADATA_FILENAME,
        tmp_path / features.SPLITS_FILENAME,
        summary_path,
    ]
    originals = {path: path.name.encode() for path in outputs}
    for path, content in originals.items():
        path.write_bytes(content)

    with pytest.raises(SystemExit, match=f"Phase {failed_phase} reconciliation failed"):
        features.main(
            [
                "--phase0-summary",
                str(phase0_path),
                "--phase1-summary",
                str(phase1_path),
                "--output-dir",
                str(tmp_path),
                "--summary-path",
                str(summary_path),
            ]
        )

    assert {path: path.read_bytes() for path in outputs} == originals
