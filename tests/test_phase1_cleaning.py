import csv
import hashlib
import json

import pandas as pd
import pytest

from audit import phase0_audit as audit
from src import phase1_cleaning as cleaning


def make_frame(rows):
    records = []
    for row in rows:
        record = {field: "" for field in audit.DATE_FORMATS}
        record.update(
            {
                "PermitNum": "",
                "PermitTypeMapped": "Building",
                "PermitTypeDesc": "Test permit",
                "EstProjectCost": "",
            }
        )
        record.update(row)
        records.append(record)
    return pd.DataFrame(records, dtype="string")


def test_cost_parser_handles_thousands_separators_and_preserves_missingness():
    parsed, counts = cleaning.parse_est_project_cost(
        pd.Series(["1,234", "0", "", None, " 98,125.50 "])
    )
    assert parsed.iloc[0] == 1234.0
    assert parsed.iloc[1] == 0.0
    assert pd.isna(parsed.iloc[2])
    assert pd.isna(parsed.iloc[3])
    assert parsed.iloc[4] == 98125.5
    assert counts == {
        "original_missing": 2,
        "parse_failed": 0,
        "parsed": 3,
        "negative": 0,
        "zero": 1,
    }


def test_cost_parser_rejects_unexpected_nonmissing_values():
    with pytest.raises(ValueError, match="EstProjectCost parse failures: 1"):
        cleaning.parse_est_project_cost(pd.Series(["1,000", "unknown", ""]))


def test_cleaning_preserves_four_outcomes_same_day_long_duration_and_history():
    frame = make_frame(
        [
            {
                "PermitNum": "WITHIN-SAME-DAY",
                "AppliedDate": "2020-01-01T10:00:00",
                "IssuedDate": "2020-01-01T18:00:00",
                "EstProjectCost": "1,234",
            },
            {
                "PermitNum": "WITHIN-ANNIVERSARY",
                "AppliedDate": "2020-08-31T00:00:00",
                "IssuedDate": "2022-02-28T00:00:00",
                "EstProjectCost": "",
            },
            {
                "PermitNum": "LATER",
                "AppliedDate": "2020-01-01T00:00:00",
                "IssuedDate": "2021-07-02T00:00:00",
                "EstProjectCost": "10,000",
            },
            {
                "PermitNum": "INVALID-ISSUANCE",
                "AppliedDate": "2020-02-01T00:00:00",
                "IssuedDate": "2020-01-31T00:00:00",
                "EstProjectCost": "0",
            },
            {
                "PermitNum": "UNOBSERVED",
                "AppliedDate": "2020-03-01T00:00:00",
                "IssuedDate": "",
                "EstProjectCost": "500",
            },
            {
                "PermitNum": "LONG-HISTORICAL",
                "PermitTypeMapped": "Demolition",
                "AppliedDate": "2005-01-01T00:00:00",
                "IssuedDate": "2008-01-02T00:00:00",
                "EstProjectCost": "2,000",
            },
            {
                "PermitNum": "PRE-2020-BUILDING",
                "AppliedDate": "2019-12-31T00:00:00",
                "IssuedDate": "",
                "EstProjectCost": "3,000",
            },
            {
                "PermitNum": "MISSING-APPLICATION",
                "AppliedDate": "",
                "IssuedDate": "2020-01-01T00:00:00",
                "EstProjectCost": "4,000",
            },
        ]
    )
    cleaned, summary = cleaning.clean_frame(frame, {"rows": len(frame)})

    assert "MISSING-APPLICATION" not in set(cleaned["PermitNum"])
    by_id = cleaned.set_index("PermitNum")
    assert by_id.loc["WITHIN-SAME-DAY", "DaysToIssuance"] == 0
    assert by_id.loc["WITHIN-SAME-DAY", "RegressionLabelWithin18m"]
    assert by_id.loc["WITHIN-ANNIVERSARY", "IssuanceOutcome18m"] == "issued_within"
    assert by_id.loc["LATER", "IssuanceOutcome18m"] == "issued_later"
    assert by_id.loc["INVALID-ISSUANCE", "IssuanceOutcome18m"] == "invalid_issuance_date"
    assert by_id.loc["UNOBSERVED", "IssuanceOutcome18m"] == "issuance_not_observed"
    assert pd.isna(by_id.loc["UNOBSERVED", "IssuedDate"])
    assert by_id.loc["LONG-HISTORICAL", "LongValidDuration"]
    assert by_id.loc["PRE-2020-BUILDING", "ForecastingBuildingEvent"]
    assert not by_id.loc["PRE-2020-BUILDING", "RegressionStudyPopulation"]
    assert summary["regression_population"]["applications"] == 5
    assert summary["regression_population"]["outcomes_at_18_months"] == {
        "issued_within": 2,
        "issued_later": 1,
        "invalid_issuance_date": 1,
        "issuance_not_observed": 1,
    }
    assert summary["cleaning"]["long_valid_duration_events"] == 1


def write_snapshot(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=sorted(audit.EXPECTED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def test_cli_writes_reproducible_local_events_and_aggregate_summary(tmp_path, monkeypatch):
    source = tmp_path / "permits.csv"
    write_snapshot(
        source,
        [
            {
                "PermitNum": "P1",
                "PermitTypeMapped": "Building",
                "PermitTypeDesc": "Test",
                "AppliedDate": "2025-01-06",
                "IssuedDate": "2025-01-06",
                "EstProjectCost": "1,234",
            },
            {
                "PermitNum": "P2",
                "PermitTypeMapped": "Building",
                "PermitTypeDesc": "Test",
                "AppliedDate": "2019-01-01",
                "EstProjectCost": "",
            },
        ],
    )
    raw = source.read_bytes()
    monkeypatch.setattr(audit, "EXPECTED_BYTES", len(raw))
    monkeypatch.setattr(audit, "EXPECTED_SHA256", hashlib.sha256(raw).hexdigest())
    output_dir = tmp_path / "interim"
    summary_path = tmp_path / "summary.json"
    argv = [
        str(source),
        "--output-dir",
        str(output_dir),
        "--summary-path",
        str(summary_path),
        "--skip-reconciliation",
    ]

    cleaning.main(argv)
    first = (
        (output_dir / cleaning.CLEANED_FILENAME).read_bytes(),
        summary_path.read_bytes(),
    )
    cleaning.main(argv)
    second = (
        (output_dir / cleaning.CLEANED_FILENAME).read_bytes(),
        summary_path.read_bytes(),
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert first == second
    assert source.read_bytes() == raw
    assert summary["snapshot"]["fingerprint_verified"] is True
    assert summary["regression_population"]["applications"] == 1
    assert summary["regression_population"]["same_day_labels"] == 1
    assert summary["forecasting_population"]["valid_building_application_events_all_history"] == 2
