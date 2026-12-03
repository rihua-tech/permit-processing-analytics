import csv
import hashlib
import json

import pandas as pd
import pytest

from audit import phase0_audit as audit


def date_frame(applied, issued):
    return pd.DataFrame(
        {"AppliedDate": pd.to_datetime(applied), "IssuedDate": pd.to_datetime(issued)}
    )


def write_snapshot(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns or sorted(audit.EXPECTED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def expect_fixture_fingerprint(monkeypatch, path):
    raw = path.read_bytes()
    monkeypatch.setattr(audit, "EXPECTED_BYTES", len(raw))
    monkeypatch.setattr(audit, "EXPECTED_SHA256", hashlib.sha256(raw).hexdigest())


def test_parse_iso_and_english_review_dates():
    fields = {field: ["2018-05-07T12:01:00", ""] for field in audit.DATE_FORMATS}
    for field in ("ReadyToIssueDate", "InitialReviewCompleteDate", "PlanReviewCompleteDate"):
        fields[field] = ["2018 May 07 12:00:00 AM", ""]
    dates, counts = audit.parse_dates(pd.DataFrame(fields))
    assert dates.iloc[0].eq(pd.Timestamp("2018-05-07")).all()
    assert dates.iloc[1].isna().all()
    assert all(
        count == {"original_missing": 1, "parse_failed": 0, "parsed": 1}
        for count in counts.values()
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AppliedDate", "NA"),
        ("IssuedDate", "2025-02-30"),
        ("ReadyToIssueDate", "2018-05-07"),
    ],
)
def test_parse_errors_are_fatal_and_reported_separately(field, value):
    fields = {name: ["", ""] for name in audit.DATE_FORMATS}
    fields[field][1] = value
    with pytest.raises(ValueError, match=rf"parse_failed[\s\S]+{field}\s+1\s+1\s+0"):
        audit.parse_dates(pd.DataFrame(fields))


def test_date_validity_applies_cutoff_to_both_events_and_keeps_same_day():
    dates = date_frame(
        [None, "2004-12-31", "2026-12-02", "2005-01-01", "2025-01-01", "2026-11-30", "2026-12-01"],
        ["2008-01-01", None, "2026-12-02", "2005-01-01", "2024-12-31", "2026-12-02", None],
    )
    application, issuance, counts = audit.date_validity(dates, audit.CUTOFF)
    assert application.tolist() == [False, False, False, True, True, True, True]
    assert issuance.tolist() == [False, False, False, True, False, False, False]
    assert counts == {
        "missing_application": 1,
        "missing_application_with_recorded_issuance": 1,
        "application_before_minimum": 1,
        "application_after_cutoff": 1,
        "valid_application": 4,
        "missing_issuance_among_valid_applications": 1,
        "issuance_before_application": 1,
        "issuance_after_cutoff": 1,
        "valid_issuance": 1,
    }


def test_calendar_month_anniversary_is_inclusive_for_outcomes():
    dates = date_frame(
        ["2020-08-31"] * 4,
        ["2022-02-28", "2022-03-01", "2020-08-30", None],
    )
    population, issuance, _ = audit.date_validity(dates, audit.CUTOFF)
    assert audit.anniversary(dates.AppliedDate).iloc[0] == pd.Timestamp("2022-02-28")
    counts = audit.outcome_counts(audit.outcome_masks(dates, issuance, 18), population)
    assert counts == {
        "issued_within": 1,
        "issued_later": 1,
        "invalid_issuance_date": 1,
        "issuance_not_observed": 1,
    }


def test_maturity_comparison_keeps_one_cohort_at_every_horizon():
    dates = date_frame(
        ["2019-12-31", "2020-01-01", "2024-12-01", "2024-12-02"],
        ["2020-01-03", "2020-07-02", "2026-12-01", "2024-12-03"],
    )
    population, issuance, _ = audit.date_validity(dates, audit.CUTOFF)
    result = audit.maturity_comparison(dates, issuance, population, audit.CUTOFF)
    assert result["applications"] == 2
    assert [row["counts"]["issued_within"] for row in result["horizons"]] == [0, 1, 1, 2]
    assert all(sum(row["counts"].values()) == 2 for row in result["horizons"])


def test_training_maturity_is_strict_and_final_evaluation_end_is_inclusive():
    dates = date_frame(
        ["2023-06-29", "2023-06-30", "2023-07-01", "2025-01-01", "2025-06-01", "2025-06-02"],
        [None, "2024-12-30", "2023-07-01", "2025-01-01", "2026-12-01", "2025-06-02"],
    )
    population, issuance, _ = audit.date_validity(dates, audit.CUTOFF)
    labels = audit.outcome_masks(dates, issuance, 18)["issued_within"]
    final = audit.temporal_counts(dates.AppliedDate, population, labels)[-1]
    assert final["latest_eligible_application"] == "2023-06-30"
    assert final["training_applications"] == 2
    assert final["training_labels"] == 1
    assert final["evaluation_applications"] == final["evaluation_labels"] == 2


def test_weekly_counts_trim_partial_weeks_and_keep_empty_weeks():
    applied = pd.Series(pd.to_datetime(["2024-01-07", "2024-01-08", "2024-01-14", "2024-01-22"]))
    counts = audit.complete_week_counts(
        applied, pd.Timestamp("2024-01-07"), pd.Timestamp("2024-01-22")
    )
    assert counts.index.tolist() == list(pd.to_datetime(["2024-01-14", "2024-01-21"]))
    assert counts.tolist() == [2, 0]


def test_snapshot_rejects_incomplete_schema_and_duplicate_ids(tmp_path, monkeypatch):
    source = tmp_path / "permits.csv"
    write_snapshot(source, [{"PermitNum": "P1"}], columns=["PermitNum"])
    expect_fixture_fingerprint(monkeypatch, source)
    with pytest.raises(ValueError, match="Unexpected schema"):
        audit.read_snapshot(source)
    write_snapshot(source, [{"PermitNum": "P1"}, {"PermitNum": "P1"}])
    expect_fixture_fingerprint(monkeypatch, source)
    with pytest.raises(ValueError, match="1 duplicate"):
        audit.read_snapshot(source)


@pytest.mark.parametrize("mismatch", ["size", "sha256"])
def test_cli_rejects_mismatched_fingerprint_and_preserves_reports(
    tmp_path, monkeypatch, capsys, mismatch
):
    source = tmp_path / "permits.csv"
    write_snapshot(source, [{"PermitNum": "P1"}])
    expect_fixture_fingerprint(monkeypatch, source)
    if mismatch == "size":
        monkeypatch.setattr(audit, "EXPECTED_BYTES", audit.EXPECTED_BYTES + 1)
    else:
        monkeypatch.setattr(audit, "EXPECTED_SHA256", "0" * 64)
    text_report = tmp_path / "phase0_output.txt"
    json_report = tmp_path / "phase0_summary.json"
    text_report.write_bytes(b"existing text report\n")
    json_report.write_bytes(b'{"existing": true}\n')

    with pytest.raises(SystemExit) as exc:
        audit.main([str(source), "--output-dir", str(tmp_path)])

    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "Snapshot fingerprint mismatch" in error
    assert f"expected {audit.EXPECTED_BYTES:,} bytes and SHA-256 {audit.EXPECTED_SHA256}" in error
    assert text_report.read_bytes() == b"existing text report\n"
    assert json_report.read_bytes() == b'{"existing": true}\n'


def test_cli_generates_reproducible_aggregate_reports_from_synthetic_csv(tmp_path, monkeypatch):
    source = tmp_path / "permits.csv"
    write_snapshot(
        source,
        [
            {
                "PermitNum": "P1",
                "PermitTypeMapped": "Building",
                "AppliedDate": "2025-01-06",
                "IssuedDate": "2025-01-06",
            },
            {
                "PermitNum": "P2",
                "PermitTypeMapped": "Building",
                "AppliedDate": "2025-01-07",
                "HousingUnits": "0",
                "HousingCategory": "N/A",
                "StatusCurrent": "Canceled",
            },
            {"PermitNum": "P3", "PermitTypeMapped": "Demolition", "AppliedDate": "2025-01-08"},
        ],
    )
    expect_fixture_fingerprint(monkeypatch, source)
    original = source.read_bytes()
    reports = tmp_path / "reports"
    argv = [str(source), "--output-dir", str(reports)]
    audit.main(argv)
    summary_path = reports / "phase0_summary.json"
    output_path = reports / "phase0_output.txt"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["snapshot"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert summary["snapshot"]["bytes"] == len(original)
    assert summary["snapshot"]["fingerprint_verified"] is True
    assert summary["main_study"]["applications"] == 2
    assert summary["main_study"]["outcomes_at_18_months"]["issuance_not_observed"] == 1
    assert summary["feature_coverage"]["population"] == 2
    assert summary["feature_coverage"]["nonempty_counts"]["HousingUnits"] == 1
    assert summary["feature_coverage"]["literal_na_counts"]["HousingCategory"] == 1
    assert summary["feature_coverage"]["coverage_share"]["HousingCategory"] == 0
    assert summary["weekly"]["building"]["applications"] == 2
    assert summary["weekly"]["all_permits"]["applications"] == 3
    before = (summary_path.read_bytes(), output_path.read_bytes())
    audit.main(argv)
    assert before == (summary_path.read_bytes(), output_path.read_bytes())
    assert source.read_bytes() == original
