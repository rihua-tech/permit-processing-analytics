from __future__ import annotations

import numpy as np
import pandas as pd

from src import study2_business_insights as business


def _rows() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "source_row": range(10),
            "permit_type": ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"],
            "estimated_project_cost": [0, 10, 20, 30, 40, 50, 60, 70, 80, 1_000],
            "actual_processing_days": [0, 10, 20, 30, 40, 50, 60, 70, 80, 100],
            "predicted_processing_days": [0, 12, 15, 40, 35, 65, 55, 100, 75, 20],
        }
    )
    frame["absolute_error_days"] = (
        frame["actual_processing_days"] - frame["predicted_processing_days"]
    ).abs()
    return frame


def test_distribution_uses_fixed_calendar_day_statistics() -> None:
    result = business.distribution(pd.Series([0.0, 10.0, 20.0, 30.0]))

    assert result["minimum"] == 0.0
    assert result["p25"] == 7.5
    assert result["median"] == 15.0
    assert result["p75"] == 22.5
    assert result["mean"] == 15.0
    assert result["maximum"] == 30.0


def test_representative_examples_are_deterministic_and_identifier_free() -> None:
    first = business.representative_examples(_rows())
    second = business.representative_examples(_rows())

    pd.testing.assert_frame_equal(first, second)
    assert tuple(first.columns) == business.EXAMPLE_COLUMNS
    assert len(first) == 8
    assert set(first["permit_type"]) == {"A", "B", "C", "D", "E"}
    assert "Most accurate overall" in set(first["selection_reason"])
    assert "Largest error overall" in set(first["selection_reason"])
    assert not any("permit" in column.lower() and column != "permit_type" for column in first)
    assert np.isfinite(first["absolute_error_days"]).all()


def test_build_summary_reconciles_frozen_mae_and_counts(monkeypatch) -> None:
    rows = _rows()
    mae = float(rows["absolute_error_days"].mean())
    groups = []
    for category, group in rows.groupby("permit_type"):
        groups.append(
            {
                "permit_category": category,
                "applications": len(group) + 1,
                "qualifying_labels": len(group),
                "coverage": len(group) / (len(group) + 1),
            }
        )
    holdout = {
        "selected_id": "selected",
        "label": "retrospective, field-availability assumption",
        "predictions_sha256": "synthetic",
        "counts": {"evaluation_application": 15, "evaluation_label": 10},
        "coverage": 10 / 15,
        "metrics": {"selected": {"mae_days": mae, "rmse_days": 20.0, "r2": 0.25}},
        "category_metrics": groups,
    }
    monkeypatch.setattr(business.study1, "sha256_file", lambda _: "synthetic-metrics")

    summary = business.build_summary(holdout, rows)

    assert summary["status"] == "completed"
    assert summary["overall"]["evaluable_samples"] == 10
    assert summary["overall"]["applications_without_qualifying_issuance"] == 5
    assert summary["overall"]["prediction_error_days"]["mean_absolute_error"] == mae
    assert summary["overall"]["prediction_error_days"]["within_30_days_share"] == 0.9
    assert len(summary["by_permit_type"]) == 5
    assert [group["within_30_days_count"] for group in summary["by_permit_type"]] == [2, 2, 2, 2, 1]
    assert summary["by_permit_type"][-1]["within_30_days_share"] == 0.5
    assert summary["by_permit_type"][0]["overprediction_share"] == 0.5
    assert summary["by_permit_type"][0]["mean_actual_minus_predicted_days"] == -1.0
    report = business.render_report(summary)
    assert "5 of 15 applications (33.33%)" in report
    assert "| E **(limited evidence)** | 2 | 85.0 | 90.0 | 95.0 | 47.5 | 42.5 | 50.0% |" in report
