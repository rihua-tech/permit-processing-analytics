import pandas as pd

from src.phase1_eda import _development_labels, _weekly_eda_counts


def test_regression_eda_requires_strict_maturity_and_a_valid_study_label():
    cleaned = pd.DataFrame(
        {
            "AppliedDate": pd.to_datetime(
                ["2023-06-30", "2023-07-01", "2023-06-30", "2023-06-30", "2025-01-01"]
            ),
            "RegressionStudyPopulation": [True, True, True, False, True],
            "RegressionLabelWithin18m": [True, True, False, True, True],
        }
    )

    assert _development_labels(cleaned).index.tolist() == [0]


def test_weekly_eda_keeps_complete_weeks_and_assigns_cross_year_weeks_by_sunday():
    cleaned = pd.DataFrame(
        {
            "AppliedDate": pd.to_datetime(
                [
                    "2020-01-05",  # Incomplete first week of 2020.
                    "2020-01-06",
                    "2020-01-12",
                    "2023-01-01",  # Sunday assigns this cross-year week to 2023.
                    "2024-12-23",
                    "2024-12-29",
                    "2024-12-29",  # Non-Building application.
                    "2024-12-30",  # Belongs to the first protected week.
                    "2025-01-05",
                ]
            ),
            "ForecastingBuildingEvent": [True, True, True, True, True, True, False, True, True],
        }
    )

    counts = _weekly_eda_counts(cleaned)

    assert len(counts) == 260
    assert counts.index[0] == pd.Timestamp("2020-01-12")
    assert counts.index[-1] == pd.Timestamp("2024-12-29")
    assert pd.Timestamp("2025-01-05") not in counts.index
    assert counts.loc["2020-01-12"] == 2
    assert counts.loc["2020-01-19"] == 0
    assert counts.loc["2023-01-01"] == 1
    assert counts.loc["2024-12-29"] == 2
    assert counts.sum() == 5
