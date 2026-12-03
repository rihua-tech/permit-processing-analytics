"""Reproducible Phase 1 EDA figures with protected final-test periods."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from audit import phase0_audit as audit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURE_NAMES = (
    "01_time_to_issuance_distribution.png",
    "02_processing_time_by_permit_type.png",
    "03_annual_duration_and_same_day_trends.png",
    "04_composition_and_within_type_shift.png",
    "05_fixed_cohort_maturity.png",
    "06_weekly_building_volume_and_seasonality.png",
)
FINAL_REGRESSION_ORIGIN = pd.Timestamp("2025-01-01")
FORECAST_EDA_START = pd.Timestamp("2020-01-06")
FORECAST_EDA_END = pd.Timestamp("2024-12-29")


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _duration_stats(values: pd.Series) -> dict[str, float | int]:
    return {
        "n": int(len(values)),
        "median_days": float(values.median()),
        "p80_days": float(values.quantile(0.8)),
        "p95_days": float(values.quantile(0.95)),
        "same_day_count": int(values.eq(0).sum()),
        "same_day_share": float(values.eq(0).mean()),
    }


def _development_labels(cleaned: pd.DataFrame) -> pd.DataFrame:
    eligible = (
        cleaned["RegressionStudyPopulation"]
        & audit.anniversary(cleaned["AppliedDate"]).lt(FINAL_REGRESSION_ORIGIN)
        & cleaned["RegressionLabelWithin18m"]
    )
    return cleaned.loc[eligible].copy()


def plot_duration_distribution(cleaned: pd.DataFrame, path: Path) -> dict[str, float | int]:
    development = _development_labels(cleaned)
    days = development["DaysToIssuance"].astype(float)
    stats = _duration_stats(days)

    fig, (histogram, tail) = plt.subplots(1, 2, figsize=(11, 4.5))
    positive_days = days[days.gt(0)]
    bin_width = 14
    max_days = int(days.max())
    bins = 0.5 + bin_width * np.arange(1 + (max_days + bin_width - 1) // bin_width)
    histogram.hist(positive_days, bins=bins, color="#377eb8", edgecolor="white", linewidth=0.5)
    histogram.set_xlim(bins[0], bins[-1])
    histogram.set_xlabel("Calendar days to issuance")
    histogram.set_ylabel(f"Applications per {bin_width}-day bin")
    histogram.set_title("Positive durations")
    histogram.text(
        0.98,
        0.96,
        f"Separate zero-day group\n{stats['same_day_count']:,} applications "
        f"({stats['same_day_share']:.2%} of all labels)",
        ha="right",
        va="top",
        transform=histogram.transAxes,
    )

    duration_counts = days.value_counts().sort_index()
    survival = 1 - duration_counts.cumsum() / len(days)
    tail.step(survival.index, survival, where="post", color="#1b9e77")
    tail.set_xlim(0, bins[-1])
    tail.set_ylim(0, 1)
    tail.set_xlabel("Calendar days to issuance")
    tail.set_ylabel("Share of all labels taking longer")
    tail.set_title("Full distribution, including zero days")
    tail.text(
        0.98,
        0.96,
        f"n = {stats['n']:,}\nMedian = {stats['median_days']:.0f} days\n"
        f"P80 = {stats['p80_days']:.0f} days\n"
        f"P95 = {stats['p95_days']:.0f} days",
        ha="right",
        va="top",
        transform=tail.transAxes,
    )
    fig.suptitle("Time to issuance for labels available before the final-test origin", y=1.02)
    _save(fig, path)
    return stats


def plot_permit_type_durations(cleaned: pd.DataFrame, path: Path) -> list[dict[str, object]]:
    development = _development_labels(cleaned)
    counts = development["PermitTypeDesc"].value_counts()
    types = counts.head(8).index.tolist()
    groups = [
        development.loc[development["PermitTypeDesc"].eq(name), "DaysToIssuance"].astype(float)
        for name in types
    ]
    display = [
        f"{name[:42]} (n={len(values):,})" for name, values in zip(types, groups, strict=True)
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    transformed = [np.log1p(values) for values in groups]
    box = ax.boxplot(
        transformed,
        vert=False,
        tick_labels=display,
        showfliers=False,
        whis=(5, 95),
        patch_artist=True,
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#80b1d3")
        patch.set_alpha(0.8)
    tick_days = np.array([0, 1, 7, 30, 90, 180, 365, 548])
    ax.set_xticks(np.log1p(tick_days), tick_days)
    ax.set_xlabel("Calendar days (log-scaled positions; whiskers are P5–P95)")
    ax.set_title("Processing-time differences across the most common permit descriptions")
    ax.invert_yaxis()
    _save(fig, path)
    return [
        {"permit_type": name, **_duration_stats(values)}
        for name, values in zip(types, groups, strict=True)
    ]


def plot_annual_trends(cleaned: pd.DataFrame, path: Path) -> list[dict[str, object]]:
    # RegressionLabelWithin18m is study-specific, so rebuild the historical inclusive label mask.
    historical = cleaned.loc[
        cleaned["ForecastingBuildingEvent"]
        & cleaned["AppliedDate"].between("2006-01-01", "2022-12-31")
    ].copy()
    historical["year"] = historical["AppliedDate"].dt.year
    valid_within = historical["ValidIssuance"] & historical["IssuedDate"].le(
        audit.anniversary(historical["AppliedDate"])
    )
    annual = (
        historical.loc[valid_within]
        .groupby("year")["DaysToIssuance"]
        .agg(
            n="size",
            median_days="median",
            p80_days=lambda values: values.quantile(0.8),
            same_day_share=lambda values: values.eq(0).mean(),
        )
        .join(historical.groupby("year").size().rename("applications"))
        .reset_index()
    )
    annual["label_coverage"] = annual["n"] / annual["applications"]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(
        annual["year"],
        annual["median_days"],
        marker="o",
        color="#1f78b4",
        label="Median days",
    )
    ax.plot(
        annual["year"],
        annual["p80_days"],
        marker="o",
        color="#6a3d9a",
        label="P80 days",
    )
    ax.set_ylabel("Calendar days")
    ax.set_xlabel("Application year")
    fig.suptitle("Annual duration and same-day issuance among comparable 18-month labels")
    ax.axvline(2020, color="#666666", linestyle="--", linewidth=1)
    second = ax.twinx()
    second.plot(
        annual["year"],
        annual["same_day_share"] * 100,
        color="#d95f02",
        marker="s",
        label="Same-day share",
    )
    second.set_ylabel("Same-day issuance (%)")
    second.set_ylim(bottom=0)
    second.grid(False)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = second.get_legend_handles_labels()
    fig.legend(
        lines + lines2, labels + labels2, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncols=3
    )
    fig.subplots_adjust(top=0.79)
    _save(fig, path)
    return annual.to_dict("records")


def plot_composition_shift(cleaned: pd.DataFrame, path: Path) -> dict[str, object]:
    cohorts = {
        "2017–2019": (pd.Timestamp("2017-01-01"), pd.Timestamp("2019-12-31")),
        "2020–2022": (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")),
    }
    base = cleaned.loc[cleaned["ForecastingBuildingEvent"]].copy()
    combined = base[base["AppliedDate"].between("2017-01-01", "2022-12-31")]
    top_types = combined["PermitTypeDesc"].value_counts().head(7).index.tolist()
    composition: dict[str, dict[str, float]] = {}
    medians: dict[str, dict[str, float | None]] = {}
    label_counts: dict[str, dict[str, int]] = {}
    addition_alteration_same_day: dict[str, dict[str, float | int | None]] = {}
    cohort_sizes: dict[str, int] = {}
    for cohort, (start, end) in cohorts.items():
        rows = base[base["AppliedDate"].between(start, end)]
        cohort_sizes[cohort] = len(rows)
        composition[cohort] = {
            name: float(rows["PermitTypeDesc"].eq(name).mean()) for name in top_types
        }
        valid_within = rows[
            rows["ValidIssuance"] & rows["IssuedDate"].le(audit.anniversary(rows["AppliedDate"]))
        ]
        medians[cohort] = {}
        for name in top_types:
            values = valid_within.loc[
                valid_within["PermitTypeDesc"].eq(name), "DaysToIssuance"
            ].dropna()
            medians[cohort][name] = float(values.median()) if len(values) else None
        label_counts[cohort] = {
            name: int(valid_within["PermitTypeDesc"].eq(name).sum()) for name in top_types
        }
        addition_days = valid_within.loc[
            valid_within["PermitTypeDesc"].eq("Addition/Alteration"), "DaysToIssuance"
        ]
        addition_alteration_same_day[cohort] = {
            "within_18_month_labels": len(addition_days),
            "same_day_count": int(addition_days.eq(0).sum()),
            "same_day_share": float(addition_days.eq(0).mean()) if len(addition_days) else None,
        }

    y = np.arange(len(top_types))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    width = 0.36
    for offset, cohort, color in (
        (-width / 2, "2017–2019", "#66c2a5"),
        (width / 2, "2020–2022", "#fc8d62"),
    ):
        axes[0].barh(
            y + offset,
            [100 * composition[cohort][name] for name in top_types],
            height=width,
            label=f"{cohort} (n={cohort_sizes[cohort]:,})",
            color=color,
        )
        for y_pos, name in zip(y + offset, top_types, strict=True):
            median = medians[cohort][name]
            if median is not None:
                axes[1].barh(y_pos, median, height=width, color=color)
            axes[1].annotate(
                "N/A" if median is None else f"{median:g} d",
                xy=(0 if median is None else median, y_pos),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    axes[0].set_yticks(y, [name[:38] for name in top_types])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Share of Building applications (%)")
    axes[0].set_title("Permit-type composition")
    axes[0].legend()
    axes[1].set_xlabel("Median days among within-18-month labels")
    axes[1].set_title("Within-type duration")
    axes[1].margins(x=0.15)
    fig.suptitle("Composition and within-type changes around 2020", y=1.02)
    _save(fig, path)
    return {
        "cohort_sizes": cohort_sizes,
        "composition_share": composition,
        "composition_change_percentage_points": {
            name: 100 * (composition["2020–2022"][name] - composition["2017–2019"][name])
            for name in top_types
        },
        "within_type_median_days": medians,
        "within_type_label_counts": label_counts,
        "addition_alteration_same_day": addition_alteration_same_day,
    }


def plot_maturity(cleaned: pd.DataFrame, path: Path) -> dict[str, object]:
    cohort = cleaned[
        cleaned["ForecastingBuildingEvent"]
        & cleaned["AppliedDate"].ge(audit.STUDY_START)
        & (cleaned["AppliedDate"] + pd.DateOffset(months=24)).le(audit.CUTOFF)
    ]
    rows = []
    for months in (6, 12, 18, 24):
        within = cohort["ValidIssuance"] & cohort["IssuedDate"].le(
            cohort["AppliedDate"] + pd.DateOffset(months=months)
        )
        rows.append(
            {
                "months": months,
                "issued_within": int(within.sum()),
                "share": float(within.mean()),
            }
        )
    result = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(result["months"].astype(str), result["share"] * 100, color="#8da0cb")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Maturity horizon (calendar months)")
    ax.set_ylabel("Issued within horizon (% of fixed cohort)")
    ax.set_title(f"Fixed-cohort maturity outcomes (n={len(cohort):,})")
    for bar, share in zip(bars, result["share"], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{share:.1%}", ha="center"
        )
    _save(fig, path)
    return {"cohort_applications": len(cohort), "horizons": rows}


def _weekly_eda_counts(cleaned: pd.DataFrame) -> pd.Series:
    applied = cleaned.loc[cleaned["ForecastingBuildingEvent"], "AppliedDate"]
    return audit.complete_week_counts(applied, FORECAST_EDA_START, FORECAST_EDA_END)


def plot_weekly_volume(cleaned: pd.DataFrame, path: Path) -> dict[str, object]:
    counts = _weekly_eda_counts(cleaned)
    frame = counts.rename("applications").to_frame()
    frame["rolling_13_week"] = frame["applications"].rolling(13, min_periods=13).mean()
    frame["week_start_month"] = (frame.index - pd.Timedelta(days=6)).month
    seasonal = frame.groupby("week_start_month")["applications"].agg(["mean", "median", "count"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].plot(
        frame.index,
        frame["applications"],
        color="#6899ba",
        linewidth=0.8,
        label="Actual weekly count",
    )
    axes[0].plot(
        frame.index,
        frame["rolling_13_week"],
        color="#1f78b4",
        linewidth=1.8,
        label="13-week rolling mean",
    )
    axes[0].set_xlabel("Week ending Sunday")
    axes[0].set_ylabel("Building applications")
    axes[0].set_title("Complete-week volume, 2020–2024 development period")
    axes[0].legend(loc="upper right")
    axes[1].plot(seasonal.index, seasonal["mean"], marker="o", label="Mean")
    axes[1].plot(seasonal.index, seasonal["median"], marker="s", label="Median")
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xlabel("Month of week start")
    axes[1].set_ylabel("Applications per week")
    axes[1].set_title("Descriptive seasonality")
    axes[1].legend()
    _save(fig, path)
    return {
        **audit.weekly_stats(counts),
        "minimum_weekly_count": int(counts.min()),
        "maximum_weekly_count": int(counts.max()),
        "peak_mean_week_start_month": int(seasonal["mean"].idxmax()),
        "trough_mean_week_start_month": int(seasonal["mean"].idxmin()),
        "minimum_week_ends": [
            date.date().isoformat() for date in counts[counts.eq(counts.min())].index
        ],
        "maximum_week_ends": [
            date.date().isoformat() for date in counts[counts.eq(counts.max())].index
        ],
        "seasonality_by_week_start_month": {
            str(month): {
                key: float(value) if key != "count" else int(value) for key, value in row.items()
            }
            for month, row in seasonal.to_dict("index").items()
        },
    }


def generate_eda(
    cleaned: pd.DataFrame,
    figures_dir: Path = Path("reports/figures"),
    summary_path: Path = Path("reports/phase1_eda_summary.json"),
) -> dict[str, object]:
    """Generate all approved Phase 1 figures and their machine-readable statistics."""
    _style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "scope": {
            "regression_final_test_not_explored": "2025-01-01 through 2025-06-01",
            "forecast_final_test_not_explored": "2025 complete weeks",
            "duration_eda_latest_application": "2023-06-30",
            "weekly_eda_end": audit.date_text(FORECAST_EDA_END),
        }
    }
    summary["duration_distribution"] = plot_duration_distribution(
        cleaned, figures_dir / FIGURE_NAMES[0]
    )
    summary["permit_type_durations"] = plot_permit_type_durations(
        cleaned, figures_dir / FIGURE_NAMES[1]
    )
    summary["annual_trends"] = plot_annual_trends(cleaned, figures_dir / FIGURE_NAMES[2])
    summary["composition_shift"] = plot_composition_shift(cleaned, figures_dir / FIGURE_NAMES[3])
    summary["fixed_cohort_maturity"] = plot_maturity(cleaned, figures_dir / FIGURE_NAMES[4])
    summary["weekly_volume"] = plot_weekly_volume(cleaned, figures_dir / FIGURE_NAMES[5])
    summary["figures"] = list(FIGURE_NAMES)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
