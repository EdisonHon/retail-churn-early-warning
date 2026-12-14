"""Construct paired early-warning samples around fixed future target windows."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from retail_churn.utils.paths import PROJECT_ROOT, project_path


def _quantiles(series: pd.Series) -> dict[str, float]:
    """Return selected quantiles with JSON-compatible keys and values."""
    values = series.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    return {str(index): float(value) for index, value in values.items()}


def _weekly_anchors(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Return the Monday target starts within the supported date range."""
    return pd.date_range(start=start, end=end, freq="W-MON")


def build_framing_index(
    events: pd.DataFrame,
    observation_days: int,
    warning_gaps: list[int],
    horizon_days: int,
    primary_min_purchase_days: int,
) -> pd.DataFrame:
    """Build matched samples whose label window is identical for every warning gap.

    Return one row per eligible customer, target start, and warning gap. Customers with
    at least one purchase day enter the index, and PrimaryCohort marks the stricter subset.
    """
    events = events.copy()
    events["PurchaseDate"] = pd.to_datetime(events["PurchaseDate"]).dt.normalize()
    purchases = events.loc[events["IsValidPurchase"]].copy()
    cancellations = events.loc[events["IsCancellation"]].copy()

    min_date = purchases["PurchaseDate"].min()
    max_date = purchases["PurchaseDate"].max()
    max_gap = max(warning_gaps)
    # Keep target starts with complete eligibility and label windows.
    first_target = min_date + pd.Timedelta(observation_days + max_gap, unit="D")
    last_target = max_date - pd.Timedelta(horizon_days - 1, unit="D")
    anchors = _weekly_anchors(first_target, last_target)
    total_weeks = math.ceil(observation_days / 7)

    sample_frames: list[pd.DataFrame] = []
    for target_start in anchors:
        # 1. Determine common eligibility using the largest warning gap.
        eligibility_end = target_start - pd.Timedelta(max_gap + 1, unit="D")
        eligibility_start = eligibility_end - pd.Timedelta(observation_days - 1, unit="D")
        eligibility_events = purchases.loc[
            purchases["PurchaseDate"].between(
                eligibility_start, eligibility_end, inclusive="both"
            )
        ]
        eligibility_days = eligibility_events.groupby("CustomerID", observed=True)[
            "PurchaseDate"
        ].nunique()
        eligible_ids = pd.Index(eligibility_days.loc[eligibility_days.ge(1)].index)
        if eligible_ids.empty:
            continue

        # 2. Compute the label once from the inclusive target window.
        target_end = target_start + pd.Timedelta(horizon_days - 1, unit="D")
        future_active = pd.Index(
            purchases.loc[
                purchases["PurchaseDate"].between(target_start, target_end, inclusive="both"),
                "CustomerID",
            ].unique()
        )
        labels = pd.Series(
            (~eligible_ids.isin(future_active)).astype("int8"), index=eligible_ids, name="Label"
        )

        # 3. Pair the same labels with the observation window for each gap.
        for gap in warning_gaps:
            observation_end = target_start - pd.Timedelta(gap + 1, unit="D")
            observation_start = observation_end - pd.Timedelta(observation_days - 1, unit="D")
            observed = purchases.loc[
                purchases["PurchaseDate"].between(
                    observation_start, observation_end, inclusive="both"
                )
            ].copy()
            observed["WeekIndex"] = (
                (observed["PurchaseDate"] - observation_start).dt.days // 7
            )
            observed_stats = observed.groupby("CustomerID", observed=True).agg(
                ObservedInvoices=("Invoice", "size"),
                ObservedPurchaseDays=("PurchaseDate", "nunique"),
                ObservedActiveWeeks=("WeekIndex", "nunique"),
                ObservedPurchaseRevenue=("PurchaseRevenue", "sum"),
            )
            observed_cancellations = cancellations.loc[
                cancellations["PurchaseDate"].between(
                    observation_start, observation_end, inclusive="both"
                )
            ].groupby("CustomerID", observed=True)["Invoice"].size()

            sample = pd.DataFrame(index=eligible_ids)
            sample.index.name = "CustomerID"
            sample["TargetStart"] = target_start
            sample["TargetEnd"] = target_end
            sample["WarningGapDays"] = gap
            sample["ObservationStart"] = observation_start
            sample["ObservationEnd"] = observation_end
            sample["Label"] = labels
            sample["EligibilityPurchaseDays"] = eligibility_days.reindex(eligible_ids).astype(
                "int16"
            )
            sample["PrimaryCohort"] = sample["EligibilityPurchaseDays"].ge(
                primary_min_purchase_days
            )
            for column in (
                "ObservedInvoices",
                "ObservedPurchaseDays",
                "ObservedActiveWeeks",
                "ObservedPurchaseRevenue",
            ):
                sample[column] = observed_stats[column].reindex(eligible_ids).fillna(0)
            sample["ObservedCancellationInvoices"] = (
                observed_cancellations.reindex(eligible_ids).fillna(0)
            )
            sample["ObservedWeekDensity"] = sample["ObservedActiveWeeks"] / total_weeks
            sample_frames.append(sample.reset_index())

    if not sample_frames:
        raise ValueError("No temporal framing samples were produced.")
    framing = pd.concat(sample_frames, ignore_index=True)
    integer_columns = [
        "CustomerID",
        "WarningGapDays",
        "Label",
        "EligibilityPurchaseDays",
        "ObservedInvoices",
        "ObservedPurchaseDays",
        "ObservedActiveWeeks",
        "ObservedCancellationInvoices",
    ]
    framing[integer_columns] = framing[integer_columns].astype("int64")
    return framing.sort_values(
        ["TargetStart", "CustomerID", "WarningGapDays"], ignore_index=True
    )


def summarize_framing(framing: pd.DataFrame) -> dict[str, Any]:
    """Summarize cohort size, label invariance, and sequence sparsity."""
    paired = framing.groupby(["CustomerID", "TargetStart"], observed=True)["Label"].nunique()
    label_invariant = bool(paired.max() == 1)

    summary: dict[str, Any] = {
        "rows": len(framing),
        "target_start_min": framing["TargetStart"].min().date().isoformat(),
        "target_start_max": framing["TargetStart"].max().date().isoformat(),
        "target_anchors": int(framing["TargetStart"].nunique()),
        "unique_customers": int(framing["CustomerID"].nunique()),
        "fixed_target_labels_are_invariant_across_gaps": label_invariant,
        "cohorts": {},
    }
    for cohort_name, cohort in {
        "all_active": framing,
        "established": framing.loc[framing["PrimaryCohort"]],
    }.items():
        gap_rows: dict[str, Any] = {}
        for gap, group in cohort.groupby("WarningGapDays", observed=True):
            gap_rows[str(int(gap))] = {
                "rows": len(group),
                "unique_customers": int(group["CustomerID"].nunique()),
                "positive_rate": float(group["Label"].mean()),
                "zero_observed_invoice_rate": float(group["ObservedInvoices"].eq(0).mean()),
                "invoice_count_quantiles": _quantiles(group["ObservedInvoices"]),
                "active_week_quantiles": _quantiles(group["ObservedActiveWeeks"]),
                "week_density_quantiles": _quantiles(group["ObservedWeekDensity"]),
            }
        summary["cohorts"][cohort_name] = {
            "paired_customer_targets": int(
                cohort[["CustomerID", "TargetStart"]].drop_duplicates().shape[0]
            ),
            "gap_summary": gap_rows,
        }
    return summary


def run_framing_analysis(config_path: Path | None = None) -> dict[str, str | int]:
    """Build, save, and summarize the temporal framing index."""
    config_path = config_path or PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    events_path = project_path(config["paths"]["invoice_events"])
    index_path = project_path(config["paths"]["framing_index"])
    report_path = project_path(config["paths"]["framing_json"])
    framing_config = config["temporal_framing"]

    events = pd.read_parquet(events_path)
    framing = build_framing_index(
        events=events,
        observation_days=int(framing_config["observation_days"]),
        warning_gaps=[int(value) for value in framing_config["warning_gap_days"]],
        horizon_days=int(framing_config["primary_inactivity_horizon_days"]),
        primary_min_purchase_days=int(
            framing_config["primary_min_history_purchase_days"]
        ),
    )
    if not summarize_framing(framing)["fixed_target_labels_are_invariant_across_gaps"]:
        raise AssertionError("Labels changed across warning gaps for the same target instance.")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    framing.to_parquet(index_path, index=False, compression="zstd")
    report = summarize_framing(framing)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "framing_index": str(index_path),
        "framing_rows": len(framing),
        "framing_report": str(report_path),
    }

