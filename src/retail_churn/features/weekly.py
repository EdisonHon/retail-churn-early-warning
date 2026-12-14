"""Build fixed-length weekly customer sequences without future leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from retail_churn.data.splits import assign_purged_chronological_splits
from retail_churn.utils.paths import PROJECT_ROOT, project_path

SEQUENCE_LENGTH = 13
RECENCY_CAP_DAYS = 365
FEATURE_NAMES = (
    "purchase_invoice_count",
    "purchase_day_count",
    "product_day_variety",
    "purchase_quantity",
    "purchase_revenue",
    "cancellation_invoice_count",
    "return_value",
    "days_since_last_purchase",
)


def aggregate_daily_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate timestamped line items to leakage-safe customer-day features."""
    frame = transactions.copy()
    frame["EventDate"] = pd.to_datetime(frame["InvoiceDate"]).dt.normalize()
    keys = ["CustomerID", "EventDate"]

    purchases = frame.loc[frame["IsValidPurchase"]]
    purchase_daily = purchases.groupby(keys, observed=True).agg(
        purchase_invoice_count=("Invoice", "nunique"),
        product_day_variety=("StockCode", "nunique"),
        purchase_quantity=("PurchaseQuantity", "sum"),
        purchase_revenue=("PurchaseRevenue", "sum"),
    )
    purchase_daily["purchase_day_count"] = 1

    cancellations = frame.loc[frame["IsCancellation"]]
    cancellation_daily = cancellations.groupby(keys, observed=True).agg(
        cancellation_invoice_count=("Invoice", "nunique")
    )
    returns = frame.loc[frame["ReturnValue"].gt(0)]
    return_daily = returns.groupby(keys, observed=True).agg(return_value=("ReturnValue", "sum"))

    daily = purchase_daily.join(cancellation_daily, how="outer").join(
        return_daily, how="outer"
    )
    daily = daily.fillna(0).reset_index()
    ordered = [name for name in FEATURE_NAMES if name != "days_since_last_purchase"]
    return daily[["CustomerID", "EventDate", *ordered]].sort_values(
        ["EventDate", "CustomerID"], ignore_index=True
    )


def _sequence_endpoints(observation_end: pd.Timestamp) -> pd.DatetimeIndex:
    """Return the endpoints for an initial six-day bin and twelve full weeks."""
    first_end = pd.Timestamp(observation_end).normalize() - pd.Timedelta(84, unit="D")
    return pd.date_range(first_end, periods=SEQUENCE_LENGTH, freq="7D")


def _recency_lookup(
    transactions: pd.DataFrame,
    customer_ids: np.ndarray,
    endpoints: pd.DatetimeIndex,
    cap_days: int,
) -> np.ndarray:
    """Return the capped days since the latest purchase at each bin endpoint."""
    purchases = transactions.loc[transactions["IsValidPurchase"], ["CustomerID", "InvoiceDate"]]
    purchases = purchases.assign(
        PurchaseDate=pd.to_datetime(purchases["InvoiceDate"]).dt.normalize()
    )
    histories = {
        int(customer_id): group["PurchaseDate"].drop_duplicates().sort_values().to_numpy(
            dtype="datetime64[D]"
        )
        for customer_id, group in purchases.groupby("CustomerID", observed=True)
    }
    endpoint_days = endpoints.to_numpy(dtype="datetime64[D]")
    lookup = np.full((len(customer_ids), len(endpoints)), cap_days, dtype=np.float32)
    for row, customer_id in enumerate(customer_ids):
        history = histories.get(int(customer_id))
        if history is None or not len(history):
            continue
        positions = np.searchsorted(history, endpoint_days, side="right") - 1
        valid = positions >= 0
        deltas = (endpoint_days[valid] - history[positions[valid]]).astype("timedelta64[D]")
        lookup[row, valid] = np.minimum(deltas.astype(np.int64), cap_days)
    return lookup


def build_weekly_feature_array(
    metadata: pd.DataFrame,
    transactions: pd.DataFrame,
    recency_cap_days: int = RECENCY_CAP_DAYS,
) -> np.ndarray:
    """Build an unscaled array with shape (samples, 13, features).

    SampleID is the row index. Every relative-time bin is a valid step, including
    bins without purchases.
    """
    required_ids = np.arange(len(metadata), dtype=np.int64)
    if not np.array_equal(metadata["SampleID"].to_numpy(), required_ids):
        raise ValueError("SampleID must be contiguous and aligned with metadata rows.")

    # 1. Aggregate daily activity and precompute recency at each bin endpoint.
    daily = aggregate_daily_features(transactions)
    customer_ids = np.sort(metadata["CustomerID"].unique())
    observation_ends = pd.DatetimeIndex(
        pd.to_datetime(metadata["ObservationEnd"]).drop_duplicates().sort_values()
    )
    endpoints = pd.DatetimeIndex(
        sorted({date for end in observation_ends for date in _sequence_endpoints(end)})
    )
    customer_positions = pd.Series(np.arange(len(customer_ids)), index=customer_ids)
    endpoint_positions = pd.Series(np.arange(len(endpoints)), index=endpoints)
    recency = _recency_lookup(
        transactions=transactions,
        customer_ids=customer_ids,
        endpoints=endpoints,
        cap_days=recency_cap_days,
    )

    # 2. Keep all bins and initialize activity channels to zero.
    features = np.zeros(
        (len(metadata), SEQUENCE_LENGTH, len(FEATURE_NAMES)), dtype=np.float32
    )
    aggregation_features = FEATURE_NAMES[:-1]
    # 3. Fill each sample using its observation window and bin endpoints.
    group_columns = ["TargetStart", "WarningGapDays"]
    for _, group in metadata.groupby(group_columns, sort=False, observed=True):
        observation_start = pd.Timestamp(group["ObservationStart"].iloc[0])
        observation_end = pd.Timestamp(group["ObservationEnd"].iloc[0])
        if (observation_end - observation_start).days + 1 != 90:
            raise AssertionError("Every observation window must contain exactly 90 days.")

        group_customer_ids = group["CustomerID"].to_numpy()
        group_sample_ids = group["SampleID"].to_numpy()
        group_endpoints = _sequence_endpoints(observation_end)
        customer_rows = customer_positions.loc[group_customer_ids].to_numpy()
        date_columns = endpoint_positions.loc[group_endpoints].to_numpy()
        features[group_sample_ids, :, -1] = recency[
            customer_rows[:, None], date_columns[None, :]
        ]

        observed = daily.loc[
            daily["EventDate"].between(observation_start, observation_end, inclusive="both")
            & daily["CustomerID"].isin(group_customer_ids)
        ].copy()
        if observed.empty:
            continue
        days_before_end = (observation_end - observed["EventDate"]).dt.days
        observed["WeekIndex"] = 12 - days_before_end.floordiv(7)
        weekly = observed.groupby(
            ["CustomerID", "WeekIndex"], as_index=False, observed=True
        )[list(aggregation_features)].sum()
        sample_by_customer = pd.Series(group_sample_ids, index=group_customer_ids)
        sample_rows = sample_by_customer.loc[weekly["CustomerID"]].to_numpy()
        week_rows = weekly["WeekIndex"].to_numpy(dtype=np.int64)
        features[sample_rows, week_rows, :-1] = weekly[
            list(aggregation_features)
        ].to_numpy(dtype=np.float32)

    if not np.isfinite(features).all():
        raise AssertionError("Weekly feature array contains NaN or infinite values.")
    return features


def summarize_dataset(
    metadata: pd.DataFrame,
    features: np.ndarray,
    split_plan: dict[str, Any],
) -> dict[str, Any]:
    """Summarize split sizes, class balance, sparsity, and leakage checks."""
    label_counts = metadata.groupby(["CustomerID", "TargetStart"], observed=True)[
        "Label"
    ].nunique()
    split_counts = metadata.groupby(["CustomerID", "TargetStart"], observed=True)[
        "Split"
    ].nunique()
    observation_lengths = (
        pd.to_datetime(metadata["ObservationEnd"])
        - pd.to_datetime(metadata["ObservationStart"])
    ).dt.days + 1
    target_lengths = (
        pd.to_datetime(metadata["TargetEnd"]) - pd.to_datetime(metadata["TargetStart"])
    ).dt.days + 1
    realized_gaps = (
        pd.to_datetime(metadata["TargetStart"])
        - pd.to_datetime(metadata["ObservationEnd"])
    ).dt.days - 1

    split_summary: dict[str, Any] = {}
    for split_name in (
        "train",
        "purge_train_validation",
        "validation",
        "purge_validation_test",
        "test",
    ):
        group = metadata.loc[metadata["Split"].eq(split_name)]
        gap_zero = group.loc[group["WarningGapDays"].eq(0)]
        split_summary[split_name] = {
            "sequence_rows_all_gaps": len(group),
            "customer_target_pairs": len(gap_zero),
            "unique_customers": int(group["CustomerID"].nunique()),
            "target_anchors": int(group["TargetStart"].nunique()),
            "target_start_min": group["TargetStart"].min().date().isoformat(),
            "target_start_max": group["TargetStart"].max().date().isoformat(),
            "positive_rate": float(group["Label"].mean()),
        }

    active_mask = metadata["Split"].isin(["train", "validation", "test"]).to_numpy()
    activity = features[active_mask, :, :-1]
    no_purchase = features[active_mask, :, 0].sum(axis=1) == 0
    active_features = features[active_mask]
    feature_statistics: dict[str, Any] = {}
    for feature_index, feature_name in enumerate(FEATURE_NAMES):
        values = active_features[:, :, feature_index].reshape(-1)
        feature_statistics[feature_name] = {
            "zero_rate": float(np.mean(values == 0)),
            "negative_count": int(np.sum(values < 0)),
            "p50": float(np.quantile(values, 0.50)),
            "p90": float(np.quantile(values, 0.90)),
            "p99": float(np.quantile(values, 0.99)),
            "p999": float(np.quantile(values, 0.999)),
            "max": float(values.max()),
        }

    by_split_gap: dict[str, Any] = {}
    active_metadata = metadata.loc[active_mask].copy()
    active_metadata["AllZeroPurchaseSequence"] = no_purchase
    for (split_name, gap), group in active_metadata.groupby(
        ["Split", "WarningGapDays"], observed=True
    ):
        by_split_gap[f"{split_name}_gap_{int(gap)}"] = {
            "rows": len(group),
            "unique_customers": int(group["CustomerID"].nunique()),
            "positive_rate": float(group["Label"].mean()),
            "all_zero_purchase_sequence_rate": float(
                group["AllZeroPurchaseSequence"].mean()
            ),
        }

    customer_sets = {
        split_name: set(metadata.loc[metadata["Split"].eq(split_name), "CustomerID"])
        for split_name in ("train", "validation", "test")
    }
    report = {
        "cohort": "established",
        "array_shape": list(features.shape),
        "feature_names": list(FEATURE_NAMES),
        "sequence_length": SEQUENCE_LENGTH,
        "finite_values_only": bool(np.isfinite(features).all()),
        "metadata_checks": {
            "sample_ids_are_unique": metadata["SampleID"].nunique() == len(metadata),
            "array_rows_match_metadata": features.shape[0] == len(metadata),
            "labels_are_invariant_across_gaps": bool(label_counts.max() == 1),
            "splits_are_invariant_across_gaps": bool(split_counts.max() == 1),
            "all_observation_windows_are_90_days": bool(observation_lengths.eq(90).all()),
            "all_target_windows_are_60_days": bool(target_lengths.eq(60).all()),
            "all_warning_gaps_are_exact": bool(
                realized_gaps.eq(metadata["WarningGapDays"]).all()
            ),
        },
        "split_plan": split_plan,
        "splits": split_summary,
        "by_split_and_gap": by_split_gap,
        "customer_overlap": {
            "train_validation": len(
                customer_sets["train"] & customer_sets["validation"]
            ),
            "train_test": len(customer_sets["train"] & customer_sets["test"]),
            "validation_test": len(
                customer_sets["validation"] & customer_sets["test"]
            ),
            "interpretation": (
                "Expected for temporal forecasting; CustomerID is not a model feature."
            ),
        },
        "active_split_quality": {
            "all_sequences_have_13_steps": features.shape[1] == SEQUENCE_LENGTH,
            "activity_feature_zero_rate": float(np.mean(activity == 0)),
            "all_zero_purchase_sequence_rate": float(no_purchase.mean()),
            "recency_min": float(features[active_mask, :, -1].min()),
            "recency_max": float(features[active_mask, :, -1].max()),
        },
        "active_split_feature_statistics": feature_statistics,
    }
    return report


def run_weekly_dataset_build(config_path: Path | None = None) -> dict[str, str | int]:
    """Build primary-cohort sequences, purged split metadata, schema, and audit JSON."""
    config_path = config_path or PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    framing = pd.read_parquet(project_path(config["paths"]["framing_index"]))
    transactions = pd.read_parquet(project_path(config["paths"]["transactions"]))

    metadata = framing.loc[framing["PrimaryCohort"]].copy()
    metadata = metadata.sort_values(
        ["TargetStart", "CustomerID", "WarningGapDays"], ignore_index=True
    )
    split_config = config["split"]
    framing_config = config["temporal_framing"]
    metadata, split_plan = assign_purged_chronological_splits(
        metadata=metadata,
        horizon_days=int(framing_config["primary_inactivity_horizon_days"]),
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
        test_fraction=float(split_config["test_fraction"]),
    )
    # Assign array row IDs after splitting so that purge rows keep stable positions.
    metadata.insert(0, "SampleID", np.arange(len(metadata), dtype=np.int64))
    features = build_weekly_feature_array(metadata, transactions)
    report = summarize_dataset(metadata, features, split_plan)

    feature_path = project_path(config["paths"]["weekly_features"])
    metadata_path = project_path(config["paths"]["weekly_metadata"])
    schema_path = project_path(config["paths"]["weekly_schema"])
    report_path = project_path(config["paths"]["dataset_audit_json"])
    for path in (feature_path, metadata_path, schema_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    np.save(feature_path, features, allow_pickle=False)
    metadata.to_parquet(metadata_path, index=False, compression="zstd")
    schema = {
        "shape_order": ["sample", "relative_week", "feature"],
        "feature_names": list(FEATURE_NAMES),
        "sequence_length": SEQUENCE_LENGTH,
        "observation_days": 90,
        "binning": "earliest 6-day bin followed by twelve 7-day bins",
        "recency_cap_days": RECENCY_CAP_DAYS,
        "scaled": False,
        "scaling_policy": "fit transformations on training rows only during modeling",
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "feature_path": str(feature_path),
        "metadata_path": str(metadata_path),
        "schema_path": str(schema_path),
        "report_path": str(report_path),
        "samples": len(metadata),
    }

