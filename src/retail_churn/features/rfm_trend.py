"""Build tabular RFM and trend features for the existing weekly sample index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retail_churn.features.weekly import RECENCY_CAP_DAYS

BASELINE_FEATURES = (
    "recency_days",
    "frequency",
    "monetary",
    "purchase_days",
    "active_weeks",
    "product_day_variety",
    "average_order_value",
    "average_order_quantity",
    "cancellation_invoice_ratio",
    "return_to_purchase_value_ratio",
    "frequency_change_last_30_days",
    "monetary_change_last_30_days",
    "weekly_frequency_slope",
    "weekly_monetary_slope",
    "observed_tenure_days",
)


def build_baseline_features(
    metadata: pd.DataFrame, events: pd.DataFrame, weekly: np.ndarray
) -> pd.DataFrame:
    """Return the 15 RFM and trend features keyed by SampleID.

    Reuse the weekly bins for aggregate features and use dated purchase events for
    exact 30-day comparisons and observed customer tenure.
    """
    if len(weekly) != len(metadata) or not np.array_equal(
        metadata["SampleID"].to_numpy(), np.arange(len(metadata))
    ):
        raise ValueError("Weekly rows must align with contiguous SampleIDs.")

    events = events.assign(EventDay=pd.to_datetime(events["PurchaseDate"]).dt.normalize())
    purchases = events.loc[events["IsValidPurchase"]].sort_values("EventDay")
    first_purchase = purchases.groupby("CustomerID", observed=True)["EventDay"].min()
    # 1. Derive trend weights using bin midpoints and a common seven-day rate.
    widths = np.array([6, *([7] * 12)])
    midpoints = (widths.cumsum() - widths / 2) / 7.0
    centered = midpoints - midpoints.mean()
    slope_weights = (centered / (centered @ centered)) * (7 / widths)
    frames = []
    for (start, end), group in metadata.groupby(
        ["ObservationStart", "ObservationEnd"], sort=False, observed=True
    ):
        customers = pd.Index(group["CustomerID"], name="CustomerID")
        sample_ids = group["SampleID"].to_numpy()
        sequence = weekly[sample_ids]
        # 2. Compare the latest 30 days with the preceding 30 days.
        observed = purchases.loc[
            purchases["EventDay"].between(start, end) & purchases["CustomerID"].isin(customers)
        ].copy()
        age = (end - observed["EventDay"]).dt.days
        observed["period"] = age.floordiv(30)
        periods = observed.groupby(["CustomerID", "period"], observed=True).agg(
            frequency=("Invoice", "size"), monetary=("PurchaseRevenue", "sum")
        )
        comparison = periods.reindex(
            pd.MultiIndex.from_product([customers, [0, 1]]), fill_value=0
        ).to_numpy().reshape(-1, 2, 2)
        changes = comparison[:, 0] - comparison[:, 1]

        # 3. Summarize the same weekly activity used by the sequence models.
        totals = sequence.sum(axis=1, dtype=np.float64)
        frequency, purchase_days, variety, quantity, monetary, cancellations, returns, _ = (
            totals.T
        )
        first = first_purchase.reindex(customers)
        # Tenure can use earlier history through the observation cutoff.
        tenure = (end - first.where(first.le(end))).dt.days.fillna(0).to_numpy()
        frame = pd.DataFrame({
            "SampleID": sample_ids,
            "recency_days": np.minimum(sequence[:, -1, -1], RECENCY_CAP_DAYS),
            "frequency": frequency,
            "monetary": monetary,
            "purchase_days": purchase_days,
            "active_weeks": np.count_nonzero(sequence[:, :, 0], axis=1),
            "product_day_variety": variety,
            "average_order_value": monetary / np.maximum(frequency, 1),
            "average_order_quantity": quantity / np.maximum(frequency, 1),
            "cancellation_invoice_ratio": cancellations / np.maximum(frequency + cancellations, 1),
            "return_to_purchase_value_ratio": np.divide(
                returns, monetary, out=np.zeros_like(returns), where=monetary > 0
            ),
            "frequency_change_last_30_days": changes[:, 0],
            "monetary_change_last_30_days": changes[:, 1],
            "weekly_frequency_slope": sequence[:, :, 0] @ slope_weights,
            "weekly_monetary_slope": sequence[:, :, 4] @ slope_weights,
            "observed_tenure_days": tenure,
        })
        frames.append(frame)

    result = pd.concat(frames, ignore_index=True).sort_values("SampleID", ignore_index=True)
    if not np.array_equal(result["SampleID"], metadata["SampleID"]):
        raise AssertionError("Baseline and weekly sample IDs differ.")
    if not np.isfinite(result[list(BASELINE_FEATURES)].to_numpy()).all():
        raise AssertionError("Baseline features contain non-finite values.")
    return result[["SampleID", *BASELINE_FEATURES]]
