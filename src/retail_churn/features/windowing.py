"""Leakage-aware temporal snapshot utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SnapshotStats:
    target_start: str
    observation_start: str
    observation_end: str
    observation_days: int
    warning_gap_days: int
    horizon_days: int
    eligible_customers: int
    inactive_customers: int
    inactivity_rate: float | None


def evaluate_snapshot(
    purchases: pd.DataFrame,
    target_start: pd.Timestamp,
    observation_days: int,
    warning_gap_days: int,
    horizon_days: int,
) -> SnapshotStats:
    """Measure an inactivity label using strictly separated historical and future windows.

    ``purchases`` must contain ``CustomerID`` and normalized ``PurchaseDate`` columns.
    A customer is eligible after at least one purchase in the observation window. The label is
    positive when that customer has no purchase in the fixed target horizon. Increasing the
    warning gap moves the observation window earlier without moving the target horizon.
    """
    target_start = pd.Timestamp(target_start).normalize()
    observation_days = int(observation_days)
    warning_gap_days = int(warning_gap_days)
    horizon_days = int(horizon_days)
    history_end = target_start - pd.Timedelta(warning_gap_days + 1, unit="D")
    history_start = history_end - pd.Timedelta(observation_days - 1, unit="D")
    future_start = target_start
    future_end = target_start + pd.Timedelta(horizon_days - 1, unit="D")

    history = purchases.loc[
        purchases["PurchaseDate"].between(history_start, history_end, inclusive="both"),
        "CustomerID",
    ]
    eligible = pd.Index(history.dropna().unique())

    future = purchases.loc[
        purchases["PurchaseDate"].between(future_start, future_end, inclusive="both"),
        "CustomerID",
    ]
    returning = pd.Index(future.dropna().unique())
    inactive = eligible.difference(returning)

    eligible_count = len(eligible)
    inactive_count = len(inactive)
    rate = inactive_count / eligible_count if eligible_count else None
    return SnapshotStats(
        target_start=target_start.date().isoformat(),
        observation_start=history_start.date().isoformat(),
        observation_end=history_end.date().isoformat(),
        observation_days=observation_days,
        warning_gap_days=warning_gap_days,
        horizon_days=horizon_days,
        eligible_customers=eligible_count,
        inactive_customers=inactive_count,
        inactivity_rate=rate,
    )

