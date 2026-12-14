"""Purged chronological splits for rolling inactivity targets."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def assign_purged_chronological_splits(
    metadata: pd.DataFrame,
    horizon_days: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign target dates to chronological splits with non-overlapping label windows.

    Return a split label for every row, including purge anchors. The boundary check
    concerns target windows. Label availability on the warning date is a separate check.
    """
    fractions = train_fraction + validation_fraction + test_fraction
    if not math.isclose(fractions, 1.0):
        raise ValueError("Split fractions must sum to one.")

    result = metadata.copy()
    result["TargetStart"] = pd.to_datetime(result["TargetStart"])
    result["TargetEnd"] = pd.to_datetime(result["TargetEnd"])
    anchors = pd.DatetimeIndex(result["TargetStart"].drop_duplicates().sort_values())
    if len(anchors) < 3:
        raise ValueError("At least three target anchors are required.")

    strides = anchors.to_series().diff().dropna().dt.days
    if strides.empty or strides.nunique() != 1:
        raise ValueError("Target anchors must use a regular stride.")
    stride_days = int(strides.iloc[0])
    # Retain enough time between adjacent splits to cover the full label horizon.
    purge_anchor_count = math.ceil(horizon_days / stride_days) - 1
    retained_anchor_count = len(anchors) - 2 * purge_anchor_count
    if retained_anchor_count < 3:
        raise ValueError("Not enough target anchors remain after purging.")

    train_count = round(retained_anchor_count * train_fraction)
    validation_count = round(retained_anchor_count * validation_fraction)
    test_count = retained_anchor_count - train_count - validation_count
    if min(train_count, validation_count, test_count) < 1:
        raise ValueError("Every active split must retain at least one target anchor.")

    train_stop = train_count
    first_purge_stop = train_stop + purge_anchor_count
    validation_stop = first_purge_stop + validation_count
    second_purge_stop = validation_stop + purge_anchor_count

    anchor_split = pd.Series(index=anchors, dtype="string")
    anchor_split.iloc[:train_stop] = "train"
    anchor_split.iloc[train_stop:first_purge_stop] = "purge_train_validation"
    anchor_split.iloc[first_purge_stop:validation_stop] = "validation"
    anchor_split.iloc[validation_stop:second_purge_stop] = "purge_validation_test"
    anchor_split.iloc[second_purge_stop:] = "test"
    result["Split"] = result["TargetStart"].map(anchor_split)

    active = result.loc[result["Split"].isin(["train", "validation", "test"])]
    train_target_end = active.loc[active["Split"].eq("train"), "TargetEnd"].max()
    validation_start = active.loc[
        active["Split"].eq("validation"), "TargetStart"
    ].min()
    validation_target_end = active.loc[
        active["Split"].eq("validation"), "TargetEnd"
    ].max()
    test_start = active.loc[active["Split"].eq("test"), "TargetStart"].min()
    if not train_target_end < validation_start:
        raise AssertionError("Training and validation label windows overlap.")
    if not validation_target_end < test_start:
        raise AssertionError("Validation and test label windows overlap.")

    plan = {
        "strategy": "purged_chronological",
        "stride_days": stride_days,
        "horizon_days": int(horizon_days),
        "purged_anchors_per_boundary": purge_anchor_count,
        "total_anchors": len(anchors),
        "retained_anchors": retained_anchor_count,
        "anchor_counts": anchor_split.value_counts().to_dict(),
        "train_target_end_max": train_target_end.date().isoformat(),
        "validation_target_start_min": validation_start.date().isoformat(),
        "validation_target_end_max": validation_target_end.date().isoformat(),
        "test_target_start_min": test_start.date().isoformat(),
        "label_windows_do_not_overlap": True,
    }
    return result, plan

