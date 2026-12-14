import pandas as pd

from retail_churn.data.splits import assign_purged_chronological_splits


def test_purged_split_separates_label_windows_and_keeps_gaps_together() -> None:
    anchors = pd.date_range("2020-01-06", periods=80, freq="7D")
    metadata = pd.DataFrame(
        [
            {
                "CustomerID": 1,
                "TargetStart": target,
                "TargetEnd": target + pd.Timedelta(59, unit="D"),
                "WarningGapDays": gap,
            }
            for target in anchors
            for gap in (0, 7, 14, 30)
        ]
    )

    result, plan = assign_purged_chronological_splits(
        metadata,
        horizon_days=60,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
    )

    assert plan["anchor_counts"] == {
        "train": 45,
        "validation": 10,
        "test": 9,
        "purge_train_validation": 8,
        "purge_validation_test": 8,
    }
    split_counts = result.groupby("TargetStart")["Split"].nunique()
    assert split_counts.max() == 1
    assert (
        result.loc[result["Split"].eq("train"), "TargetEnd"].max()
        < result.loc[result["Split"].eq("validation"), "TargetStart"].min()
    )
    assert (
        result.loc[result["Split"].eq("validation"), "TargetEnd"].max()
        < result.loc[result["Split"].eq("test"), "TargetStart"].min()
    )

