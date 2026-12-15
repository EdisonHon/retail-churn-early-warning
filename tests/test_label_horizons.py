"""Regression checks for the primary-aligned calendar and inclusive horizon labels."""

import pandas as pd

from retail_churn.data.label_horizons import label_horizon_metadata, matched_horizon_calendar


def _primary_calendar() -> pd.DataFrame:
    """Create a weekly 60-day calendar with eight purge weeks at each boundary."""
    return pd.DataFrame(
        {
            "TargetStart": pd.date_range("2020-01-06", periods=57, freq="W-MON"),
            "Split": (
                ["train"] * 21
                + ["purge_train_validation"] * 8
                + ["validation"] * 11
                + ["purge_validation_test"] * 8
                + ["test"] * 9
            ),
        }
    )


def test_longest_horizon_purges_earlier_splits_and_trims_the_test_tail() -> None:
    primary = _primary_calendar()
    last_mature_test = primary.loc[51, "TargetStart"]
    last_purchase = last_mature_test + pd.Timedelta(89, unit="D")
    matched = matched_horizon_calendar(primary, last_purchase, 90)

    assert matched.groupby("Split").size().to_dict() == {
        "train": 17,
        "purge_train_validation": 12,
        "validation": 7,
        "purge_validation_test": 12,
        "test": 4,
    }
    assert (
        matched.loc[matched["Split"].eq("validation"), "TargetStart"].min()
        == primary.loc[29, "TargetStart"]
    )
    assert (
        matched.loc[matched["Split"].eq("test"), "TargetStart"].tolist()
        == primary.loc[48:51, "TargetStart"].tolist()
    )
    for earlier, later in [("train", "validation"), ("validation", "test")]:
        end = matched.loc[matched["Split"].eq(earlier), "TargetStart"].max()
        start = matched.loc[matched["Split"].eq(later), "TargetStart"].min()
        assert end + pd.Timedelta(89, unit="D") < start


def test_labels_include_both_target_edges_and_ignore_invalid_purchases() -> None:
    calendar = _primary_calendar()
    target = calendar.loc[48, "TargetStart"]
    offsets = {1: 0, 2: 29, 3: 30, 4: 59, 5: 60, 6: 89, 7: 90, 8: -1}
    purchases = {
        customer: target + pd.Timedelta(offset, unit="D") for customer, offset in offsets.items()
    }
    events = pd.DataFrame(
        [(customer, date, True) for customer, date in purchases.items()]
        + [
            (8, target, False),
            (999, calendar.loc[51, "TargetStart"] + pd.Timedelta(89, unit="D"), True),
        ],
        columns=["CustomerID", "PurchaseDate", "IsValidPurchase"],
    )
    rows = []
    for anchor in calendar.itertuples(index=False):
        start = anchor.TargetStart
        end = start + pd.Timedelta(59, unit="D")
        for customer, purchase in purchases.items():
            for gap in (0, 30):
                rows.append(
                    {
                        "SampleID": len(rows),
                        "CustomerID": customer,
                        "TargetStart": start,
                        "TargetEnd": end,
                        "ObservationStart": start - pd.Timedelta(90 + gap, unit="D"),
                        "ObservationEnd": start - pd.Timedelta(1 + gap, unit="D"),
                        "WarningGapDays": gap,
                        "Label": int(not start <= purchase <= end),
                        "Split": anchor.Split,
                    }
                )
    metadata, _ = label_horizon_metadata(pd.DataFrame(rows), events)

    assert list(metadata) == [30, 60, 90]
    for horizon, positive_ids in [(30, [3, 4, 5, 6, 7, 8]), (60, [5, 6, 7, 8]), (90, [7, 8])]:
        target_rows = metadata[horizon].loc[metadata[horizon]["TargetStart"].eq(target)]
        for gap in (0, 30):
            positive = target_rows.loc[
                target_rows["WarningGapDays"].eq(gap) & target_rows["Label"].eq(1)
            ]
            assert positive["CustomerID"].tolist() == positive_ids
