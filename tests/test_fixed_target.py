import pandas as pd

from retail_churn.features.framing import build_framing_index


def test_labels_are_fixed_when_warning_gap_changes() -> None:
    events = pd.DataFrame(
        {
            "CustomerID": [1, 1, 1, 2, 2],
            "Invoice": ["a", "b", "c", "d", "e"],
            "PurchaseDate": pd.to_datetime(
                ["2020-01-01", "2020-01-20", "2020-06-10", "2020-01-02", "2020-01-22"]
            ),
            "IsValidPurchase": [True, True, True, True, True],
            "IsCancellation": [False, False, False, False, False],
            "PurchaseRevenue": [10.0, 20.0, 30.0, 15.0, 25.0],
        }
    )

    framing = build_framing_index(
        events,
        observation_days=30,
        warning_gaps=[0, 7],
        horizon_days=30,
        primary_min_purchase_days=1,
    )

    label_counts = framing.groupby(["CustomerID", "TargetStart"])["Label"].nunique()
    assert label_counts.max() == 1

