import pandas as pd

from retail_churn.features.weekly import FEATURE_NAMES, build_weekly_feature_array


def test_weekly_features_exclude_gap_and_target_transactions() -> None:
    metadata = pd.DataFrame(
        {
            "SampleID": [0],
            "CustomerID": [1],
            "TargetStart": pd.to_datetime(["2020-04-15"]),
            "WarningGapDays": [14],
            "ObservationStart": pd.to_datetime(["2020-01-02"]),
            "ObservationEnd": pd.to_datetime(["2020-03-31"]),
        }
    )
    dates = pd.to_datetime(["2019-12-20", "2020-03-25", "2020-04-05", "2020-04-20"])
    transactions = pd.DataFrame(
        {
            "CustomerID": [1, 1, 1, 1],
            "Invoice": ["a", "b", "c", "d"],
            "StockCode": ["x", "y", "z", "q"],
            "InvoiceDate": dates,
            "IsCancellation": [False, False, False, False],
            "IsValidPurchase": [True, True, True, True],
            "PurchaseQuantity": [1, 1, 1, 1],
            "PurchaseRevenue": [5.0, 10.0, 999.0, 999.0],
            "ReturnValue": [0.0, 0.0, 0.0, 0.0],
        }
    )

    features = build_weekly_feature_array(metadata, transactions)
    revenue_index = FEATURE_NAMES.index("purchase_revenue")
    recency_index = FEATURE_NAMES.index("days_since_last_purchase")

    assert features.shape == (1, 13, len(FEATURE_NAMES))
    assert features[0, :, revenue_index].sum() == 10.0
    assert features[0, -1, recency_index] == 6.0

