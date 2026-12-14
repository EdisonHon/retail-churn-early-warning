import pandas as pd

from retail_churn.features.windowing import evaluate_snapshot


def test_snapshot_uses_only_future_window_after_gap() -> None:
    purchases = pd.DataFrame(
        {
            "CustomerID": [1, 1, 2, 2, 3, 3],
            "PurchaseDate": pd.to_datetime(
                [
                    "2020-01-10",
                    "2020-02-05",  # returns inside the fixed target window
                    "2020-01-15",
                    "2020-01-25",  # occurs inside warning gap and must not count
                    "2020-01-20",
                    "2020-04-10",  # occurs after horizon and must not count
                ]
            ),
        }
    )

    result = evaluate_snapshot(
        purchases,
        target_start=pd.Timestamp("2020-02-01"),
        observation_days=30,
        warning_gap_days=7,
        horizon_days=30,
    )

    assert result.eligible_customers == 3
    assert result.inactive_customers == 2
    assert result.inactivity_rate == 2 / 3

