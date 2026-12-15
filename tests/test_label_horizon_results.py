"""Check matched primary scoring and separate validation and test ranks by horizon."""

import pandas as pd
import pytest

from retail_churn.evaluation.label_horizon_results import (
    matched_primary_average_precision,
    summarize_horizon_average_precision,
)


def test_primary_score_uses_only_matched_keys_and_checks_labels() -> None:
    target = pd.Timestamp("2011-08-15")
    primary = pd.DataFrame(
        {
            "CustomerID": [3, 2, 1],
            "TargetStart": [target] * 3,
            "WarningGapDays": [14] * 3,
            "Label": [0, 0, 1],
            "Probability": [0.95, 0.4, 0.6],
        }
    )
    matched = primary.iloc[[2, 1]].copy()
    assert matched_primary_average_precision(matched, primary) == 1.0

    matched.loc[matched["CustomerID"].eq(1), "Label"] = 0
    with pytest.raises(AssertionError, match="matched primary test labels"):
        matched_primary_average_precision(matched, primary)


def test_horizon_summary_ranks_each_split_and_pairs_ap_by_seed() -> None:
    rows = []
    for horizon, shift in ((30, 0.15), (60, 0.0)):
        for gap, change in ((0, 0.0), (14, 0.08)):
            for model, seed, ap, validation_ap in (
                ("logistic_regression", 4776, 0.4, 0.6),
                ("xgboost", 4776, 0.50, 0.49),
                ("xgboost", 4777, 0.52, 0.51),
            ):
                rows.append(
                    {
                        "inactivity_horizon_days": horizon,
                        "warning_gap_days": gap,
                        "model": model,
                        "fitted_seed": seed,
                        "average_precision": ap + shift + change,
                        "validation_ap": validation_ap + shift,
                        "test_rows": 100,
                        "test_positives": 45 if horizon == 30 else 25,
                        "primary_ap_on_matched_60d": ap if horizon == 60 else None,
                        "change_vs_primary_on_matched_60d": change if horizon == 60 else None,
                    }
                )

    summary = summarize_horizon_average_precision(pd.DataFrame([*rows, rows[-1]])).set_index(
        ["inactivity_horizon_days", "warning_gap_days", "model"], verify_integrity=True
    )
    assert len(summary) == 8
    xgb_60 = summary.loc[(60, 14, "xgboost")]
    assert xgb_60.mean_ap == pytest.approx(0.59)
    assert xgb_60.validation_mean_ap == pytest.approx(0.50)
    assert xgb_60.mean_change_vs_gap_zero == pytest.approx(0.08)
    assert xgb_60.mean_change_vs_primary_on_matched_60d == pytest.approx(0.08)
    assert xgb_60.primary_mean_ap_on_matched_60d == pytest.approx(0.51)
    assert xgb_60.ap_rank == 1 and xgb_60.validation_ap_rank == 2 and xgb_60.fitted_runs == 2
    lr_30 = summary.loc[(30, 0, "logistic_regression")]
    assert lr_30.test_positive_rate == 0.45 and lr_30.fitted_runs == 1
    assert pd.isna(lr_30.seed_sd) and pd.isna(lr_30.primary_mean_ap_on_matched_60d)
