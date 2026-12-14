"""Check seed handling, paired AP changes, baseline differences, and ranks."""

import math

import pandas as pd
import pytest

from retail_churn.evaluation.primary_results import SUPPORTING_METRICS, summarize_primary_metrics


def test_primary_results_count_real_fits_and_pair_seed_differences() -> None:
    scores = {
        "logistic_regression": ([0.40] * 3, [0.37] * 3),
        "xgboost": ([0.42, 0.43, 0.44], [0.37, 0.38, 0.39]),
        "gru": ([0.43, 0.44, 0.45], [0.42, 0.46, 0.47]),
    }
    rows = [
        {
            "model": model,
            "warning_gap_days": gap,
            "seed": seed,
            "fitted_seed": 4776 if model == "logistic_regression" else seed,
            "average_precision": ap,
            **dict.fromkeys(SUPPORTING_METRICS, ap),
        }
        for model, gaps in scores.items()
        for gap, values in zip((0, 7), gaps, strict=True)
        for seed, ap in zip((4776, 4777, 4778), values, strict=True)
    ]
    ap, supporting = summarize_primary_metrics(pd.DataFrame(rows))
    ap = ap.set_index(["model", "warning_gap_days"])
    logistic = ap.loc[("logistic_regression", 7)]
    gru = ap.loc[("gru", 7)]

    assert logistic["fitted_runs"] == 1
    assert math.isnan(logistic["seed_sd"]) and math.isnan(logistic["change_seed_sd"])
    assert logistic["mean_change_vs_gap_zero"] == pytest.approx(-0.03)
    assert gru["fitted_runs"] == 3
    assert gru["mean_ap"] == pytest.approx(0.45)
    assert gru["ap_rank"] == 1
    assert ap.loc[("xgboost", 7), "ap_rank"] == 2
    assert gru["mean_change_vs_gap_zero"] == pytest.approx(0.01)
    assert gru["change_seed_sd"] == pytest.approx(math.sqrt(0.0003))
    assert gru["ap_difference_vs_logistic_regression"] == pytest.approx(0.08)
    assert gru["ap_difference_vs_xgboost"] == pytest.approx(0.07)
    recall = supporting.set_index(["model", "warning_gap_days", "metric"]).loc[
        ("logistic_regression", 7, "recall")
    ]
    assert recall["mean"] == 0.37 and recall["fitted_runs"] == 1
    assert math.isnan(recall["seed_sd"])
