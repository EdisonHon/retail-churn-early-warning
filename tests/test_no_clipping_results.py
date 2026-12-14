"""Check seed pairing and the fixed tabular reference in no-clipping comparisons."""

from statistics import stdev

import pandas as pd
import pytest

from retail_churn.evaluation.no_clipping_results import compare_no_clipping
from retail_churn.evaluation.primary_results import SUPPORTING_METRICS


def test_no_clipping_comparison_pairs_seeds_and_retains_tabular_ranks() -> None:
    ap_values = {
        "logistic_regression": ([0.43] * 3, [0.43] * 3),
        "xgboost": ([0.41, 0.45, 0.43], [0.44, 0.46, 0.45]),
        "gru": ([0.44, 0.46, 0.47], [0.44, 0.47, 0.46]),
    }
    rows = [
        {
            "model": model,
            "warning_gap_days": gap,
            "seed": seed,
            "fitted_seed": 4776 if model == "logistic_regression" else seed,
            "average_precision": ap,
            **dict.fromkeys(SUPPORTING_METRICS, 0.20),
        }
        for model, gaps in ap_values.items()
        for gap, values in zip((0, 7), gaps, strict=True)
        for seed, ap in zip((4776, 4777, 4778), values, strict=True)
    ]
    primary = pd.DataFrame(rows)
    no_clipping = primary.loc[primary["model"].eq("gru")].copy()
    no_clipping["average_precision"] = [0.42, 0.46, 0.51, 0.41, 0.40, 0.42]
    no_clipping["brier_score"] = [0.19, 0.20, 0.22, 0.20, 0.20, 0.20]
    table = compare_no_clipping(primary, no_clipping).set_index("warning_gap_days")

    assert table.loc[0, "paired_fits"] == 3
    assert table.loc[0, "mean_paired_ap_change"] == pytest.approx(0.02 / 3)
    assert table.loc[0, "paired_ap_change_sd"] == pytest.approx(stdev([-0.02, 0.0, 0.04]))
    assert table.loc[0, "mean_paired_brier_change"] == pytest.approx(0.01 / 3)
    assert table.loc[7, "primary_ap_rank"] == 1
    assert table.loc[7, "no_clipping_ap_rank"] == 3
    assert table.loc[7, "no_clipping_ap_difference_vs_xgboost"] == pytest.approx(-0.04)
    with pytest.raises(ValueError, match="exactly one primary reporting seed"):
        compare_no_clipping(primary, no_clipping.iloc[:-1])
