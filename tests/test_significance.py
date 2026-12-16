"""Check the weighted AP definition and the paired customer bootstrap."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from retail_churn.evaluation.significance import (
    average_precision_columns,
    bootstrap_comparisons,
    _weighted_ap,
)


def test_column_ap_matches_scikit_learn_with_and_without_ties() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=400)
    scores = rng.normal(size=(400, 3))
    scores[:, 1] = np.round(scores[:, 1])  # many ties
    scores[:, 2] = 1.0
    expected = [average_precision_score(labels, scores[:, column]) for column in range(3)]
    np.testing.assert_allclose(average_precision_columns(labels, scores), expected, rtol=1e-12, atol=1e-12)


def test_integer_weights_reproduce_duplicated_rows() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=200)
    values = rng.normal(size=200)
    weights = rng.integers(0, 4, size=200)
    order = np.argsort(-values, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(values[order]) != 0, True])
    weighted = _weighted_ap(weights, labels, [order], [ends])[0]
    repeated = np.repeat(np.arange(200), weights)
    assert weighted == pytest.approx(average_precision_score(labels[repeated], values[repeated]))


def test_bootstrap_pairs_models_and_gaps_and_recovers_the_point_estimate() -> None:
    rng = np.random.default_rng(2)
    rows, probabilities = [], {}
    labels = rng.integers(0, 2, size=600)
    metadata = pd.DataFrame(
        {"SampleID": np.arange(600), "CustomerID": np.arange(600) % 60, "Label": labels}
    )
    for gap in (0, 30):
        for model, strength in (("logistic_regression", 0.0), ("xgboost", 0.0), ("lstm", 3.0)):
            columns = [labels * strength + rng.normal(size=600) for _ in range(2)]
            probabilities[(gap, model)] = np.column_stack(columns)
            for seed, values in zip((4776, 4777), columns):
                rows.append(
                    {
                        "model": model,
                        "warning_gap_days": gap,
                        "fitted_seed": seed,
                        "average_precision": average_precision_score(labels, values),
                    }
                )
    table = bootstrap_comparisons(pd.DataFrame(rows), probabilities, metadata, resamples=50)
    baseline_rows = table.loc[table["comparison"].eq("ap_difference_vs_logistic_regression")]
    assert set(baseline_rows["warning_gap_days"]) == {0, 30}
    for row in baseline_rows.itertuples(index=False):
        lstm, baseline = probabilities[(row.warning_gap_days, "lstm")], probabilities[(row.warning_gap_days, "logistic_regression")]
        expected = np.mean([average_precision_score(labels, fit) for fit in lstm.T]) - np.mean(
            [average_precision_score(labels, fit) for fit in baseline.T]
        )
        assert row.observed == pytest.approx(expected)
        assert row.ci_low < row.observed < row.ci_high
        assert row.p_value == pytest.approx(2 / 51)
    change = table.loc[table["comparison"].eq("ap_change_vs_gap_zero") & table["model"].eq("lstm")]
    assert set(change["warning_gap_days"]) == {30}
    assert set(table["resamples"]) == {50}
    assert set(table["test_customers"]) == {60}
