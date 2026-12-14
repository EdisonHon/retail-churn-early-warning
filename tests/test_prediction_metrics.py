"""Test the shared probability, threshold, and weekly alert calculations."""

import numpy as np
import pandas as pd
import pytest

from retail_churn.evaluation.metrics import (
    PREDICTION_COLUMNS,
    evaluate_predictions,
    make_predictions,
    select_validation_threshold,
)


def metadata_for(labels: list[int], weeks: list[int], split: str = "validation") -> pd.DataFrame:
    """Build one split of aligned metadata for hand-calculated examples."""
    sample_ids = np.arange(len(labels))
    return pd.DataFrame(
        {
            "SampleID": sample_ids,
            "CustomerID": sample_ids + 100,
            "TargetStart": pd.Timestamp("2020-01-06")
            + pd.to_timedelta(np.array(weeks) * 7, unit="D"),
            "WarningGapDays": 0,
            "Split": split,
            "Label": labels,
            "ObservationEnd": pd.Timestamp("2020-01-05"),
        }
    )


def test_metrics_match_hand_calculations_and_choose_the_higher_f1_tie() -> None:
    metadata = metadata_for([1, 0, 0, 1], [0, 0, 1, 1])
    predictions = make_predictions(metadata, np.array([0.9, 0.8, 0.7, 0.6]))

    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    threshold = select_validation_threshold(predictions)
    assert threshold == 0.9
    assert evaluate_predictions(predictions, threshold) == pytest.approx(
        {
            "average_precision": 0.75,
            "roc_auc": 0.5,
            "brier_score": 0.325,
            "precision": 1.0,
            "recall": 0.5,
            "f1": 2 / 3,
            "recall_at_5_percent": 0.5,
            "recall_at_10_percent": 0.5,
        }
    )


def test_weekly_alert_budget_rounds_up_and_breaks_score_ties_by_sample_id() -> None:
    labels = [1] + [0] * 10 + [1] + [0] * 18
    metadata = metadata_for(labels, [0] * 10 + [1] * 20)
    predictions = make_predictions(metadata, np.full(30, 0.8)).iloc[::-1]

    metrics = evaluate_predictions(predictions, threshold=0.9)

    assert metrics["recall_at_5_percent"] == 0.5
    assert metrics["recall_at_10_percent"] == 1
    assert metrics["f1"] == 0


def test_test_predictions_require_a_frozen_threshold() -> None:
    predictions = make_predictions(metadata_for([1, 0], [0, 0], "test"), np.array([0.8, 0.3]))

    with pytest.raises(ValueError, match="on validation predictions"):
        select_validation_threshold(predictions)
    assert evaluate_predictions(predictions, threshold=0.9)["recall"] == 0


def test_score_split_without_positives() -> None:
    predictions = make_predictions(metadata_for([0, 0], [0, 0]), np.array([0.8, 0.3]))

    with pytest.raises(ValueError, match="both label classes"):
        select_validation_threshold(predictions)
    metrics = evaluate_predictions(predictions, threshold=0.5)
    assert metrics["average_precision"] == 0
    assert metrics["roc_auc"] is None
    assert metrics["recall_at_5_percent"] == 0


@pytest.mark.parametrize("scores", [np.array([0.9]), np.array([0.9, np.nan]), np.array([0.9, 2])])
def test_reject_invalid_prediction_probabilities(scores: np.ndarray) -> None:
    with pytest.raises(ValueError, match="probability|probabilities|complete"):
        make_predictions(metadata_for([1, 0], [0, 0]), scores)
