"""Evaluate aligned inactivity probabilities for one split and warning gap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

PREDICTION_COLUMNS = (
    "SampleID",
    "CustomerID",
    "TargetStart",
    "WarningGapDays",
    "Split",
    "Label",
    "Probability",
)


def make_predictions(metadata: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    """Attach one probability of Label=1 per metadata row in prediction order."""
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.shape != (len(metadata),):
        raise ValueError("Expected one probability per metadata row.")
    predictions = metadata.loc[:, list(PREDICTION_COLUMNS[:-1])].reset_index(drop=True)
    predictions["Probability"] = scores
    _prediction_values(predictions)
    return predictions


def select_validation_threshold(predictions: pd.DataFrame) -> float:
    """Choose the validation F1 maximum, using the highest threshold among ties."""
    labels, scores = _prediction_values(predictions)
    if not predictions["Split"].eq("validation").all():
        raise ValueError("Select the decision threshold on validation predictions.")
    if np.unique(labels).size != 2:
        raise ValueError("Validation threshold selection requires both label classes.")

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision/recall point has no associated threshold.
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator > 0
    )
    # Equal F1 values can round differently. Prefer the higher cutoff in a numerical tie.
    best = np.isclose(f1, f1.max(), rtol=0, atol=1e-12)
    return float(thresholds[best].max())


def evaluate_predictions(predictions: pd.DataFrame, threshold: float) -> dict[str, float | None]:
    """Score one split with a fixed threshold and per-target-week alert budgets."""
    labels, scores = _prediction_values(predictions)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The decision threshold must be a finite probability.")

    # 1. Measure discrimination and squared probability error on the continuous scores.
    positives = int(labels.sum())
    metrics = {
        "average_precision": float(average_precision_score(labels, scores)) if positives else 0.0,
        "roc_auc": float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None,
        "brier_score": float(brier_score_loss(labels, scores)),
    }

    # 2. Apply the supplied cutoff to calculate alert precision, recall, and F1.
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, scores >= threshold, average="binary", zero_division=0
    )
    metrics.update(precision=float(precision), recall=float(recall), f1=float(f1))

    # 3. Fill each weekly budget by score, breaking ties by SampleID.
    ranked = predictions.sort_values(
        ["TargetStart", "Probability", "SampleID"], ascending=[True, False, True]
    )
    weeks = ranked.groupby("TargetStart", sort=False)
    weekly_ranks = weeks.cumcount()
    week_sizes = weeks["SampleID"].transform("size")
    for percent in (5, 10):
        # Round up so that a nonempty target week has at least one available alert.
        budget = (week_sizes * percent + 99) // 100
        alerted = ranked.loc[weekly_ranks.lt(budget), "Label"].sum()
        metrics[f"recall_at_{percent}_percent"] = float(alerted / positives) if positives else 0.0
    return metrics


def _prediction_values(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate the prediction keys and extract binary labels and probabilities."""
    missing = set(PREDICTION_COLUMNS).difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction columns are missing: {', '.join(sorted(missing))}.")
    if (
        predictions.empty
        or predictions[list(PREDICTION_COLUMNS)].isna().any(axis=None)
        or not predictions["SampleID"].is_unique
        or not pd.api.types.is_integer_dtype(predictions["SampleID"])
        or predictions["Split"].nunique() != 1
        or predictions["WarningGapDays"].nunique() != 1
    ):
        raise ValueError("Expected complete, unique prediction rows for one split and warning gap.")

    if not predictions["Label"].isin([0, 1]).all():
        raise ValueError("Prediction labels must be binary.")
    if not pd.api.types.is_numeric_dtype(predictions["Probability"]):
        raise ValueError("Prediction probabilities must be numeric.")
    scores = predictions["Probability"].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Prediction probabilities must be finite values between 0 and 1.")
    return predictions["Label"].to_numpy(dtype=np.int8), scores
