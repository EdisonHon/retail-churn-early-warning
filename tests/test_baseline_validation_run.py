"""Verify that a baseline validation run saves aligned, reproducible artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retail_churn.data.model_inputs import ModelInputBatch
from retail_churn.evaluation.metrics import evaluate_predictions, select_validation_threshold
from retail_churn.training import tabular_baseline


def test_validation_run_saves_only_validation_predictions_and_preserves_existing_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_splits = []

    class SampleInputs:
        """Supply a small aligned batch and record every selection."""

        def __init__(self, config_path: Path) -> None:
            pass

        def select(self, split: str, warning_gap_days: int) -> ModelInputBatch:
            """Return separate train and validation IDs for an easily separable example."""
            requested_splits.append(split)
            sample_ids = np.arange(8) + (0 if split == "train" else 8)
            labels = np.array([0, 0, 0, 0, 0, 0, 1, 1])
            metadata = pd.DataFrame(
                {
                    "SampleID": sample_ids,
                    "CustomerID": sample_ids + 100,
                    "TargetStart": pd.Timestamp("2020-01-06"),
                    "WarningGapDays": warning_gap_days,
                    "Split": split,
                    "Label": labels,
                }
            )
            tabular = pd.DataFrame({"recency_days": np.arange(8)}, index=sample_ids)
            return ModelInputBatch(metadata, tabular, np.zeros((8, 13, 8)), labels)

    monkeypatch.setattr(tabular_baseline, "ModelInputs", SampleInputs)
    destination = tabular_baseline.run_baseline_validation(
        "logistic_regression", 0, output_root=tmp_path
    )

    assert requested_splits == ["train", "validation"]
    metrics_path = destination / "validation_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions = pd.read_parquet(destination / "validation_predictions.parquet")
    assert predictions["SampleID"].tolist() == list(range(8, 16))
    assert predictions["Split"].eq("validation").all()
    threshold = metrics.pop("threshold")
    assert threshold == select_validation_threshold(predictions)
    assert metrics == evaluate_predictions(predictions, threshold)

    run_config = json.loads((destination / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["model_config"]["class_weight"] == "balanced"
    assert run_config["training_rows"] == run_config["validation_rows"] == 8
    assert run_config["seed"] == 4776
    with pytest.raises(FileExistsError, match="already exists"):
        tabular_baseline.run_baseline_validation("logistic_regression", 0, output_root=tmp_path)
    assert requested_splits == ["train", "validation"]
