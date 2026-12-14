"""Verify the primary model budget and validation-only screening on synthetic samples."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retail_churn.data.model_inputs import ModelInputBatch
from retail_churn.training import primary_screening
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_screening import run_primary_screening, screening_status


def test_primary_protocol_expands_the_approved_screening_matrix() -> None:
    protocol = load_primary_protocol()
    jobs = protocol.screening_runs()
    assert len(jobs) == 96
    assert len({job.relative_path for job in jobs}) == len(jobs)
    assert protocol.gaps == (0, 7, 14, 30)
    assert protocol.seeds == (4776, 4777, 4778)
    assert {job.seed for job in jobs} == {4776}
    assert [config["C"] for config in protocol.model_candidates["logistic_regression"]] == [
        0.01,
        0.1,
        1,
        10,
    ]
    assert [
        (config["max_depth"], config["min_child_weight"])
        for config in protocol.model_candidates["xgboost"]
    ] == [(3, 5), (3, 1), (6, 5), (6, 1)]


@pytest.fixture
def synthetic_screening(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Fit one real Logistic candidate using tiny train and validation batches."""
    original = load_primary_protocol()
    candidates = {"logistic_regression": original.model_candidates["logistic_regression"]}
    protocol = replace(
        original,
        gaps=(0,),
        splits={split: {"weeks": 1, "rows": 8} for split in original.splits},
        model_candidates=candidates,
    )
    requested_splits = []

    class SyntheticInputs:
        """Provide deterministic inputs and record which partitions were requested."""

        def __init__(self, _path: Path) -> None:
            pass

        def split_counts(self) -> pd.DataFrame:
            """Return the synthetic row counts in the usual format."""
            return pd.DataFrame({split: [8] for split in protocol.splits}, index=[0])

        def target_week_counts(self) -> pd.Series:
            """Return the synthetic target week counts by split."""
            return pd.Series({split: 1 for split in protocol.splits})

        def select(self, split: str, gap: int) -> ModelInputBatch:
            """Construct the requested sample rows in matching feature order."""
            requested_splits.append(split)
            offset = {"train": 0, "validation": 8, "test": 16}[split]
            ids = np.arange(8) + offset
            labels = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
            metadata = pd.DataFrame(
                {
                    "SampleID": ids,
                    "CustomerID": ids + 100,
                    "TargetStart": pd.Timestamp("2020-01-06") + pd.Timedelta(offset, unit="D"),
                    "WarningGapDays": gap,
                    "Split": split,
                    "Label": labels,
                }
            )
            tabular = pd.DataFrame({"recency_days": np.arange(8)}, index=ids)
            return ModelInputBatch(
                metadata, tabular, np.zeros((8, 13, 8), dtype=np.float32), labels
            )

    monkeypatch.setattr(primary_screening, "ModelInputs", SyntheticInputs)
    checkpoint_root = tmp_path / "primary"
    job = protocol.screening_runs()[0]
    return protocol, checkpoint_root, job, requested_splits, SyntheticInputs


def test_primary_screening_resumes_and_refuses_conflicting_artifacts(synthetic_screening) -> None:
    protocol, root, job, requested_splits, _ = synthetic_screening
    assert screening_status(protocol, [job], root)["pending"] == [job.relative_path]
    assert run_primary_screening(protocol, [job], root, device="cpu") == 1
    assert requested_splits == ["train", "validation"]
    assert screening_status(protocol, [job], root)["complete"] == [job.relative_path]
    assert run_primary_screening(protocol, [job], root, device="cpu") == 0
    assert requested_splits == ["train", "validation"]

    directory = root / job.relative_path
    run_config = json.loads((directory / "run_config.json").read_text())
    assert run_config["model_config"]["C"] == 0.01
    assert run_config["model_config"]["class_weight"] == "balanced"
    assert (directory / "best_model.joblib").is_file()
    assert (
        pd.read_parquet(directory / "validation_predictions.parquet")["Split"]
        .eq("validation")
        .all()
    )

    run_config["seed"] = 999
    (directory / "run_config.json").write_text(json.dumps(run_config), encoding="utf-8")
    assert screening_status(protocol, [job], root)["conflict"] == [job.relative_path]
    with pytest.raises(ValueError, match="Conflicting screening artifacts"):
        run_primary_screening(protocol, [job], root, device="cpu")
    assert requested_splits == ["train", "validation"]
