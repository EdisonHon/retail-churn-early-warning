"""Verify the fit matrices and the explicitly shared input gap coverage."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.training import label_horizon_validation
from retail_churn.training.primary_final_validation import locked_model_runs
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_selection import DEFAULT_SELECTION


@pytest.mark.parametrize(("gaps", "fit_count"), [((0, 30), 20), ((14,), 10)])
def test_horizon_protocols_fit_each_approved_gap_on_the_matched_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gaps: tuple[int, ...], fit_count: int
) -> None:
    primary = load_primary_protocol()
    selection = yaml.safe_load(DEFAULT_SELECTION.read_text(encoding="utf-8"))
    (tmp_path / "dataset_receipt.json").write_text("verified input artifact", encoding="utf-8")
    matched_splits = {
        "train": {"weeks": 41, "rows": 33359},
        "validation": {"weeks": 6, "rows": 3475},
        "test": {"weeks": 4, "rows": 3091},
    }
    receipt = {
        "artifact_sha256": {f"horizon_{h}d/data.yaml": f"config_{h}" for h in (30, 60, 90)},
        "splits_per_gap": {str(h): matched_splits for h in (30, 60, 90)},
    }
    monkeypatch.setattr(label_horizon_validation, "check_label_horizon_inputs", lambda *_: receipt)

    protocols = label_horizon_validation.label_horizon_protocols(
        primary, selection, tmp_path, gaps=gaps
    )
    assert tuple(protocols) == (30, 60, 90)
    assert (
        len({protocol.fingerprint for protocol in protocols.values()} | {primary.fingerprint}) == 4
    )

    for horizon, protocol in protocols.items():
        assert protocol.gaps == gaps
        assert protocol.input_gaps == primary.gaps
        assert protocol.splits == matched_splits
        assert protocol.data_config == tmp_path / f"horizon_{horizon}d/data.yaml"
        jobs = locked_model_runs(protocol)
        assert len(jobs) == fit_count
        assert {(job.model, job.gap, job.seed) for job in jobs} == {
            (model, gap, seed)
            for model in ("logistic_regression", "xgboost", "lstm", "attention_lstm")
            for gap in gaps
            for seed in ((4776,) if model == "logistic_regression" else (4776, 4777, 4778))
        }
        assert all(
            job.model_config == selection["models"][job.model]["model_config"] for job in jobs
        )

        inputs = Mock(spec=ModelInputs)
        inputs.target_week_counts.return_value = pd.Series(
            {split: counts["weeks"] for split, counts in matched_splits.items()}
        )
        inputs.split_counts.return_value = pd.DataFrame(
            {split: counts["rows"] for split, counts in matched_splits.items()}, index=primary.gaps
        )
        protocol.check_split_sizes(inputs)
        inputs.split_counts.return_value = inputs.split_counts.return_value.drop(index=7)
        with pytest.raises(ValueError, match="offline split and gaps"):
            protocol.check_split_sizes(inputs)
