"""Prepare paired sequence fits for the no-clipping sensitivity experiment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retail_churn.data.model_inputs import ACTIVE_SPLITS, ModelInputs
from retail_churn.training.primary_final_validation import (
    FinalValidationRun,
    final_validation_status,
)
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_validation_lock import freeze_validation_runs
from retail_churn.training.tabular_baseline import BASELINE_MODELS
from retail_churn.utils.paths import PROJECT_ROOT

NO_CLIPPING = "no_clipping"
DEFAULT_NO_CLIPPING_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/no_clipping"


def no_clipping_protocol(primary: PrimaryProtocol, selection: dict[str, Any]) -> PrimaryProtocol:
    """Keep the reporting design and lock the no-clipping arm to the selected sequence models."""
    if primary.weekly_variant != "standard" or selection["primary_protocol"] != primary.fingerprint:
        raise ValueError("The no-clipping arm requires the standard primary configuration lock.")
    configurations = {
        name: [winner["model_config"]]
        for name, winner in selection["models"].items()
        if name not in BASELINE_MODELS
    }
    return replace(primary, model_candidates=configurations, weekly_variant=NO_CLIPPING)


def no_clipping_runs(protocol: PrimaryProtocol) -> list[FinalValidationRun]:
    """Fit each selected sequence model at every gap and reporting seed."""
    return [
        FinalValidationRun(model, gap, seed, configs[0])
        for model, configs in protocol.model_candidates.items()
        for gap in protocol.gaps
        for seed in protocol.seeds
    ]


def check_no_clipping_inputs(protocol: PrimaryProtocol) -> None:
    """Check ordered sample keys, labels, and feature shape across the two input variants."""
    standard = ModelInputs(protocol.data_config, weekly_variant="standard")
    no_clipping = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    protocol.check_split_sizes(standard)
    protocol.check_split_sizes(no_clipping)

    different = False
    for split in ACTIVE_SPLITS:
        for gap in protocol.gaps:
            left = standard.select(split, gap)
            right = no_clipping.select(split, gap)
            pd.testing.assert_frame_equal(left.metadata, right.metadata)
            pd.testing.assert_frame_equal(left.tabular, right.tabular)
            np.testing.assert_array_equal(left.labels, right.labels)
            if left.weekly.shape != right.weekly.shape:
                raise ValueError(f"Weekly shapes do not match for {split} at gap {gap}.")
            if not different and not np.array_equal(left.weekly, right.weekly):
                different = True
    if not different:
        raise ValueError("Expected the no-clipping arm to have different weekly values.")


def freeze_no_clipping_validation(
    protocol: PrimaryProtocol, output_root: Path, *, device: str = "auto"
) -> Path:
    """Freeze all no-clipping checkpoints and cutoffs after replaying validation."""
    jobs = no_clipping_runs(protocol)
    status = final_validation_status(protocol, jobs, output_root)
    if status["pending"] or status["conflict"]:
        raise ValueError(
            "Freezing requires every no-clipping validation fit "
            f"({len(status['pending'])} pending, {len(status['conflict'])} conflicting)."
        )
    return freeze_validation_runs(
        protocol,
        output_root,
        validation_paths={(job.model, job.gap, job.seed): job.relative_path for job in jobs},
        model_configs={name: configs[0] for name, configs in protocol.model_candidates.items()},
        device=device,
    )
