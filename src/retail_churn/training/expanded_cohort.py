"""Define the four-model expanded-cohort experiment on the fixed offline split."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from retail_churn.data.expanded_cohort import DATA_CONFIG_FILENAME, read_expanded_dataset
from retail_churn.training.primary_final_validation import (
    FinalValidationRun,
    final_validation_status,
)
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_validation_lock import freeze_validation_runs
from retail_churn.utils.paths import PROJECT_ROOT

EXPANDED_MODELS = ("logistic_regression", "xgboost", "lstm", "attention_lstm")
DEFAULT_EXPANDED_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/expanded_cohort"


def expanded_cohort_protocol(
    primary: PrimaryProtocol, selection: dict[str, Any], inputs_root: Path
) -> PrimaryProtocol:
    """Combine the approved cohort split with the unchanged primary model choices."""
    if primary.weekly_variant != "standard" or selection["primary_protocol"] != primary.fingerprint:
        raise ValueError("The expanded cohort requires the standard primary configuration lock.")
    _, receipt = read_expanded_dataset(primary, inputs_root)
    counts = receipt["split_counts_per_gap"]
    if set(counts) != set(primary.splits) or any(
        counts[split]["weeks"] != expected["weeks"] or counts[split]["rows"] <= expected["rows"]
        for split, expected in primary.splits.items()
    ):
        raise ValueError("Expanded cohort must retain the primary weeks while adding rows.")
    return replace(
        primary,
        data_config=inputs_root / DATA_CONFIG_FILENAME,
        data_config_hash=receipt["data_config_sha256"],
        splits=counts,
        model_candidates={
            name: [selection["models"][name]["model_config"]] for name in EXPANDED_MODELS
        },
    )


def expanded_cohort_runs(protocol: PrimaryProtocol) -> list[FinalValidationRun]:
    """Plan one deterministic Logistic fit and three fits for each other model per gap."""
    return [
        FinalValidationRun(model, gap, seed, configs[0])
        for model, configs in protocol.model_candidates.items()
        for gap in protocol.gaps
        for seed in protocol.seeds
        if model != "logistic_regression" or seed == protocol.screening_seed
    ]


def freeze_expanded_validation(
    protocol: PrimaryProtocol, output_root: Path, *, device: str = "auto"
) -> Path:
    """Freeze the expanded checkpoints and cutoffs after replaying saved validation scores."""
    jobs = expanded_cohort_runs(protocol)
    status = final_validation_status(protocol, jobs, output_root)
    if status["pending"] or status["conflict"]:
        raise ValueError(
            "Freezing requires every expanded-cohort validation fit "
            f"({len(status['pending'])} pending, {len(status['conflict'])} conflicting)."
        )
    return freeze_validation_runs(
        protocol,
        output_root,
        validation_paths={(job.model, job.gap, job.seed): job.relative_path for job in jobs},
        model_configs={name: configs[0] for name, configs in protocol.model_candidates.items()},
        device=device,
    )
