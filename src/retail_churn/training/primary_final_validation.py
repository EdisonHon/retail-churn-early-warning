"""Fit the remaining reporting seeds using the locked validation selections."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import fit_primary_validation_run, validation_run_state
from retail_churn.training.primary_selection import select_primary_configurations

logger = logging.getLogger(__name__)
FINAL_VALIDATION_DIRECTORY = Path("final_validation")


@dataclass(frozen=True)
class FinalValidationRun:
    """Describe one additional seed fit for a locked model and warning gap."""

    model: str
    gap: int
    seed: int
    model_config: dict[str, Any]

    @property
    def relative_path(self) -> Path:
        """Return this run's directory relative to the primary experiment root."""
        return FINAL_VALIDATION_DIRECTORY / self.model / f"gap_{self.gap}d" / f"seed_{self.seed}"


def read_locked_selection(
    protocol: PrimaryProtocol, output_root: Path, selection_file: Path
) -> dict[str, Any]:
    """Require the recorded first lock to match the complete validation screening."""
    selection = yaml.safe_load(selection_file.read_text(encoding="utf-8"))
    if selection != select_primary_configurations(protocol, output_root):
        raise ValueError("The primary configuration lock does not match the verified screening.")
    return selection


def final_validation_runs(
    protocol: PrimaryProtocol, selection: dict[str, Any]
) -> list[FinalValidationRun]:
    """List new fits, leaving the screening seed and deterministic model available for reuse."""
    return [
        FinalValidationRun(model, gap, seed, winner["model_config"])
        for model, winner in selection["models"].items()
        if model != "logistic_regression"
        for gap in protocol.gaps
        for seed in protocol.seeds
        if seed != protocol.screening_seed
    ]


def locked_model_runs(protocol: PrimaryProtocol) -> list[FinalValidationRun]:
    """Plan a fresh fit for each fixed model setting, reusing deterministic Logistic fits."""
    return [
        FinalValidationRun(model, gap, seed, configs[0])
        for model, configs in protocol.model_candidates.items()
        for gap in protocol.gaps
        for seed in protocol.seeds
        if model != "logistic_regression" or seed == protocol.screening_seed
    ]


def final_validation_status(
    protocol: PrimaryProtocol, jobs: list[FinalValidationRun], output_root: Path
) -> dict[str, list[Path]]:
    """List complete, pending, and conflicting additional fits."""
    status: dict[str, list[Path]] = {"complete": [], "pending": [], "conflict": []}
    for job in jobs:
        state = validation_run_state(
            output_root / job.relative_path,
            protocol,
            model=job.model,
            gap=job.gap,
            seed=job.seed,
            model_config=job.model_config,
        )
        status[state].append(job.relative_path)
    return status


def run_final_validation(
    protocol: PrimaryProtocol,
    jobs: list[FinalValidationRun],
    output_root: Path,
    *,
    device: str = "auto",
) -> int:
    """Fit pending reporting seeds and preserve the complete matching fits."""
    status = final_validation_status(protocol, jobs, output_root)
    if status["conflict"]:
        paths = ", ".join(path.as_posix() for path in status["conflict"])
        raise ValueError(f"Conflicting final validation artifacts require review: {paths}.")

    pending = set(status["pending"])
    if not pending:
        return 0

    inputs = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    protocol.check_split_sizes(inputs)
    for job in jobs:
        if job.relative_path not in pending:
            continue
        logger.info("Fitting %s", job.relative_path.as_posix())
        fit_primary_validation_run(
            protocol,
            inputs,
            model=job.model,
            gap=job.gap,
            seed=job.seed,
            model_config=job.model_config,
            output_root=output_root / FINAL_VALIDATION_DIRECTORY,
            device=device,
        )
    return len(pending)
