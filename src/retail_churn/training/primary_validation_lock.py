"""Audit the final validation fits and freeze the exact checkpoints and cutoffs."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from retail_churn.data.model_inputs import ModelInputBatch, ModelInputs
from retail_churn.evaluation.checkpoint_predictions import (
    checkpoint_sha256,
    predict_from_checkpoint,
)
from retail_churn.evaluation.metrics import (
    PREDICTION_COLUMNS,
    evaluate_predictions,
    select_validation_threshold,
)
from retail_churn.evaluation.primary_test import read_frozen_runs
from retail_churn.training.primary_final_validation import (
    final_validation_runs,
    final_validation_status,
)
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import checkpoint_name, read_primary_validation

FROZEN_VALIDATION_FILENAME = "frozen_validation_runs.json"
logger = logging.getLogger(__name__)


def freeze_primary_validation(
    protocol: PrimaryProtocol,
    selection: dict[str, Any],
    output_root: Path,
    *,
    device: str = "auto",
) -> Path:
    """Verify every fitted checkpoint on validation and publish all reporting slots together."""
    jobs = final_validation_runs(protocol, selection)
    status = final_validation_status(protocol, jobs, output_root)
    if status["pending"] or status["conflict"]:
        raise ValueError(
            "Freezing requires all additional validation fits "
            f"({len(status['pending'])} pending, {len(status['conflict'])} conflicting)."
        )

    validation_paths = {
        (job.model, job.gap, job.seed): job.relative_path
        for job in protocol.screening_runs()
        if job.candidate == selection["models"][job.model]["candidate"]
    }
    validation_paths.update({(job.model, job.gap, job.seed): job.relative_path for job in jobs})
    model_configs = {name: winner["model_config"] for name, winner in selection["models"].items()}
    return freeze_validation_runs(
        protocol,
        output_root,
        validation_paths=validation_paths,
        model_configs=model_configs,
        device=device,
    )


def freeze_validation_runs(
    protocol: PrimaryProtocol,
    output_root: Path,
    *,
    validation_paths: dict[tuple[str, int, int], Path],
    model_configs: dict[str, dict[str, Any]],
    device: str = "auto",
) -> Path:
    """Replay the validation fits and freeze their reporting slots for held-out scoring."""
    # 1. Resolve all required physical fits before opening the validation data.
    expected_fits = {
        (model, gap, protocol.screening_seed if model == "logistic_regression" else seed)
        for model in protocol.model_candidates
        for gap in protocol.gaps
        for seed in protocol.seeds
    }
    if set(validation_paths) != expected_fits or set(model_configs) != set(
        protocol.model_candidates
    ):
        raise ValueError("Freezing requires an exact set of fitted validation runs.")
    inputs = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    protocol.check_split_sizes(inputs)
    validation = {gap: inputs.select("validation", gap) for gap in protocol.gaps}

    # 2. Replay each physical fit once, then use its exact cutoff in every referenced slot.
    checked: dict[Path, tuple[float, str]] = {}
    entries = []
    for model in protocol.model_candidates:
        for gap in protocol.gaps:
            for seed in protocol.seeds:
                fitted_seed = protocol.screening_seed if model == "logistic_regression" else seed
                relative = validation_paths[model, gap, fitted_seed]
                if relative not in checked:
                    logger.info("Verifying %s on validation", relative.as_posix())
                    checked[relative] = _verify_validation_fit(
                        protocol,
                        output_root,
                        relative,
                        validation[gap],
                        model=model,
                        gap=gap,
                        fitted_seed=fitted_seed,
                        model_config=model_configs[model],
                        device=device,
                    )
                threshold, checksum = checked[relative]
                entries.append(
                    {
                        "model": model,
                        "warning_gap_days": gap,
                        "seed": seed,
                        "validation_run": relative.as_posix(),
                        "threshold": threshold,
                        "checkpoint_sha256": checksum,
                    }
                )

    # 3. Use the held-out evaluator's manifest reader to check coverage before publishing.
    manifest = {"primary_protocol": protocol.fingerprint, "runs": entries}
    if protocol.weekly_variant != "standard":
        manifest["weekly_variant"] = protocol.weekly_variant
    lock_file = output_root / FROZEN_VALIDATION_FILENAME
    with TemporaryDirectory(prefix=".frozen-validation-", dir=output_root) as temporary_dir:
        staged = Path(temporary_dir) / lock_file.name
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        read_frozen_runs(protocol, output_root, staged)
        try:
            # Windows rename already fails when the destination exists.
            if os.name == "nt":
                staged.rename(lock_file)
            else:
                lock_file.hardlink_to(staged)
        except FileExistsError:
            if json.loads(lock_file.read_text(encoding="utf-8")) != manifest:
                raise FileExistsError(
                    f"A different frozen validation manifest exists at {lock_file}."
                ) from None
    return lock_file


def _verify_validation_fit(
    protocol: PrimaryProtocol,
    output_root: Path,
    relative: Path,
    batch: ModelInputBatch,
    *,
    model: str,
    gap: int,
    fitted_seed: int,
    model_config: dict[str, Any],
    device: str,
) -> tuple[float, str]:
    """Check validation sample alignment, fitted-model replay, metrics, and the stored cutoff."""
    directory = output_root / relative
    config, metrics = read_primary_validation(
        directory, protocol, model=model, gap=gap, fitted_seed=fitted_seed
    )
    if config["model_config"] != model_config:
        raise ValueError(f"The fit does not use the locked model settings at {directory}.")

    checkpoint = directory / checkpoint_name(model)
    if checkpoint.is_symlink() or not checkpoint.resolve().is_relative_to(output_root.resolve()):
        raise ValueError(f"Expected a local checkpoint in the primary output root at {checkpoint}.")
    predictions = pd.read_parquet(directory / "validation_predictions.parquet")
    metadata_columns = list(PREDICTION_COLUMNS[:-1])
    pd.testing.assert_frame_equal(
        predictions[metadata_columns],
        batch.metadata[metadata_columns],
        obj=f"validation metadata at {relative.as_posix()}",
    )

    cutoff = select_validation_threshold(predictions)
    scores = evaluate_predictions(predictions, cutoff)
    if metrics != {"threshold": cutoff, **scores}:
        raise ValueError(f"Saved validation metrics or cutoff do not match at {directory}.")

    replay = predict_from_checkpoint(model, checkpoint, config, batch, device=device)
    np.testing.assert_allclose(
        replay,
        predictions["Probability"],
        rtol=1e-6,
        atol=1e-7,
        err_msg=f"Checkpoint replay did not match saved validation scores at {relative.as_posix()}.",
    )
    return cutoff, checkpoint_sha256(checkpoint)
