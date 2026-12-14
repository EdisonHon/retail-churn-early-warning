"""Run and resume candidate fits using training and validation data only."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.training.primary_protocol import PrimaryProtocol, ScreeningRun
from retail_churn.training.tabular_baseline import BASELINE_MODELS, run_baseline_validation

logger = logging.getLogger(__name__)


def checkpoint_name(model: str) -> str:
    """Return the fitted-model artifact name for a primary validation run."""
    if model == "logistic_regression":
        return "best_model.joblib"
    if model == "xgboost":
        return "best_model.ubj"
    return "best_model.pt"


def read_primary_validation(
    directory: Path,
    protocol: PrimaryProtocol,
    *,
    model: str,
    gap: int,
    fitted_seed: int,
) -> tuple[dict[str, Any], dict[str, float | None]]:
    """Verify that a published validation run belongs to the approved protocol."""
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "validation_metrics.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        raise TypeError(f"Invalid validation artifact format at {directory}.")
    expected = {
        "model": model,
        "warning_gap_days": gap,
        "seed": fitted_seed,
        "primary_protocol": protocol.fingerprint,
        "training_rows": protocol.splits["train"]["rows"],
        "validation_rows": protocol.splits["validation"]["rows"],
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run metadata does not match the primary protocol at {directory}.")
    if config.get("model_config") not in protocol.model_candidates[model]:
        raise ValueError(f"Model configuration is outside the approved grid at {directory}.")
    if model not in BASELINE_MODELS:
        settings = protocol.sequence_training | {
            key: config["model_config"][key] for key in ("batch_size", "learning_rate")
        }
        if config.get("trainer_settings") != settings:
            raise ValueError(f"Training settings do not match the primary protocol at {directory}.")
    for metric in ("threshold", "average_precision"):
        if not isinstance(metrics.get(metric), (int, float)) or not 0 <= metrics[metric] <= 1:
            raise ValueError(f"Missing or invalid validation {metric} at {directory}.")
    required = [checkpoint_name(model), "validation_predictions.parquet"]
    if model not in BASELINE_MODELS:
        required.append("epoch_history.csv")
    for name in required:
        if (directory / name).stat().st_size == 0:
            raise ValueError(f"Empty validation artifact {directory / name}.")
    return config, metrics


def screening_status(
    protocol: PrimaryProtocol, jobs: list[ScreeningRun], output_root: Path
) -> dict[str, list[Path]]:
    """Classify completed, pending, and inconsistent run directories without writing files."""
    status: dict[str, list[Path]] = {"complete": [], "pending": [], "conflict": []}
    for job in jobs:
        directory = output_root / job.relative_path
        if not directory.exists():
            status["pending"].append(job.relative_path)
            continue
        try:
            config, _ = read_primary_validation(
                directory, protocol, model=job.model, gap=job.gap, fitted_seed=job.seed
            )
            if config["model_config"] != job.model_config:
                raise ValueError("The stored model configuration does not match the candidate.")
        except (OSError, TypeError, ValueError):
            status["conflict"].append(job.relative_path)
        else:
            status["complete"].append(job.relative_path)
    return status


def run_primary_screening(
    protocol: PrimaryProtocol,
    jobs: list[ScreeningRun],
    output_root: Path,
    *,
    device: str = "auto",
) -> int:
    """Fit pending candidates and keep complete validation runs available for reuse."""
    status = screening_status(protocol, jobs, output_root)
    if status["conflict"]:
        paths = ", ".join(path.as_posix() for path in status["conflict"])
        raise ValueError(f"Conflicting screening artifacts require review: {paths}.")

    pending = set(status["pending"])
    if not pending:
        return 0

    inputs = ModelInputs(protocol.data_config)
    protocol.check_split_sizes(inputs)
    fingerprint = protocol.fingerprint
    for job in jobs:
        if job.relative_path not in pending:
            continue
        logger.info("Fitting %s", job.relative_path.as_posix())
        arguments = {
            "data_config_path": protocol.data_config,
            "seed": job.seed,
            "output_root": output_root / job.output_root,
            "model_config": job.model_config,
            "inputs": inputs,
            "primary_protocol": fingerprint,
        }
        if job.model in BASELINE_MODELS:
            run_baseline_validation(job.model, job.gap, **arguments)
        else:
            from retail_churn.training.recurrent_validation import run_recurrent_validation

            run_recurrent_validation(
                job.model,
                job.gap,
                device=device,
                sequence_training=protocol.sequence_training,
                **arguments,
            )
    return len(pending)
