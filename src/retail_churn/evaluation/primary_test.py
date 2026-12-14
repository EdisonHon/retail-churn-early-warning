"""Score the offline test split using a complete, frozen validation manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.evaluation.checkpoint_predictions import (
    checkpoint_sha256,
    predict_from_checkpoint,
)
from retail_churn.evaluation.metrics import evaluate_predictions, make_predictions
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import checkpoint_name, read_primary_validation
from retail_churn.training.validation_artifacts import stage_validation_run


@dataclass(frozen=True)
class FrozenRun:
    """Identify the validation fit and cutoff assigned to one test result slot."""

    model: str
    gap: int
    seed: int
    fitted_seed: int
    validation_config: dict[str, Any]
    threshold: float
    checkpoint: Path

    @property
    def test_prediction_path(self) -> Path:
        """Return the shared result file for this physical fit."""
        return (
            Path(self.model)
            / f"gap_{self.gap}d"
            / f"seed_{self.fitted_seed}"
            / "test_predictions.parquet"
        )


def read_frozen_runs(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path
) -> list[FrozenRun]:
    """Verify complete slot coverage and the saved validation artifacts before test access."""
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    if not isinstance(lock, dict):
        raise TypeError("The frozen validation manifest must be a JSON object.")
    entries = lock.get("runs")
    if (
        lock.get("primary_protocol") != protocol.fingerprint
        or lock.get("weekly_variant", "standard") != protocol.weekly_variant
        or not isinstance(entries, list)
    ):
        raise ValueError("The frozen validation manifest must match the primary protocol.")

    expected = {
        (model, gap, seed)
        for model in protocol.model_candidates
        for gap in protocol.gaps
        for seed in protocol.seeds
    }
    try:
        slots = [(entry["model"], entry["warning_gap_days"], entry["seed"]) for entry in entries]
        complete = len(slots) == len(expected) and set(slots) == expected
    except (KeyError, TypeError) as error:
        raise ValueError(
            "The frozen manifest contains invalid model, gap, or seed slots."
        ) from error
    if not complete:
        raise ValueError(
            "The frozen manifest must cover every model, gap, and seed slot exactly once."
        )

    # 1. Verify each physical fit once, then check each logical result slot against it.
    root = output_root.resolve()
    records: dict[Path, tuple[dict, dict, str]] = {}
    model_choices = {}
    fit_paths = {}
    runs = []
    for (model, gap, seed), entry in zip(slots, entries, strict=True):
        relative_path = Path(entry["validation_run"])
        validation_run = (root / relative_path).resolve()
        if relative_path.is_absolute() or not validation_run.is_relative_to(root):
            raise ValueError("Frozen validation paths must be relative to the primary output root.")

        fitted_seed = protocol.screening_seed if model == "logistic_regression" else seed
        fit_key = (model, gap, fitted_seed)
        if fit_paths.setdefault(fit_key, validation_run) != validation_run:
            raise ValueError(f"Frozen slots refer to different directories for fit {fit_key}.")

        checkpoint = validation_run / checkpoint_name(model)
        if checkpoint.is_symlink():
            raise ValueError(
                "Frozen checkpoints must be local files in the validation run directory."
            )
        if validation_run not in records:
            config, metrics = read_primary_validation(
                validation_run, protocol, model=model, gap=gap, fitted_seed=fitted_seed
            )
            records[validation_run] = (config, metrics, checkpoint_sha256(checkpoint))
        config, metrics, checksum = records[validation_run]
        if (config["model"], config["warning_gap_days"], config["seed"]) != fit_key:
            raise ValueError(
                f"Saved validation fit does not match frozen slot {(model, gap, seed)}."
            )
        if model_choices.setdefault(model, config["model_config"]) != config["model_config"]:
            raise ValueError(f"Frozen validation runs use different hyperparameters for {model}.")
        threshold = entry.get("threshold")
        if not isinstance(threshold, (float, int)) or threshold != metrics["threshold"]:
            raise ValueError(
                f"Frozen cutoff does not match saved validation for slot {(model, gap, seed)}."
            )
        if entry.get("checkpoint_sha256") != checksum:
            raise ValueError(f"Frozen checkpoint checksum does not match {checkpoint}.")

        runs.append(FrozenRun(model, gap, seed, fitted_seed, config, float(threshold), checkpoint))

    return runs


def evaluate_frozen_primary(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path, *, device: str = "auto"
) -> Path:
    """Evaluate frozen fits on test rows, reusing deterministic Logistic predictions."""
    destination = output_root / "test"
    if destination.exists():
        raise FileExistsError(f"A primary test evaluation already exists at {destination}.")

    # 1. Resolve the complete frozen manifest before the input loader can select test rows.
    lock_checksum = checkpoint_sha256(lock_file)
    runs = read_frozen_runs(protocol, output_root, lock_file)
    inputs = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    protocol.check_split_sizes(inputs)
    test_batches = {gap: inputs.select("test", gap) for gap in protocol.gaps}

    # 2. Score each physical fit once and map its metrics to the declared seed slots.
    evaluated = {}
    rows = []
    with stage_validation_run(destination) as staging:
        for run in runs:
            if run.checkpoint not in evaluated:
                batch = test_batches[run.gap]
                probabilities = predict_from_checkpoint(
                    run.model, run.checkpoint, run.validation_config, batch, device=device
                )
                predictions = make_predictions(batch.metadata, probabilities)
                metrics = evaluate_predictions(predictions, run.threshold)
                relative = run.test_prediction_path
                path = staging / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                predictions.to_parquet(path, index=False)
                evaluated[run.checkpoint] = metrics, relative.as_posix()

            metrics, prediction_file = evaluated[run.checkpoint]
            rows.append(
                {
                    "model": run.model,
                    "warning_gap_days": run.gap,
                    "seed": run.seed,
                    "fitted_seed": run.fitted_seed,
                    "threshold": run.threshold,
                    "prediction_file": prediction_file,
                    **metrics,
                }
            )
        if checkpoint_sha256(lock_file) != lock_checksum:
            raise ValueError("The frozen validation manifest changed during test evaluation.")
        pd.DataFrame(rows).to_csv(staging / "test_metrics.csv", index=False)
        receipt = {
            "primary_protocol": protocol.fingerprint,
            "frozen_validation_sha256": lock_checksum,
            "sequence_device": device,
            "weekly_variant": protocol.weekly_variant,
            "result_slots": len(rows),
            "physical_prediction_files": len(evaluated),
            "test_rows_per_gap": protocol.splits["test"]["rows"],
        }
        (staging / "test_run.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return destination
