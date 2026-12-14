"""Score the offline test split using a complete, frozen validation manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retail_churn.data.model_inputs import ModelInputBatch, ModelInputs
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


def checkpoint_sha256(checkpoint: Path) -> str:
    """Identify the exact checkpoint bytes referenced in a frozen manifest."""
    with checkpoint.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_frozen_runs(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path
) -> list[FrozenRun]:
    """Verify complete slot coverage and the saved validation artifacts before test access."""
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    if not isinstance(lock, dict):
        raise TypeError("The frozen validation manifest must be a JSON object.")
    entries = lock.get("runs")
    if lock.get("primary_protocol") != protocol.fingerprint or not isinstance(entries, list):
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


def _predict_from_checkpoint(run: FrozenRun, batch: ModelInputBatch, device: str) -> np.ndarray:
    """Use the saved fitted estimator to return probabilities in the input row order."""
    if run.model == "logistic_regression":
        import joblib

        return joblib.load(run.checkpoint).predict_proba(batch.tabular)[:, 1]

    if run.model == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(n_jobs=1)
        model.load_model(run.checkpoint)
        return model.predict_proba(batch.tabular)[:, 1]

    import torch

    from retail_churn.models.sequence_models import build_sequence_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    model = build_sequence_model(
        run.model, input_size=batch.weekly.shape[-1], config=run.validation_config["model_config"]
    )
    model.load_state_dict(torch.load(run.checkpoint, weights_only=True, map_location="cpu"))
    model.to(target).eval()
    batch_size = run.validation_config["trainer_settings"]["batch_size"]
    with torch.inference_mode():
        probabilities = [
            model(torch.from_numpy(batch.weekly[start : start + batch_size]).to(target))
            .sigmoid()
            .cpu()
            .numpy()
            for start in range(0, len(batch.weekly), batch_size)
        ]
    return np.concatenate(probabilities)


def evaluate_frozen_primary(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path, *, device: str = "auto"
) -> Path:
    """Evaluate frozen fits on test rows, reusing deterministic Logistic predictions."""
    destination = output_root / "test"
    if destination.exists():
        raise FileExistsError(f"A primary test evaluation already exists at {destination}.")

    # 1. Resolve the complete frozen manifest before the input loader can select test rows.
    runs = read_frozen_runs(protocol, output_root, lock_file)
    inputs = ModelInputs(protocol.data_config)
    protocol.check_split_sizes(inputs)
    test_batches = {gap: inputs.select("test", gap) for gap in protocol.gaps}

    # 2. Score each physical fit once and map its metrics to the declared seed slots.
    evaluated = {}
    rows = []
    with stage_validation_run(destination) as staging:
        for run in runs:
            if run.checkpoint not in evaluated:
                batch = test_batches[run.gap]
                probabilities = _predict_from_checkpoint(run, batch, device)
                predictions = make_predictions(batch.metadata, probabilities)
                metrics = evaluate_predictions(predictions, run.threshold)
                relative = (
                    Path(run.model)
                    / f"gap_{run.gap}d"
                    / f"seed_{run.fitted_seed}"
                    / "test_predictions.parquet"
                )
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
        pd.DataFrame(rows).to_csv(staging / "test_metrics.csv", index=False)
    return destination
