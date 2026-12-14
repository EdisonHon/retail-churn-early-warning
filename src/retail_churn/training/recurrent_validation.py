"""Run one recurrent model through the shared sequence trainer and validation writers."""

from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
import yaml

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.evaluation.metrics import (
    evaluate_predictions,
    make_predictions,
    select_validation_threshold,
)
from retail_churn.features.weekly import FEATURE_NAMES
from retail_churn.models.sequence_models import SEQUENCE_MODELS, build_sequence_model
from retail_churn.training.sequence import SequenceTrainingSettings, fit_sequence_model
from retail_churn.training.validation_artifacts import (
    stage_validation_run,
    write_validation_artifacts,
)
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/experiments/sequence_validation"


def run_recurrent_validation(
    model_name: str,
    warning_gap_days: int,
    *,
    data_config_path: Path | None = None,
    seed: int | None = None,
    device: str = "auto",
    max_epochs: int | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    model_config: dict | None = None,
    sequence_training: dict | None = None,
    inputs: ModelInputs | None = None,
    primary_protocol: str | None = None,
) -> Path:
    """Fit one recurrent model and save the selected weights and validation artifacts."""
    if model_name not in SEQUENCE_MODELS:
        raise ValueError(f"Unknown sequence model: {model_name!r}.")

    config_root = PROJECT_ROOT / "configs"
    data_config_path = data_config_path or config_root / "data.yaml"
    experiment = yaml.safe_load((config_root / "experiment.yaml").read_text(encoding="utf-8"))
    config_path = config_root / "models" / f"{model_name}.yaml"
    if model_config is None:
        model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(experiment["seed"]) if seed is None else seed
    shared = experiment["sequence_training"] if sequence_training is None else sequence_training
    settings = SequenceTrainingSettings(
        batch_size=model_config["batch_size"],
        learning_rate=model_config["learning_rate"],
        weight_decay=shared["weight_decay"],
        max_epochs=shared["max_epochs"] if max_epochs is None else max_epochs,
        patience=shared["patience"],
    )
    if max_epochs is not None:
        output_root = output_root / f"epoch_limit_{max_epochs}"
    destination = output_root / model_name / f"gap_{warning_gap_days}d" / f"seed_{seed}"
    if destination.exists():
        raise FileExistsError(f"A sequence validation run already exists at {destination}.")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    training_device = torch.device(device)
    if training_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")

    # 1. Load paired inputs and initialize the model and training order with the run seed.
    if inputs is None:
        inputs = ModelInputs(data_config_path)
    training = inputs.select("train", warning_gap_days)
    validation = inputs.select("validation", warning_gap_days)
    torch.manual_seed(seed)
    model = build_sequence_model(
        model_name, input_size=training.weekly.shape[-1], config=model_config
    )

    # 2. Restore the best validation checkpoint before scoring and choosing the cutoff.
    fit = fit_sequence_model(
        model, training, validation, settings=settings, device=training_device, seed=seed
    )
    predictions = make_predictions(validation.metadata, fit.validation_probabilities)
    threshold = select_validation_threshold(predictions)
    metrics = evaluate_predictions(predictions, threshold)

    # 3. Save the selected weights and the aligned validation artifacts as one run.
    run_config = {
        "model": model_name,
        "warning_gap_days": warning_gap_days,
        "seed": seed,
        "data_config": data_config_path.as_posix(),
        "model_config": model_config,
        "trainer_settings": asdict(settings),
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "feature_names": list(FEATURE_NAMES),
        "weekly_input_shape": list(training.weekly.shape[1:]),
        "weekly_variant": inputs.weekly_variant,
        "training_rows": len(training.labels),
        "validation_rows": len(validation.labels),
        "epochs_completed": len(fit.history),
        "best_epoch": fit.best_epoch,
        "device": str(training_device),
        "library_versions": {"torch": version("torch"), "scikit-learn": version("scikit-learn")},
    }
    if primary_protocol is not None:
        run_config["primary_protocol"] = primary_protocol
    with stage_validation_run(destination) as staging:
        write_validation_artifacts(
            staging,
            predictions=predictions,
            threshold=threshold,
            metrics=metrics,
            run_config=run_config,
        )
        pd.DataFrame(fit.history).to_csv(staging / "epoch_history.csv", index=False)
        torch.save(model.cpu().state_dict(), staging / "best_model.pt")
    return destination
