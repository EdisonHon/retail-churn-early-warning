"""Replay saved models on an aligned batch without fitting estimators."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from retail_churn.data.model_inputs import ModelInputBatch

if TYPE_CHECKING:
    from torch import nn


def checkpoint_sha256(checkpoint: Path) -> str:
    """Identify the exact checkpoint bytes referenced in a frozen manifest."""
    with checkpoint.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_sequence_checkpoint(
    model_name: str,
    checkpoint: Path,
    config: dict[str, Any],
    *,
    input_size: int,
    device: str = "auto",
) -> nn.Module:
    """Restore the fitted sequence model and set evaluation mode on the requested device."""
    import torch

    from retail_churn.models.sequence_models import build_sequence_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    model = build_sequence_model(model_name, input_size=input_size, config=config["model_config"])
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model.to(target).eval()


def predict_from_checkpoint(
    model_name: str,
    checkpoint: Path,
    config: dict[str, Any],
    batch: ModelInputBatch,
    *,
    device: str = "auto",
) -> np.ndarray:
    """Use the saved fitted estimator to return probabilities in the input row order."""
    if model_name == "logistic_regression":
        import joblib

        return joblib.load(checkpoint).predict_proba(batch.tabular)[:, 1]

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(n_jobs=1)
        model.load_model(checkpoint)
        return model.predict_proba(batch.tabular)[:, 1]

    import torch

    model = load_sequence_checkpoint(
        model_name, checkpoint, config, input_size=batch.weekly.shape[-1], device=device
    )
    target = next(model.parameters()).device
    batch_size = config["trainer_settings"]["batch_size"]
    with torch.inference_mode():
        probabilities = [
            model(torch.from_numpy(batch.weekly[start : start + batch_size]).to(target))
            .sigmoid()
            .cpu()
            .numpy()
            for start in range(0, len(batch.weekly), batch_size)
        ]
    return np.concatenate(probabilities)
