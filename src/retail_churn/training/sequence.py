"""Fit sequence classifiers and restore the best validation AP checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from retail_churn.data.model_inputs import ModelInputBatch


@dataclass(frozen=True)
class SequenceTrainingSettings:
    """Hold the optimization budget and the shared early stopping rule."""

    batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int


@dataclass(frozen=True)
class SequenceFit:
    """Report the best epoch, its aligned validation scores, and the training history."""

    best_epoch: int
    validation_probabilities: np.ndarray
    history: list[dict[str, int | float]]


def fit_sequence_model(
    model: nn.Module,
    training: ModelInputBatch,
    validation: ModelInputBatch,
    *,
    settings: SequenceTrainingSettings,
    device: torch.device,
    seed: int,
) -> SequenceFit:
    """Train a logit-producing model, then restore the epoch with the highest validation AP."""
    if settings.max_epochs < 1 or settings.patience < 1:
        raise ValueError("Maximum epochs and early stopping patience must both be positive.")
    if np.unique(validation.labels).size != 2:
        raise ValueError("Early stopping on validation AP requires both label classes.")

    # 1. Shuffle only the training batches and keep validation rows in SampleID order.
    train_loader = _batch_loader(training, settings.batch_size, device, shuffle_seed=seed)
    validation_loader = _batch_loader(validation, settings.batch_size, device)
    model.to(device)
    objective = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    history = []
    best_ap = float("-inf")
    best_epoch = 0
    best_state = None

    # 2. Train each epoch on the natural class distribution, then score the validation set.
    for epoch in range(1, settings.max_epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, objective, device)
        validation_loss, probabilities = _validate_epoch(
            model, validation_loader, objective, device
        )
        if (
            not np.isfinite([train_loss, validation_loss]).all()
            or not np.isfinite(probabilities).all()
        ):
            raise FloatingPointError("Sequence training produced a non-finite loss or probability.")

        validation_ap = float(average_precision_score(validation.labels, probabilities))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_average_precision": validation_ap,
            }
        )
        # An AP tie keeps the earlier checkpoint and counts toward patience.
        if validation_ap > best_ap:
            best_ap = validation_ap
            best_epoch = epoch
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.state_dict().items()
            }
        if epoch - best_epoch >= settings.patience:
            break

    # 3. Restore the selected weights before producing probabilities for the saved run.
    assert best_state is not None
    model.load_state_dict(best_state)
    _, probabilities = _validate_epoch(model, validation_loader, objective, device)
    return SequenceFit(best_epoch, probabilities, history)


def _batch_loader(
    batch: ModelInputBatch,
    batch_size: int,
    device: torch.device,
    *,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Expose labeled sequences as mini-batches in a deterministic sample order."""
    dataset = TensorDataset(
        torch.from_numpy(batch.weekly), torch.from_numpy(batch.labels).to(torch.float32)
    )
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
        pin_memory=device.type == "cuda",
    )


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    objective: nn.Module,
    device: torch.device,
) -> float:
    """Update weights and return the sample-weighted mean training loss."""
    model.train()
    total_loss = torch.zeros((), device=device)
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(features), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(labels)
    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def _validate_epoch(
    model: nn.Module, loader: DataLoader, objective: nn.Module, device: torch.device
) -> tuple[float, np.ndarray]:
    """Calculate validation loss and probabilities in the original row order."""
    model.eval()
    total_loss = torch.zeros((), device=device)
    scores = []
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(features)
        total_loss += objective(logits, labels) * len(labels)
        scores.append(logits.sigmoid().cpu().numpy())
    return total_loss.item() / len(loader.dataset), np.concatenate(scores)
