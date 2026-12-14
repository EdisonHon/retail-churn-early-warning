"""Regression coverage for validation order, early stopping, and checkpoint restoration."""

import numpy as np
import pandas as pd
import pytest

from retail_churn.data.model_inputs import ModelInputBatch


def sequence_batch(values: list[float], labels: list[int]) -> ModelInputBatch:
    """Place one value per row in the last week of a fixed-length sequence."""
    weekly = np.zeros((len(values), 13, 8), dtype=np.float32)
    weekly[:, -1, 0] = values
    return ModelInputBatch(pd.DataFrame(), pd.DataFrame(), weekly, np.array(labels, dtype=np.int8))


def test_trainer_restores_first_best_epoch_and_preserves_validation_order() -> None:
    torch = pytest.importorskip("torch")
    from retail_churn.training.sequence import SequenceTrainingSettings, fit_sequence_model

    class BiasClassifier(torch.nn.Module):
        """Learn a bias so optimization changes probabilities without changing their rank."""

        def __init__(self) -> None:
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(()))

        def forward(self, weekly: torch.Tensor) -> torch.Tensor:
            """Return one ordered logit per sequence."""
            return weekly[:, -1, 0] + self.bias

    training = sequence_batch([0.9, 0.7, 0.5, -0.4], [0, 0, 0, 1])
    validation = sequence_batch([-0.5, 0.7, -0.9, 0.4], [0, 1, 0, 1])
    settings = {"batch_size": 2, "learning_rate": 0.05, "weight_decay": 0.0, "patience": 2}
    cpu = torch.device("cpu")

    model = BiasClassifier()
    fit = fit_sequence_model(
        model,
        training,
        validation,
        settings=SequenceTrainingSettings(max_epochs=6, **settings),
        device=cpu,
        seed=4776,
    )
    first_epoch = BiasClassifier()
    first = fit_sequence_model(
        first_epoch,
        training,
        validation,
        settings=SequenceTrainingSettings(max_epochs=1, **settings),
        device=cpu,
        seed=4776,
    )

    assert fit.best_epoch == 1
    assert len(fit.history) == 3
    assert [row["validation_average_precision"] for row in fit.history] == [1.0, 1.0, 1.0]
    assert model.bias.item() != 0.0
    torch.testing.assert_close(model.bias, first_epoch.bias)
    np.testing.assert_allclose(fit.validation_probabilities, first.validation_probabilities)
    assert np.argsort(fit.validation_probabilities).tolist() == [2, 0, 3, 1]
