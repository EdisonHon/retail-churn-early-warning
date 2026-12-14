"""Build any of the four sequence models from a checked-in configuration."""

from __future__ import annotations

from typing import Any

from torch import nn

from retail_churn.models.attention_lstm import AttentionLSTMClassifier
from retail_churn.models.cnn_lstm import CNNLSTMClassifier
from retail_churn.models.recurrent import RECURRENT_ENCODERS, RecurrentClassifier

SEQUENCE_MODELS = (*RECURRENT_ENCODERS, "cnn_lstm", "attention_lstm")


def build_sequence_model(model_name: str, *, input_size: int, config: dict[str, Any]) -> nn.Module:
    """Construct a logit-producing model for the common weekly input and trainer."""
    if model_name not in SEQUENCE_MODELS:
        raise ValueError(f"Unknown sequence model: {model_name!r}.")

    recurrent_settings = {
        "input_size": input_size,
        "hidden_size": config["hidden_size"],
        "num_layers": config["num_layers"],
        "dropout": config["dropout"],
    }
    if model_name == "cnn_lstm":
        return CNNLSTMClassifier(
            conv_channels=config["conv_channels"],
            kernel_size=config["kernel_size"],
            **recurrent_settings,
        )
    if model_name == "attention_lstm":
        return AttentionLSTMClassifier(
            attention_size=config["attention_size"],
            **recurrent_settings,
        )
    return RecurrentClassifier(model_name, **recurrent_settings)
