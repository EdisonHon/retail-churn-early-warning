"""Encode local weekly activity with a temporal convolution and an LSTM."""

from __future__ import annotations

from torch import Tensor, nn

from retail_churn.models.recurrent import RecurrentClassifier


class CNNLSTMClassifier(nn.Module):
    """Apply a temporal convolution before the shared LSTM classifier."""

    def __init__(
        self,
        *,
        input_size: int,
        conv_channels: int,
        kernel_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        """Set the convolution width, LSTM capacity, and readout dropout."""
        super().__init__()
        self.convolution = nn.Conv1d(input_size, conv_channels, kernel_size, padding="same")
        self.activation = nn.ReLU()
        self.classifier = RecurrentClassifier(
            "lstm",
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, weekly: Tensor) -> Tensor:
        """Return a logit per sample while preserving every observed week through the convolution."""
        # Conv1d uses (batch, channels, weeks). The LSTM uses (batch, weeks, channels).
        encoded = self.activation(self.convolution(weekly.transpose(1, 2)))
        return self.classifier(encoded.transpose(1, 2))
