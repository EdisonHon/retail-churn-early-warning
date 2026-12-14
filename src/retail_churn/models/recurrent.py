"""Classify weekly activity with a single-direction LSTM or GRU."""

from __future__ import annotations

from torch import Tensor, nn

RECURRENT_ENCODERS = {"lstm": nn.LSTM, "gru": nn.GRU}


class RecurrentClassifier(nn.Module):
    """Produce one inactivity logit per weekly sequence."""

    def __init__(
        self,
        encoder_name: str,
        *,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        """Configure the recurrent encoder and the shared binary readout."""
        super().__init__()
        if encoder_name not in RECURRENT_ENCODERS:
            raise ValueError(f"Unknown recurrent encoder: {encoder_name!r}.")

        self.encoder = RECURRENT_ENCODERS[encoder_name](
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, weekly: Tensor) -> Tensor:
        """Return logits of shape (batch,) for input of shape (batch, weeks, features)."""
        encoded, _ = self.encoder(weekly)
        # Every relative week is a time step, including weeks without purchases.
        return self.output(self.dropout(encoded[:, -1])).squeeze(-1)
