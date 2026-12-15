"""Pool weekly LSTM hidden states with additive temporal attention."""

from __future__ import annotations

from torch import Tensor, nn


class AttentionLSTMClassifier(nn.Module):
    """Produce one inactivity logit from a learned weighting of weekly hidden states."""

    def __init__(
        self,
        *,
        input_size: int,
        hidden_size: int,
        attention_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        """Set the LSTM capacity, additive attention scorer, and binary readout."""
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1, bias=False),
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, weekly: Tensor) -> Tensor:
        """Return one logit per sample for the shared sequence trainer."""
        logits, _ = self.forward_with_attention(weekly)
        return logits

    def forward_with_attention(self, weekly: Tensor) -> tuple[Tensor, Tensor]:
        """Return logits and normalized per-week weights of shape (batch, weeks)."""
        states, scores = self.encode_for_attention(weekly)
        return self.attention_readout(states, scores)

    def encode_for_attention(self, weekly: Tensor) -> tuple[Tensor, Tensor]:
        """Return the recurrent states and their unnormalized attention scores."""
        states, _ = self.encoder(weekly)
        return states, self.attention(states)

    def attention_readout(self, states: Tensor, scores: Tensor) -> tuple[Tensor, Tensor]:
        """Pool the states with normalized scores and classify the weighted context."""
        # Normalize across all real time steps, including weeks without purchases.
        weights = scores.softmax(dim=1)
        context = (states * weights).sum(dim=1)
        logits = self.output(self.dropout(context)).squeeze(-1)
        return logits, weights.squeeze(-1)
