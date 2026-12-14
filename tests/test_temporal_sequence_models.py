"""Verify the temporal convolution and the hidden-state attention readout."""

import pytest


def test_cnn_lstm_preserves_the_sequence_and_convolves_over_adjacent_weeks() -> None:
    torch = pytest.importorskip("torch")
    from retail_churn.models.cnn_lstm import CNNLSTMClassifier

    model = CNNLSTMClassifier(
        input_size=8, conv_channels=4, kernel_size=3, hidden_size=8, num_layers=1, dropout=0.2
    ).eval()
    weekly = torch.zeros((1, 13, 8))
    weekly[0, 6, 0] = 1
    lstm_inputs = []

    def capture_inputs(_module, inputs) -> None:
        """Record the transformed weekly sequence supplied to the LSTM."""
        lstm_inputs.append(inputs[0])

    handle = model.classifier.register_forward_pre_hook(capture_inputs)
    try:
        with torch.no_grad():
            model.convolution.weight.zero_()
            model.convolution.weight[0, 0].fill_(1)
            model.convolution.bias.zero_()
            logits = model(weekly)
    finally:
        handle.remove()

    expected = torch.zeros((1, 13, 4))
    expected[0, 5:8, 0] = 1
    torch.testing.assert_close(lstm_inputs[0], expected)
    assert logits.shape == (1,)
    assert torch.isfinite(logits).all()


def test_attention_lstm_normalizes_over_all_weeks_and_pools_hidden_states() -> None:
    torch = pytest.importorskip("torch")
    from retail_churn.models.attention_lstm import AttentionLSTMClassifier

    model = AttentionLSTMClassifier(
        input_size=8, hidden_size=8, attention_size=4, num_layers=1, dropout=0.2
    ).eval()
    weekly = torch.ones((2, 13, 8))
    weekly[:, 5:9] = 0

    with torch.no_grad():
        for parameter in model.attention.parameters():
            parameter.zero_()
        logits, weights = model.forward_with_attention(weekly)
        states, _ = model.encoder(weekly)
        expected = model.output(states.mean(dim=1)).squeeze(-1)
        trainer_logits = model(weekly)

    assert weights.shape == (2, 13)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(weights, torch.full((2, 13), 1 / 13))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(trainer_logits, logits)
