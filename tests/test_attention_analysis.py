"""Verify that the readout probe removes one state and renormalizes the others."""

import pytest


def test_readout_removes_the_highest_and_lowest_states_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from retail_churn.evaluation.attention_analysis import attention_with_state_removals
    from retail_churn.models.attention_lstm import AttentionLSTMClassifier

    model = AttentionLSTMClassifier(
        input_size=1, hidden_size=1, attention_size=1, num_layers=1, dropout=0.2
    ).eval()
    states = torch.tensor([[[1.0], [2.0], [5.0]], [[1.0], [2.0], [5.0]]])
    scores = torch.tensor([[[0.2], [0.3], [0.5]], [[1 / 3], [1 / 3], [1 / 3]]]).log()
    monkeypatch.setattr(model, "encode_for_attention", lambda _weekly: (states, scores))
    with torch.inference_mode():
        model.output.weight.fill_(1)
        model.output.bias.zero_()
        logits, weights, removed = attention_with_state_removals(model, states)

    torch.testing.assert_close(logits, torch.tensor([3.3, 8 / 3]))
    torch.testing.assert_close(weights, scores.exp().squeeze(-1))
    # With equal weights, remove the earliest state for the high case and the latest for the low case.
    torch.testing.assert_close(removed, torch.tensor([[1.6, 3.875], [3.5, 1.5]]))
