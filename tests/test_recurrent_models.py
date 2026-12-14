"""Check the shared recurrent readout for both model types."""

import pytest


@pytest.mark.parametrize("encoder_name", ["lstm", "gru"])
def test_recurrent_model_returns_one_logit_and_handles_empty_activity_weeks(
    encoder_name: str,
) -> None:
    torch = pytest.importorskip("torch")
    from retail_churn.models.recurrent import RecurrentClassifier

    model = RecurrentClassifier(
        encoder_name, input_size=8, hidden_size=8, num_layers=1, dropout=0.2
    ).eval()
    weekly = torch.ones((3, 13, 8))
    weekly[:, 5:9, :] = 0

    with torch.no_grad():
        logits = model(weekly)
        single_logit = model(weekly[:1])
        states, _ = model.encoder(weekly)
        expected = model.output(states[:, -1]).squeeze(-1)

    assert logits.shape == (3,)
    assert single_logit.shape == (1,)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(logits[:1], single_logit)
