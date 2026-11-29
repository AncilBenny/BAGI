"""Synthetic diagnostics: rank and reconstructed LSTM gates."""
import pytest

pytest.importorskip("torchrl")


def test_feature_rank():
    import torch

    from bagi.experiments.gate_a_representation_probe import feature_metrics

    assert feature_metrics(torch.zeros(4, 3))["effective_rank"] == 0
    x = torch.tensor([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    metrics = feature_metrics(x)
    assert metrics["effective_rank"] == pytest.approx(2.)
    assert metrics["stable_rank"] == pytest.approx(2.)


def test_gate_trace():
    import torch

    from bagi.experiments.gate_a_representation_probe import gate_trace

    torch.manual_seed(7)
    lstm = torch.nn.LSTM(3, 4, batch_first=True)
    x = torch.randn(6, 3)
    h, g = gate_trace(lstm, x)
    assert h.shape == (6, 4)
    assert g.shape == (6, 4, 4)
    assert torch.allclose(h, lstm(x.unsqueeze(0))[0][0], atol=2e-5)
