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

def test_parameter_drift_reports_absolute_and_zero_denominator():
    import torch

    from bagi.experiments.gate_a_representation_probe import parameter_drift

    result = parameter_drift(
        {"zero": torch.zeros(2), "weight": torch.tensor([3., 4.])},
        {"zero": torch.tensor([1., 0.]), "weight": torch.tensor([0., 4.])},
    )
    assert result["absolute_l2"] == pytest.approx(10 ** .5)
    assert result["relative_to_online_l2"] == pytest.approx((10 ** .5) / 5)
    assert result["tensors"][0]["relative_to_online_l2"] is None


def test_parameter_drift_rejects_mismatched_state():
    import torch

    from bagi.experiments.gate_a_representation_probe import parameter_drift

    with pytest.raises((AssertionError, RuntimeError, ValueError)):
        parameter_drift({"a": torch.ones(1)}, {"b": torch.ones(1)})



def test_adam_moment_metrics_marks_uninitialized_state_unavailable():
    import torch

    from bagi.experiments.gate_a_representation_probe import adam_moment_metrics

    metrics = adam_moment_metrics({}, {"betas": (0.9, 0.999), "eps": 1e-8},
                                  torch.ones(3))
    assert metrics == {
        "adam_state_initialized": False,
        "adam_step": None,
        "sqrt_vhat_quantiles": None,
        "abs_mhat_quantiles": None,
        "scaled_gradient_quantiles": None,
    }


def test_adam_moment_metrics_rejects_partial_state():
    import torch

    from bagi.experiments.gate_a_representation_probe import adam_moment_metrics

    with pytest.raises(AssertionError, match="Incomplete Adam state"):
        adam_moment_metrics({"step": 1}, {"betas": (0.9, 0.999), "eps": 1e-8},
                            torch.ones(3))


def test_optimizer_state_readonly_does_not_insert_uninitialized_parameter():
    from collections import defaultdict

    from bagi.experiments.gate_a_representation_probe import optimizer_state_readonly

    class Model:
        optimizer = type("Optimizer", (), {"state": defaultdict(dict)})()

    parameter = object()
    assert optimizer_state_readonly(Model(), parameter) == {}
    assert parameter not in Model.optimizer.state
