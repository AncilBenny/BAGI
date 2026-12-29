"""Synthetic tests for the crossed recurrent feature/head factorial."""
import pytest

torch = pytest.importorskip("torch")

from bagi.experiments.gate_a_crossed_head_feature import (
    crossed_head_feature_metrics,
    head_parameter_delta_metrics,
)


def test_crossed_head_feature_factorial_reports_nonzero_interaction():
    online = torch.tensor([[1.0], [2.0], [3.0]])
    target = online * 2.0

    def online_head(features):
        return torch.cat((features, -features, features * 100), dim=1)

    def target_head(features):
        return torch.cat((features * 2.0, -features * 2.0, features * -100), dim=1)

    result = crossed_head_feature_metrics(online, target, online_head, target_head, 2)
    cells = result["cells"]
    assert set(cells) == {"online_online", "online_target", "target_online", "target_target"}
    assert cells["online_online"]["action_agreement_with_online_online"] == 1.0
    assert cells["online_target"]["mean_abs_q_delta_from_online_online"] == pytest.approx(2.0)
    assert result["factorial_contrasts"]["head_feature_interaction"]["mean_abs"] > 0
    assert result["legal_actions"] == 2
    assert "counterfactual" in result["interpretation"]


def test_crossed_head_feature_rejects_mismatched_feature_batches():
    online = torch.ones(3, 2)
    target = torch.ones(2, 2)
    head = lambda x: torch.cat((x[:, :1], -x[:, :1]), dim=1)
    with pytest.raises(ValueError, match="same nonempty"):
        crossed_head_feature_metrics(online, target, head, head, 2)


def test_crossed_head_feature_rejects_nonfinite_legal_q():
    features = torch.ones(2, 1)
    online = lambda x: torch.cat((x, -x), dim=1)
    target = lambda x: torch.cat((x * float("nan"), -x), dim=1)
    with pytest.raises(ValueError, match="finite"):
        crossed_head_feature_metrics(features, features, online, target, 2)


def test_crossed_head_feature_ignores_illegal_output_columns():
    features = torch.tensor([[1.0], [2.0]])
    head = lambda x: torch.cat((x, -x, x * 1000.0), dim=1)
    result = crossed_head_feature_metrics(features, features, head, head, 2)
    assert result["cells"]["online_online"]["margin_quantiles"]["median"] == pytest.approx(3.0)


def test_head_parameter_delta_reports_zero_denominator_and_per_tensor_values():
    result = head_parameter_delta_metrics(
        {"zero": torch.zeros(2), "weight": torch.tensor([3.0, 4.0])},
        {"zero": torch.tensor([1.0, 0.0]), "weight": torch.tensor([0.0, 4.0])},
    )
    assert result["tensors"][0]["relative_to_online_l2"] is None
    assert result["target_minus_online_l2"] == pytest.approx(10 ** 0.5)


def test_head_parameter_delta_rejects_state_key_mismatch():
    with pytest.raises(ValueError, match="keys differ"):
        head_parameter_delta_metrics({"online": torch.ones(1)}, {"target": torch.ones(1)})


from bagi.experiments.gate_a_readonly_guard import assert_readonly_modules


def test_readonly_guard_sets_eval_and_restores_each_training_flag():
    module = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout())
    module.train()
    module[1].eval()
    prior = [child.training for child in module.modules()]
    with assert_readonly_modules(module):
        assert not any(child.training for child in module.modules())
    assert [child.training for child in module.modules()] == prior


def test_readonly_guard_detects_and_restores_buffers_gradients_and_rng():
    module = torch.nn.BatchNorm1d(2)
    parameter = module.weight
    parameter.grad = torch.tensor([0.25, -0.5])
    buffer = module.running_mean.clone()
    gradient = parameter.grad.clone()
    rng = torch.random.get_rng_state().clone()
    flags = [child.training for child in module.modules()]

    with pytest.raises(RuntimeError, match="mutated"):
        with assert_readonly_modules(module):
            module.running_mean.add_(1.0)
            parameter.grad.add_(1.0)
            torch.rand(3)

    assert torch.equal(module.running_mean, buffer)
    assert torch.equal(parameter.grad, gradient)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert [child.training for child in module.modules()] == flags


def test_readonly_guard_restores_state_when_diagnostic_raises():
    module = torch.nn.BatchNorm1d(2)
    prior = module.running_mean.clone()
    with pytest.raises(ValueError, match="diagnostic"):
        with assert_readonly_modules(module):
            module.running_mean.add_(1.0)
            raise ValueError("diagnostic failure")
    assert torch.equal(module.running_mean, prior)
