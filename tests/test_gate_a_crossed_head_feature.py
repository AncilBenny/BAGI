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


@pytest.mark.parametrize("legal_actions", [True, False])
def test_crossed_head_feature_rejects_boolean_action_count(legal_actions):
    features = torch.ones(2, 1)
    head = lambda x: torch.cat((x, -x), dim=1)
    with pytest.raises(ValueError, match="At least two legal actions"):
        crossed_head_feature_metrics(features, features, head, head, legal_actions)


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
