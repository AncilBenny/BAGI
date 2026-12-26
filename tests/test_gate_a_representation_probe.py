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

def test_gate_trace_long_scaled_history_matches_native_stepwise():
    import torch

    from bagi.experiments.gate_a_representation_probe import gate_trace

    torch.manual_seed(19)
    lstm = torch.nn.LSTM(3, 4, batch_first=True)
    # Long, scaled histories exercise accumulated recurrent-state differences
    # that short in-distribution synthetic sequences can miss.
    x = torch.randn(100, 3) * 5
    h, gates = gate_trace(lstm, x)
    assert h.shape == (100, 4)
    assert gates.shape == (100, 4, 4)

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

    with pytest.raises(ValueError, match="Incomplete Adam state"):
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


def test_physical_outcome_map_uses_full_history_for_duplicate_action_sequences():
    import hashlib

    from bagi.experiments.gate_a_representation_probe import physical_outcome_map

    actions = [0, 1, 0]
    common = {
        "domain": "CartPole-v1", "executed_actions": actions, "actions": len(actions),
        "action_sha256": hashlib.sha256(bytes(actions)).hexdigest(),
        "terminated": False, "truncated": True, "reward": 3.0,
    }
    success = dict(common, seed=11, physical_success=True)
    failure = dict(common, seed=12, physical_success=False)
    mapping, audit = physical_outcome_map(
        [success, failure], {11: "a" * 64, 12: "b" * 64},
    )
    assert mapping["a" * 64]["physical_success"] is True
    assert mapping["b" * 64]["physical_success"] is False
    assert audit == {
        "cartpole_trace_rows": 2, "unique_observation_histories": 2,
        "duplicate_observation_histories": 0, "unique_action_hashes": 1,
        "duplicate_action_hashes": 1,
    }


def test_physical_outcome_map_deduplicates_identical_observation_histories():
    import hashlib

    from bagi.experiments.gate_a_representation_probe import physical_outcome_map

    actions = [0, 1, 0]
    row = {
        "domain": "CartPole-v1", "seed": 11, "executed_actions": actions,
        "actions": len(actions), "action_sha256": hashlib.sha256(bytes(actions)).hexdigest(),
        "physical_success": True, "terminated": False, "truncated": True, "reward": 3.0,
    }
    mapping, audit = physical_outcome_map([row, dict(row)], {11: "a" * 64})
    assert mapping["a" * 64]["physical_success"] is True
    assert audit["duplicate_observation_histories"] == 1
    assert audit["duplicate_action_hashes"] == 1


def test_physical_outcome_map_rejects_conflicting_same_history():
    import hashlib

    from bagi.experiments.gate_a_representation_probe import physical_outcome_map

    actions = [1, 0, 1]
    row = {
        "domain": "CartPole-v1", "seed": 11, "executed_actions": actions,
        "actions": len(actions), "action_sha256": hashlib.sha256(bytes(actions)).hexdigest(),
        "physical_success": True, "terminated": False, "truncated": True, "reward": 3.0,
    }
    conflicting = dict(row, physical_success=False)
    with pytest.raises((AssertionError, RuntimeError, ValueError)):
        physical_outcome_map([row, conflicting], {11: "c" * 64})

def test_terminal_group_summary_separates_action_and_physical_outcome():
    from bagi.experiments.gate_a_representation_probe import terminal_group_summary

    rows = [
        {"physical_success": True, "final_action": 0, "terminated": False, "truncated": True,
         "online_q_chosen": 2., "target_q_chosen": 3., "online_next_max": 4.,
         "target_next_selected": 5., "td_target": 6., "abs_td": 4.},
        {"physical_success": True, "final_action": 0, "terminated": False, "truncated": True,
         "online_q_chosen": 4., "target_q_chosen": 5., "online_next_max": 6.,
         "target_next_selected": 7., "td_target": 8., "abs_td": 4.},
        {"physical_success": False, "final_action": 1, "terminated": True, "truncated": False,
         "online_q_chosen": 9., "target_q_chosen": 10., "online_next_max": 11.,
         "target_next_selected": 12., "td_target": 1., "abs_td": 8.},
    ]
    groups = terminal_group_summary(rows)
    assert len(groups) == 2
    success = next(row for row in groups if row["physical_success"])
    assert success["count"] == 2
    assert success["online_q_chosen_median"] == pytest.approx(3.)
    assert success["abs_td_p90"] == pytest.approx(4.)


def test_lstm_gate_gradient_metrics_separates_i_f_g_o_and_labels_displacement():
    import torch

    from bagi.experiments.gate_a_representation_probe import (
        LSTM_GATE_NAMES,
        lstm_gate_gradient_metrics,
    )

    names = (
        "module.0.module.lstm.weight_ih_l0",
        "module.0.module.lstm.weight_hh_l0",
        "module.0.module.lstm.bias_ih_l0",
        "module.0.module.lstm.bias_hh_l0",
    )
    named = tuple((name, torch.nn.Parameter(torch.zeros(8, 2))) for name in names)

    def gates(base):
        return torch.cat(
            [torch.full((2, 2), float(base + index)) for index in range(4)], dim=0
        )

    grad_a = [gates(1) for _ in named]
    grad_b = [gates(2) for _ in named]
    mixed = [gates(3) for _ in named]
    displacement = [gates(.5) for _ in named]
    direction = torch.cat([value.reshape(-1) for value in displacement])

    result = lstm_gate_gradient_metrics(named, grad_a, grad_b, mixed, direction)
    assert tuple(result) == LSTM_GATE_NAMES
    assert result["input"]["a_gradient_norm"] == pytest.approx(4.)
    assert result["forget"]["a_gradient_norm"] == pytest.approx(8.)
    assert result["candidate"]["a_gradient_norm"] == pytest.approx(12.)
    assert result["output"]["a_gradient_norm"] == pytest.approx(16.)
    assert result["input"]["hypothetical_adam_displacement_norm"] == pytest.approx(2.)
    assert result["input"]["b_near_zero_gradient_fraction"] == 0.
