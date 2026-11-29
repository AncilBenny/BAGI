"""Retention interventions: analytic balance and native disk resume."""
import pytest

pytest.importorskip("torchrl")


def test_equal_norm_and_zero_gradient():
    import torch

    from bagi.experiments.gate_a_retention_fit import balance_gradients

    a, b = [torch.tensor([1., 0.])], [torch.tensor([0., 100.])]
    assert torch.allclose(balance_gradients(a, b)[0], torch.tensor([50., 50.]))
    assert torch.equal(balance_gradients([torch.zeros(2)], b)[0], b[0] * .5)


@pytest.mark.parametrize("mode", ["balanced", "anchor", "balanced_anchor"])
def test_retention_resume(tmp_path, monkeypatch, mode):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_retention_fit import RetentionDQN

    monkeypatch.setattr(base, "CAPACITY", 4)
    torch.set_num_threads(1)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    initial = tmp_path / "initial"
    agent.learner.save(initial)
    agent.learner = RetentionDQN.from_initial(initial, mode)
    agent.block(1, 8, 251, 1)
    checkpoint = tmp_path / "checkpoint"
    agent.learner.save(checkpoint)
    original = agent.learner
    restored = RetentionDQN.load(checkpoint)
    assert restored.mode == mode
    assert restored.anchor_presentations == original.anchor_presentations
    assert original.update(4) == pytest.approx(restored.update(4), abs=1e-8)
    assert original.last_samples == restored.last_samples
    assert base.counters(original) == base.counters(restored)
    assert original.anchor_presentations == restored.anchor_presentations
    assert all(torch.equal(v, restored.loss.state_dict()[k])
               for k, v in original.loss.state_dict().items())
    assert all(torch.equal(v, restored.teacher.state_dict()[k])
               for k, v in original.teacher.state_dict().items())
