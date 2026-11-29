"""Plastic retention gradient algebra and native resume contracts."""
import pytest

pytest.importorskip("torchrl")


def test_weighted_gradient_and_projection():
    import torch

    from bagi.experiments.gate_a_plastic_retention import weighted_gradients

    a = [torch.tensor([1., 0.])]
    b = [torch.tensor([-3., 4.])]
    weighted = weighted_gradients(a, b, .25)[0]
    projected = weighted_gradients(a, b, .25, project=True)[0]
    assert torch.allclose(weighted, torch.tensor([-1.4, 3.2]))
    assert torch.allclose(projected, torch.tensor([1., 3.2]))
    assert projected @ a[0] > 0
    assert torch.equal(weighted_gradients([torch.zeros(2)], b, .25)[0], b[0] * .5)


@pytest.mark.parametrize("mode", ["half_anchor", "quarter_anchor", "project_anchor"])
def test_plastic_retention_resume(tmp_path, monkeypatch, mode):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_plastic_retention import PlasticRetentionDQN

    monkeypatch.setattr(base, "CAPACITY", 4)
    torch.set_num_threads(1)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    initial = tmp_path / "initial"
    agent.learner.save(initial)
    agent.learner = PlasticRetentionDQN.from_initial(initial, mode)
    agent.block(1, 8, 251, 1)
    path = tmp_path / "checkpoint"
    original = agent.learner
    original.save(path)
    restored = PlasticRetentionDQN.load(path)
    assert restored.mode == mode
    assert restored.anchor_presentations == original.anchor_presentations
    assert original.update(4) == pytest.approx(restored.update(4), abs=1e-8)
    assert original.last_samples == restored.last_samples
    assert base.counters(original) == base.counters(restored)
    assert restored.anchor_presentations == original.anchor_presentations
    assert all(torch.equal(v, restored.loss.state_dict()[k])
               for k, v in original.loss.state_dict().items())
    assert all(torch.equal(v, restored.teacher.state_dict()[k])
               for k, v in original.teacher.state_dict().items())
