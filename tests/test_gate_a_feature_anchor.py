"""Feature preservation gradient and exact disk-resume contract."""
import pytest

pytest.importorskip("torchrl")


def test_normalized_feature_loss():
    import torch

    from bagi.experiments.gate_a_feature_anchor import normalized_feature_loss

    reference = torch.tensor([1., -2.])
    current = reference.clone().requires_grad_()
    assert normalized_feature_loss(current, reference) == 0
    loss = normalized_feature_loss(current + 1, reference)
    assert float(loss.detach()) == pytest.approx(.4)
    loss.backward()
    assert torch.isfinite(current.grad).all()


def test_feature_anchor_resume(tmp_path):
    import torch

    from bagi.experiments.gate_a_feature_anchor import FeatureAnchorDQN
    from bagi.experiments.gate_a_replay_competence import NativeReplayRuntime, counters

    torch.set_num_threads(1)
    agent = NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    initial = tmp_path / "initial"
    agent.learner.save(initial)
    agent.learner = FeatureAnchorDQN.from_initial(initial, "feature_anchor")
    learner = agent.learner
    row = learner.replay[0].sample()[0]
    # CPU LSTM inference and autograd kernels can differ at float32 precision.
    assert float(learner.feature_loss(row).detach()) == pytest.approx(0., abs=1e-10)
    with torch.no_grad():
        learner.net.lstm.bias_ih_l0.add_(.05)
    params = tuple(learner.net.lstm.parameters())
    assert all(any(p is q for q in learner.policy.parameters()) for p in params)
    loss = learner.feature_loss(row)
    assert float(loss.detach()) > 0
    gradients = torch.autograd.grad(loss, params)
    assert any(float(g.norm()) > 0 for g in gradients)
    assert all(p.grad is None for p in learner.teacher.parameters())
    agent.block(1, 8, 251, 1)
    checkpoint = tmp_path / "resume"
    learner.save(checkpoint)
    restored = FeatureAnchorDQN.load(checkpoint)
    assert restored.update(4) == pytest.approx(learner.update(4), abs=1e-8)
    assert restored.last_samples == learner.last_samples
    assert counters(restored) == counters(learner)
    assert restored.anchor_presentations == learner.anchor_presentations
    assert all(torch.equal(v, learner.loss.state_dict()[k])
               for k, v in restored.loss.state_dict().items())
