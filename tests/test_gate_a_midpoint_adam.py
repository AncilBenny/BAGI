"""Midpoint optimizer intervention preserves policy and resumes exactly."""
import pytest

pytest.importorskip("torchrl")


@pytest.mark.parametrize("mode", ["reset_moments", "scale_lr"])
def test_midpoint_adam_resume(tmp_path, monkeypatch, mode):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_midpoint_adam import MidpointAdamDQN

    monkeypatch.setattr(base, "CAPACITY", 4)
    torch.set_num_threads(1)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    initial = tmp_path / "initial"
    agent.learner.save(initial)
    agent.learner = MidpointAdamDQN.from_initial(initial, mode)
    agent.block(1, 8, 251, 1)
    original = agent.learner
    monkeypatch.setattr(MidpointAdamDQN, "transition_updates", original.updates)
    checkpoint = tmp_path / "before"
    original.save(checkpoint)
    restored = MidpointAdamDQN.load(checkpoint)
    assert original.update(4) == pytest.approx(restored.update(4), abs=1e-8)
    assert original.last_samples == restored.last_samples
    assert base.counters(original) == base.counters(restored)
    assert all(torch.equal(v, restored.loss.state_dict()[k])
               for k, v in original.loss.state_dict().items())
    assert all(torch.equal(v, restored.teacher.state_dict()[k])
               for k, v in original.teacher.state_dict().items())
    assert original.anchor_presentations == restored.anchor_presentations
    expected = 1 if mode == "reset_moments" else original.updates
    assert {int(s["step"]) for s in original.optimizer.state.values()} == {expected}
    lr = .0003 * (5 if mode == "scale_lr" else 1)
    assert original.optimizer.param_groups[0]["lr"] == lr
    after = tmp_path / "after"
    original.save(after)
    resumed = MidpointAdamDQN.load(after)
    assert resumed.update(4) == pytest.approx(original.update(4), abs=1e-8)
    assert resumed.optimizer.param_groups[0]["lr"] == lr
    assert {int(s["step"]) for s in resumed.optimizer.state.values()} == {expected + 1}
