"""Replay matching sampling and checkpoint contracts."""
import pytest

pytest.importorskip("torchrl")


def test_replay_accounting():
    from bagi.experiments.gate_a_replay_match import replay_accounting

    assert replay_accounting({"optimizer_updates": 8, "anchor_presentations": 40,
                              "replay_presentations": 100}, 4) == {
        "a_transition_presentations": 40, "b_transition_presentations": 60,
        "a_episode_presentations": 16, "b_episode_presentations": 32,
    }


@pytest.mark.parametrize("carry", [True, False])
def test_replay_match_resume(tmp_path, monkeypatch, carry):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_replay_match import CarryB4, FreshB2

    monkeypatch.setattr(base, "CAPACITY", 4)
    torch.set_num_threads(1)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    if carry:
        agent.block(0, 8, 151, 1)
        initial = tmp_path / "initial"
        agent.learner.save(initial)
        agent.learner = CarryB4.from_initial(initial, "quarter_anchor")
    else:
        agent.learner.__class__ = FreshB2
    agent.block(1, 8, 251, 1)
    original = agent.learner
    assert [d for d, _ in original.last_samples].count(1) == (4 if carry else 2)
    assert [d for d, _ in original.last_samples].count(0) == (2 if carry else 0)
    checkpoint = tmp_path / "checkpoint"
    original.save(checkpoint)
    restored = type(original).load(checkpoint)
    assert original.update(4) == pytest.approx(restored.update(4), abs=1e-8)
    assert original.last_samples == restored.last_samples
    assert base.counters(original) == base.counters(restored)
    assert all(torch.equal(v, restored.loss.state_dict()[k])
               for k, v in original.loss.state_dict().items())
    if carry:
        assert original.anchor_presentations == restored.anchor_presentations
        assert all(torch.equal(v, restored.teacher.state_dict()[k])
                   for k, v in original.teacher.state_dict().items())
