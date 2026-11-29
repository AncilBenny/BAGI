"""Adaptive replay weighting and native resume contracts."""
import pytest

pytest.importorskip("torchrl")


def test_adaptive_ratio():
    from bagi.experiments.gate_a_adaptive_retention import adaptive_ratio

    assert adaptive_ratio(0, 4) == .25
    assert adaptive_ratio(2, 4) == .625
    assert adaptive_ratio(4, 4) == 1
    with pytest.raises(ValueError):
        adaptive_ratio(5, 4)
    with pytest.raises(ValueError):
        adaptive_ratio(0, 0)


@pytest.mark.parametrize("mode", ["quarter_anchor", "adaptive_anchor"])
def test_adaptive_resume(tmp_path, monkeypatch, mode):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_adaptive_retention import AdaptiveRetentionDQN

    monkeypatch.setattr(base, "CAPACITY", 4)
    torch.set_num_threads(1)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    initial = tmp_path / "initial"
    agent.learner.save(initial)
    agent.learner = AdaptiveRetentionDQN.from_initial(initial, mode)
    agent.block(1, 8, 251, 1)
    checkpoint = tmp_path / "checkpoint"
    original = agent.learner
    original.save(checkpoint)
    restored = AdaptiveRetentionDQN.load(checkpoint)
    assert restored.mode == mode
    assert original.update(4) == pytest.approx(restored.update(4), abs=1e-8)
    assert original.last_samples == restored.last_samples
    assert original.anchor_count == restored.anchor_count
    assert original.disagreements == restored.disagreements
    assert base.counters(original) == base.counters(restored)
    assert original.anchor_presentations == restored.anchor_presentations
    assert all(torch.equal(v, restored.loss.state_dict()[k])
               for k, v in original.loss.state_dict().items())
    assert all(torch.equal(v, restored.teacher.state_dict()[k])
               for k, v in original.teacher.state_dict().items())


def test_prior_archive_rejects_wrong_bytes(tmp_path):
    from bagi.experiments.gate_a_adaptive_retention import unpack_prior

    path = tmp_path / "wrong.zip"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest mismatch"):
        unpack_prior(path, tmp_path / "output")
