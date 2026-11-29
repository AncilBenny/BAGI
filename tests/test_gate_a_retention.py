"""Retention diagnostic contracts; no scientific inference from smoke tests."""
import pytest

pytest.importorskip("torchrl")


def test_retention_read_only(monkeypatch):
    import torch

    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_retention import behavior, interference, rows, same_replay

    monkeypatch.setattr(base, "CAPACITY", 4)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    agent.block(1, 8, 251, 1)
    learner = agent.learner
    a, b = (rows(buffer) for buffer in learner.replay)
    before = {k: v.clone() for k, v in learner.loss.state_dict().items()}
    rng = learner.rng.getstate()
    generators = [g.get_state().clone() for g in learner.generators]
    counts = base.counters(learner)
    assert same_replay(a, rows(learner.replay[0]))
    assert behavior(learner, learner, a, 0)["greedy_agreement"] == 1
    assert behavior(learner, learner, a, 0)["absolute_q_drift"] == 0
    result = interference(learner, a, b)
    assert result["pairs"] >= 1
    assert -1.000001 <= result["mean_cosine"] <= 1.000001
    assert base.counters(learner) == counts
    assert learner.rng.getstate() == rng
    assert all(torch.equal(g.get_state(), s)
               for g, s in zip(learner.generators, generators, strict=True))
    assert all(torch.equal(v, before[k]) for k, v in learner.loss.state_dict().items())


def test_sequential_archive_rejects_unregistered_bytes(tmp_path):
    from bagi.experiments.gate_a_retention import unpack_output

    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest mismatch"):
        unpack_output(archive, tmp_path / "output")
