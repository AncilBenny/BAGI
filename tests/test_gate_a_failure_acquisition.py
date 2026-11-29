"""Input ablation, unreduced TD loss weighting and native resume contracts."""
import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchrl") is None,
    reason="Requires pinned recurrent replay extra",
)


def test_cartpole_only_previous_action_mask():
    from bagi.agents.torchrl_recurrent import (
        NoPreviousActionDQN,
        PersistentRecurrentDQN,
        inputs,
    )

    baseline = PersistentRecurrentDQN(151, hidden=8, capacity=3)
    ablated = NoPreviousActionDQN(151, hidden=8, capacity=3)
    obs = torch.randn(4, 994)
    altered = obs.clone()
    altered[:, 986:993] = 0
    with torch.no_grad():
        for shifted in (False, True):
            for legal, expected in ((2, altered), (7, obs)):
                actual = ablated.policy(inputs(obs, legal, shifted=shifted))["action_value"]
                reference = baseline.policy(inputs(expected, legal, shifted=shifted))[
                    "action_value"
                ]
                torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("terminated", [False, True])
def test_failure_weighting_matches_explicit_reduction(terminated):
    from bagi.agents.torchrl_recurrent import (
        FailureWeightedDQN,
        PersistentRecurrentDQN,
        transition_batch,
    )

    base = PersistentRecurrentDQN(151, hidden=8, capacity=3)
    learner = FailureWeightedDQN(151, hidden=8, capacity=3)
    for domain in (0, 1):
        learner.remember(domain, torch.randn(4, 994), [0, 1, 0], [1., 1., 1.],
                         [False, False, terminated], [False, False, not terminated])
        row = learner.replay[domain].sample()[0]
        loss = learner.loss(transition_batch(row, domain))["loss"].reshape(-1)
        assert loss.numel() == 3
        weights = torch.tensor([1., 1., 4. if terminated and domain == 1 else 1.])
        torch.testing.assert_close(learner.episode_loss(row, domain),
                                   (loss * weights).sum() / weights.sum())
        torch.testing.assert_close(base.episode_loss(row, domain), loss.mean())


def test_acquisition_repairs_native_resume(tmp_path, monkeypatch):
    from bagi.experiments import gate_a_replay_competence as study
    from bagi.experiments.gate_a_failure_acquisition import ARMS

    monkeypatch.setattr(study, "CAPACITY", 4)
    monkeypatch.setattr(study, "source_revision",
                        lambda: {"commit": "test", "tracked_worktree_dirty": False})
    result = study.run(
        tmp_path / "probe", seeds=(151,), budget=16, interval=8, block=8,
        updates_per_block=1, eval_count=1, arms=ARMS, domains=(1,),
    )
    assert result["actual_training_actions"] == 48
    assert result["actual_optimizer_updates"] == 6
    assert result["actual_evaluation_episodes"] == 9
    assert all(r["midpoint_digests"] for r in result["results"])
