"""Fresh reset allocation and same-learner native navigation smoke."""
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchrl") is None,
    reason="Requires pinned recurrent replay extra",
)


def test_fresh_reset_streams():
    from bagi.experiments.gate_a_dual_competence import fresh_seeds

    groups = [set(fresh_seeds(i)) for i in range(3)]
    assert all(len(g) == 100 for g in groups)
    assert len(set.union(*groups)) == 300
    assert min(set.union(*groups)) == 115500000
    with pytest.raises(ValueError):
        fresh_seeds(3)


def test_navigation_failure_weighted_native_resume(tmp_path, monkeypatch):
    from bagi.experiments import gate_a_replay_competence as study

    monkeypatch.setattr(study, "CAPACITY", 4)
    monkeypatch.setattr(study, "source_revision",
                        lambda: {"commit": "test", "tracked_worktree_dirty": False})
    result = study.run(
        tmp_path / "navigation", seeds=(151,), budget=16, interval=8, block=8,
        updates_per_block=1, eval_count=1, arms=("failure_weighted",), domains=(0,),
    )
    assert result["actual_training_actions"] == 16
    assert result["actual_optimizer_updates"] == 2
    assert result["actual_evaluation_episodes"] == 3
    assert result["results"][0]["midpoint_digests"]
