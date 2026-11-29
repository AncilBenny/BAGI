"""Native reconstruction and frozen TD diagnostics smoke contracts."""
import hashlib
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchrl") is None,
    reason="Requires pinned recurrent replay extra",
)


def test_frozen_td_native_prefix():
    from bagi.agents.torchrl_recurrent import PersistentRecurrentDQN
    from bagi.experiments.gate_a_frozen_td import diagnostics, reconstruct

    actions = [0, 1, 0, 1]
    row = {
        "seed": 151, "actions": 4, "executed_actions": actions,
        "action_sha256": hashlib.sha256(bytes(actions)).hexdigest(),
        "terminated": False, "native_end": False, "physical_success": False,
        "reward": 4.0,
    }
    obs, rewards, terminated = reconstruct(row)
    learner = PersistentRecurrentDQN(151, capacity=4, hidden=8)
    before = learner.rng.getstate()
    d = diagnostics(learner, obs, actions, rewards, terminated)
    assert len(d["abs_td"]) == 4
    assert len(d["greedy"]) == 4
    assert d["end_flag"] == 0
    assert d["end_bootstrap_delta"] == 0
    assert learner.updates == learner.training_actions == learner.presentations == 0
    assert learner.rng.getstate() == before
