import json

import pytest
from dqn_monitor_snapshots import capture


class Agent:
    def __init__(self, mutate=False):
        self.state = 0
        self.mutate = mutate

    def checkpoint(self, path, *, restore):
        assert restore is False
        path.mkdir()
        if self.mutate:
            self.state += 1
        return {'learner/state.pt': 'digest'}


def signature(agent):
    return agent.state


def test_capture_retains_identity_without_restore(tmp_path):
    row = capture(Agent(), tmp_path, 1, 157, 'failure_weighted',
                  {'train_actions': 8192, 'success': 0}, state_signature=signature)
    assert row['directory'] == 'monitor-1-157-failure_weighted-8192'
    assert json.loads((tmp_path / 'monitor-checkpoints.jsonl').read_text()) == row


def test_capture_rejects_mutation(tmp_path):
    with pytest.raises(RuntimeError, match='mutated'):
        capture(Agent(mutate=True), tmp_path, 1, 157, 'failure_weighted',
                {'train_actions': 8192, 'success': 0}, state_signature=signature)
    assert not (tmp_path / 'monitor-checkpoints.jsonl').exists()
