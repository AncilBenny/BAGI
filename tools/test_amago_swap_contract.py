import pytest
import torch
from amago_swap_contract import ARMS, assemble, compare


def test_swap_only_online_actor():
    a = {k: torch.zeros(2) for k in ('actor.w', 'target_actor.w', 'traj_encoder.w')}
    b = {k: torch.ones(2) for k in a}
    out = assemble(a, b)
    assert len(ARMS) == 4
    assert out['actor.w'] is b['actor.w']
    assert out['target_actor.w'] is a['target_actor.w']
    assert out['traj_encoder.w'] is a['traj_encoder.w']
    assert not a['actor.w'].any()
    with pytest.raises(ValueError):
        assemble(a, {'actor.w': torch.ones(2)})


def test_compare():
    row = {'seed': 5, 'learn': False, 'domain': 1, 'actions': 100, 'physical_success': True,
           'action_sha256': 'a', 'digest': 'b'}
    assert compare([row], [row], [5], 1)['historical_exact'] == 1
    assert compare([row], [row | {'digest': 'c'}], [5], 1)['historical_exact'] == 0
    with pytest.raises(ValueError):
        compare([row | {'learn': True}], None, [5], 1)
    with pytest.raises(ValueError):
        compare([row], None, [6], 1)
