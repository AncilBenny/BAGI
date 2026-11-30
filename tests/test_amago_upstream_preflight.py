"""Real upstream learner preflight; not a native scientific fit."""

import copy
from functools import partial

import pytest
import torch

amago = pytest.importorskip("amago")
gym = pytest.importorskip("gymnasium")


def make_agent():
    from amago.nets.traj_encoders import GRUTrajEncoder
    from amago.nets.tstep_encoders import FFTstepEncoder

    from bagi.agents.amago_masked_actor import MaskedAgent

    return MaskedAgent(
        obs_space=gym.spaces.Dict({
            "observation": gym.spaces.Box(-10, 10, (2,), dtype="float32"),
            "action_mask": gym.spaces.Box(0, 1, (3,), dtype="float32"),
        }),
        rl2_space=gym.spaces.Box(-10, 10, (4,), dtype="float32"),
        action_space=gym.spaces.Discrete(3),
        max_seq_len=8,
        tstep_encoder_type=partial(FFTstepEncoder, d_hidden=16, d_output=8),
        traj_encoder_type=partial(GRUTrajEncoder, d_hidden=8, n_layers=1, d_output=8),
        num_critics=2,
        num_critics_td=2,
        use_multigamma=False,
    )


def batch():
    from amago.loading import RLData, RLData_pad_collate

    examples = []
    for masks, actions in (
        ([[1., 1., 0.], [0., 1., 1.], [1., 0., 1.]], [[1., 0., 0.], [0., 0., 1.]]),
        ([[0., 1., 0.], [1., 0., 1.]], [[0., 1., 0.]]),
    ):
        length = len(actions)
        dones = torch.zeros(length, 1)
        dones[-1] = 1
        examples.append(RLData(
            obs={"observation": torch.arange((length + 1) * 2).reshape(-1, 2).float() / 10,
                 "action_mask": torch.tensor(masks)},
            rews=torch.full((length, 1), 0.5),
            dones=dones,
            actions=torch.tensor(actions),
            time_idxs=torch.arange(length + 1).reshape(-1, 1),
        ))
    return RLData_pad_collate(examples)


def test_actual_agent_padded_update_target_and_read_only():
    from bagi.agents.amago_masked_actor import MaskedActor

    torch.manual_seed(151)
    agent = make_agent()
    assert isinstance(agent.actor, MaskedActor)
    assert isinstance(agent.target_actor, MaskedActor)
    data = batch()
    params = list(agent.trainable_params)
    optimizer = torch.optim.Adam(params, lr=1e-4)
    old_target = copy.deepcopy(agent.target_actor.state_dict())
    old_policy = copy.deepcopy(agent.actor.state_dict())
    loss = agent(data, log_step=True)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    optimizer.step()
    assert any(not torch.equal(v, old_policy[k]) for k, v in agent.actor.state_dict().items())
    assert all(torch.equal(v, old_target[k]) for k, v in agent.target_actor.state_dict().items())
    agent.soft_sync_targets()
    assert any(not torch.equal(v, old_target[k]) for k, v in agent.target_actor.state_dict().items())
    assert all(torch.isfinite(v).all() for v in agent.state_dict().values())
    agent.eval()
    old_state = copy.deepcopy(agent.state_dict())
    values = agent.get_values(data)
    assert all(torch.isfinite(v).all() for v in values.values() if torch.is_tensor(v))
    obs = {k: v[:, :1] for k, v in data.obs.items()}
    for sample in (False, True):
        actions, _ = agent.get_actions(obs, data.rl2s[:, :1], data.time_idxs[:, :1], sample=sample)
        assert (obs["action_mask"].gather(-1, actions) == 1).all()
    assert all(torch.equal(v, old_state[k]) for k, v in agent.state_dict().items())


def test_actual_agent_rejects_history_before_state_mutation():
    agent = make_agent()
    data = batch()
    before = copy.deepcopy(agent.state_dict())
    data.rl2s[0, 1, 1:] = torch.tensor([0., 1., 0.])
    with pytest.raises(ValueError, match="history"):
        agent(data, log_step=False)
    assert all(torch.equal(v, before[k]) for k, v in agent.state_dict().items())
