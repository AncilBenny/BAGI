"""Real two-environment wire and learner-state preflight, not a native fit."""

import copy
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from bagi.agents.amago_episode_bridge import ACTIONS, WIDTH, Episode, amago_fields, decode, encode

amago = pytest.importorskip("amago")
gym = pytest.importorskip("gymnasium")


def make_agent():
    from amago.nets.traj_encoders import GRUTrajEncoder

    from bagi.agents.amago_masked_actor import MaskedAgent
    from bagi.agents.amago_matched_encoder import MatchedTstepEncoder

    return MaskedAgent(
        obs_space=gym.spaces.Dict({
            "observation": gym.spaces.Box(-1, 1, (WIDTH,), dtype="float32"),
            "action_mask": gym.spaces.Box(0, 1, (ACTIONS,), dtype="float32"),
        }),
        rl2_space=gym.spaces.Box(-10, 10, (ACTIONS + 1,), dtype="float32"),
        action_space=gym.spaces.Discrete(ACTIONS), max_seq_len=101,
        tstep_encoder_type=partial(MatchedTstepEncoder, d_hidden=16, d_output=8),
        traj_encoder_type=partial(GRUTrajEncoder, d_hidden=8, n_layers=1, d_output=8),
        num_critics=2, num_critics_td=2, use_multigamma=False,
    )


def collate(episodes):
    from amago.loading import RLData, RLData_pad_collate

    samples = []
    for ep in episodes:
        fields = amago_fields(ep)
        obs = {k: torch.from_numpy(v) for k, v in fields.pop("obs").items()}
        samples.append(RLData(obs=obs, **{k: torch.from_numpy(v) for k, v in fields.items()}))
    return RLData_pad_collate(samples)


def synthetic(domain, n):
    obs = np.random.default_rng(151 + domain).uniform(-1, 1, (n + 1, WIDTH)).astype(np.float32)
    term = np.zeros(n, dtype=bool)
    trunc = term.copy()
    term[-1] = bool(domain)
    trunc[-1] = not bool(domain)
    return Episode(domain, obs, np.arange(n, dtype=np.int64) % 2,
                   np.ones(n, dtype=np.float32), term, trunc)


def equal_nested(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal_nested(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            equal_nested(x, y)
    else:
        assert a == b


def test_wire_resume_actual_learner(tmp_path):
    torch.manual_seed(151)
    torch.set_num_threads(1)
    episodes = [synthetic(0, 4), synthetic(1, 2)]
    replay = [encode(ep) for ep in episodes]
    agent = make_agent()
    optimizer = torch.optim.Adam(agent.trainable_params, lr=0.0003)

    def step(model, optim, data):
        optim.zero_grad()
        loss = model(collate([decode(p) for p in data]), log_step=False)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.trainable_params)
        optim.step()
        model.soft_sync_targets()
        return loss.detach()

    step(agent, optimizer, replay)
    checkpoint = tmp_path / "synthetic.pt"
    torch.save({"agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(), "updates": 1, "replay": replay}, checkpoint)
    expected = step(agent, optimizer, replay)
    expected_rng = torch.get_rng_state().clone()
    restored = make_agent()
    optim = torch.optim.Adam(restored.trainable_params, lr=0.0003)
    state = torch.load(checkpoint, weights_only=True)
    restored.load_state_dict(state["agent"])
    optim.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    assert state["updates"] == 1 and state["replay"] == replay
    actual = step(restored, optim, state["replay"])
    equal_nested(expected, actual)
    equal_nested(agent.state_dict(), restored.state_dict())
    equal_nested(optimizer.state_dict(), optim.state_dict())
    equal_nested(expected_rng, torch.get_rng_state())


def test_native_wire_readonly_and_information_match():
    location = os.environ.get("BAGI_AMAGO_FIXTURES")
    if not location:
        pytest.skip("source-bound native wire fixtures required")
    root = Path(location)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["actual_training_actions"] == summary["actual_optimizer_updates"] == 0
    episodes = []
    for row in summary["rows"]:
        data = (root / row["packet"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        ep = decode(data)
        assert ep.domain == row["domain"] and ep.actions.size == row["actions"]
        assert hashlib.sha256(bytes(ep.actions.tolist())).hexdigest() == row["action_sha256"]
        assert bool(ep.terminated[-1]) == row["terminated"]
        assert bool(ep.truncated[-1]) == row["truncated"]
        assert encode(ep) == data
        episodes.append(ep)
    assert [ep.domain for ep in episodes] == [0, 1]
    assert sum(ep.actions.size for ep in episodes) == summary["actual_native_engineering_actions"]
    torch.manual_seed(151)
    agent = make_agent().eval()
    data = collate(episodes)
    before = copy.deepcopy(agent.state_dict())
    rng = torch.get_rng_state().clone()
    padded = (data.rl2s == 4).all(-1)
    alternate = data.rl2s.clone()
    alternate[..., 0][~padded] += 0.5
    with torch.no_grad():
        first = agent.tstep_encoder(data.obs, data.rl2s)
        second = agent.tstep_encoder(data.obs, alternate)
        equal_nested(first, second)
        for ep in episodes:
            one = collate([ep])
            full, _ = agent.get_state_embedding(one.obs, one.rl2s, one.time_idxs)
            incremental, hidden = [], None
            for t in range(full.shape[1]):
                obs = {k: v[:, t:t + 1] for k, v in one.obs.items()}
                z, hidden = agent.get_state_embedding(obs, one.rl2s[:, t:t + 1],
                                                      one.time_idxs[:, t:t + 1], hidden)
                incremental.append(z)
            torch.testing.assert_close(full, torch.cat(incremental, 1), rtol=1e-5, atol=1e-6)
            actions, _ = agent.get_actions(one.obs, one.rl2s, one.time_idxs, sample=False)
            assert (one.obs["action_mask"].gather(-1, actions) == 1).all()
        values = agent.get_values(data)
        assert all(torch.isfinite(v).all() for v in values.values() if torch.is_tensor(v))
    equal_nested(before, agent.state_dict())
    equal_nested(rng, torch.get_rng_state())
