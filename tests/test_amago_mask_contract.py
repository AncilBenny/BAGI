import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from bagi.agents.amago_mask_contract import buffer_probs, masked_probs, validate_replay


def replay():
    masks = pad_sequence([torch.tensor([[1., 1., 0.], [1., 0., 1.], [0., 1., 1.]]),
                          torch.tensor([[1., 0., 0.], [1., 1., 0.]])],
                         batch_first=True, padding_value=4.)
    actions = pad_sequence([torch.tensor([[1., 0., 0.], [0., 0., 1.]]),
                            torch.tensor([[1., 0., 0.]])],
                           batch_first=True, padding_value=4.)
    rl2s = pad_sequence([torch.zeros(3, 2), torch.zeros(2, 2)],
                        batch_first=True, padding_value=4.)
    return masks, actions, rl2s


def test_legal_support_and_gradient():
    masks, _, _ = replay()
    logits = torch.randn(2, 3, 3, 3, requires_grad=True)
    probs = masked_probs(logits, masks)
    illegal = (masks == 0).unsqueeze(-2).expand_as(probs)
    assert (probs[illegal] == 0).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(2, 3, 3))
    dist = torch.distributions.Categorical(probs=probs)
    draws = dist.sample((100,))
    assert not illegal.expand(100, *illegal.shape).gather(-1, draws[..., None]).any()
    (probs * torch.arange(3.)).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[illegal] == 0).all()


def test_padding_and_exact_replay():
    masks, actions, rl2s = replay()
    validate_replay(masks, actions, rl2s)
    clamped = actions.clamp(0, 1)
    probs = buffer_probs(clamped)
    torch.testing.assert_close(probs[0], actions[0])
    torch.testing.assert_close(probs[1, 1], torch.full((3,), 1/3))
    assert torch.isfinite(probs).all()


@pytest.mark.parametrize("bad", [[0., 0., 0.], [4., 1., 4.], [1., 2., 0.]])
def test_invalid_masks_fail(bad):
    with pytest.raises(ValueError):
        masked_probs(torch.zeros(1, 1, 2, 3), torch.tensor([[bad]]))


def test_illegal_action_fails_before_clamp():
    masks, actions, rl2s = replay()
    actions[0, 0] = torch.tensor([0., 0., 1.])
    with pytest.raises(ValueError, match="illegal"):
        validate_replay(masks, actions, rl2s)


def test_padding_mismatch_fails():
    masks, actions, rl2s = replay()
    masks[1, -1] = torch.tensor([1., 0., 0.])
    with pytest.raises(ValueError, match="padding disagree"):
        validate_replay(masks, actions, rl2s)


def test_target_expected_value_and_bc_finite_with_padding():
    masks, actions, rl2s = replay()
    validate_replay(masks, actions, rl2s)
    logits = torch.randn(2, 3, 2, 3, requires_grad=True)
    target = masked_probs(logits.detach(), masks)
    policy = masked_probs(logits, masks)
    # Huge illegal Q must not contribute to policy/target value.
    illegal = (masks == 0).unsqueeze(-2).expand_as(policy)
    q = torch.where(illegal, 1e9, 1.)
    torch.testing.assert_close((target*q).sum(-1), torch.ones(2, 3, 2))
    # Upstream duplicates last action, then drops its log-prob.
    a = torch.cat([actions, actions[:, -1:]], dim=1).argmax(-1)
    lp = torch.distributions.Categorical(probs=policy).log_prob(a[..., None].expand(2,3,2))
    valid = ~(rl2s[:, 1:] == 4).all(-1)
    loss = -(lp[:, :-1]*valid[..., None]).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_optional_real_upstream_actor():
    pytest.importorskip("amago")
    from bagi.agents.amago_masked_actor import MaskedActor
    masks, _, _ = replay()
    actor = MaskedActor(5, 3, True, torch.tensor([0.9, 0.99]))
    dist = actor(torch.randn(2, 3, 5), straight_from_obs={"action_mask": masks})
    assert dist.probs.shape == (2, 3, 2, 3)
    assert (dist.probs[(masks == 0).unsqueeze(-2).expand_as(dist.probs)] == 0).all()


def test_original_probability_floor_leaks_illegal_action():
    logits = torch.tensor([[[[1., 0., -torch.inf]]]])
    probs = logits.softmax(-1).clamp(0.001, 0.99)
    probs = probs / probs.sum(-1, keepdim=True)
    assert probs[..., 2].item() > 0
    masked = masked_probs(torch.tensor([[[[1., 0., 100.]]]]),
                          torch.tensor([[[1., 1., 0.]]]))
    assert masked[..., 2].item() == 0


def test_all_legal_matches_upstream_actor_probability_formula():
    logits = torch.tensor([[[[20., 0., -20.], [1., 2., 3.]]]])
    raw = logits.softmax(-1).clamp(0.001, 0.99)
    expected = raw / raw.sum(-1, keepdim=True).detach()
    torch.testing.assert_close(masked_probs(logits, torch.ones(1, 1, 3)), expected)


def test_zero_replay_action_fails():
    masks, actions, rl2s = replay()
    actions[0, 0].zero_()
    with pytest.raises(ValueError, match="one-hot"):
        validate_replay(masks, actions, rl2s)
    with pytest.raises(ValueError):
        buffer_probs(torch.zeros(1, 3))


def full_batch():
    from types import SimpleNamespace

    masks, actions, _ = replay()
    valid = (masks[:, 1:] != 4).any(-1)
    rewards = torch.where(valid[..., None], 0.5, 4.0)
    rl2s = torch.cat((torch.zeros(2, 1, 4), torch.cat((rewards, actions), -1)), 1)
    observations = torch.zeros(2, 3, 2)
    observations[1, 2] = 4
    return SimpleNamespace(
        obs={"action_mask": masks, "observation": observations},
        actions=actions,
        rl2s=rl2s,
        rews=rewards,
        dones=torch.zeros(2, 2, 1),
        time_idxs=torch.tensor([[[0], [1], [2]], [[0], [1], [4]]]),
    )


def test_full_batch_history_contract():
    from bagi.agents.amago_mask_contract import validate_batch

    validate_batch(full_batch())


@pytest.mark.parametrize("field", ["history", "time", "obs", "reward", "done"])
def test_bad_full_batch_fails(field):
    from bagi.agents.amago_mask_contract import validate_batch

    batch = full_batch()
    if field == "history":
        batch.rl2s[0, 1, 1:] = torch.tensor([0., 1., 0.])
    elif field == "time":
        batch.time_idxs[0, 1, 0] = 3
    elif field == "obs":
        batch.obs["observation"][1, 2, 0] = 0
    elif field == "reward":
        batch.rews[0, 0, 0] = float("nan")
    elif field == "done":
        batch.dones[0, 0, 0] = 3
    with pytest.raises(ValueError):
        validate_batch(batch)


def test_zero_transition_rejected_before_popart():
    with pytest.raises(ValueError, match="real transition"):
        validate_replay(
            torch.tensor([[[1., 0.], [4., 4.]]]),
            torch.full((1, 1, 2), 4.),
            torch.tensor([[[0., 0., 0.], [4., 4., 4.]]]),
        )
