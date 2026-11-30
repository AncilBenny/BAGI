"""Exploratory AMAGO legal-action adapter; not a qualified baseline."""

import torch

PAD = 4


def masked_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask shape (B,L,A), logits (B,L,G,A); padded masks are all 4."""
    if logits.ndim != 4 or mask.shape != logits.shape[:2] + logits.shape[-1:]:
        raise ValueError("incompatible actor/mask shapes")
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    padded = (mask == PAD).all(-1, keepdim=True)
    binary = ((mask == 0) | (mask == 1)).all(-1, keepdim=True)
    if not (padded | (binary & (mask == 1).any(-1, keepdim=True))).all():
        raise ValueError("invalid legal-action mask")
    legal = ((mask == 1) | padded).unsqueeze(-2)
    probs = logits.masked_fill(~legal, -torch.inf).softmax(-1)
    # Preserve upstream default clipping on legal support only.
    clipped = probs.clamp(0.001, 0.99).masked_fill(~legal, 0.0)
    return clipped / clipped.sum(-1, keepdim=True).detach()


def buffer_probs(actions: torch.Tensor) -> torch.Tensor:
    """Agent clamps padding 4 to 1 before this hook; one-hot stays exact.

    Validate raw replay separately: all-ones rows are ambiguous after clamp.
    Uniform placeholder rows must be excluded from every training reduction.
    """
    if actions.shape[-1] < 2 or not ((actions == 0) | (actions == 1)).all():
        raise ValueError("expected clamped binary replay actions")
    sums = actions.sum(-1, keepdim=True)
    if not ((sums == 1) | (sums == actions.shape[-1])).all():
        raise ValueError("invalid clamped replay action")
    return actions / sums


def validate_replay(mask: torch.Tensor, actions: torch.Tensor, rl2s: torch.Tensor) -> None:
    """Validate before upstream clamp/replicate; actual actions must be legal."""
    if mask.ndim != 3 or mask.shape[1] < 2 or mask.shape[2] < 2:
        raise ValueError("replay requires at least one transition and two actions")
    if actions.shape != (mask.shape[0], mask.shape[1] - 1, mask.shape[2]):
        raise ValueError("invalid replay dimensions")
    if rl2s.ndim != 3 or rl2s.shape[:2] != mask.shape[:2]:
        raise ValueError("invalid rl2 dimensions")
    padded = (rl2s == PAD).all(-1)
    if not torch.equal(padded, (mask == PAD).all(-1)):
        raise ValueError("observation and state padding disagree")
    if padded[:, 0].any() or (padded[:, :-1] & ~padded[:, 1:]).any():
        raise ValueError("padding must be a suffix")
    real_mask = mask[~padded]
    if not (((real_mask == 0) | (real_mask == 1)).all() and (real_mask == 1).any(-1).all()):
        raise ValueError("invalid real observation mask")
    valid = ~padded[:, 1:]
    if not valid.any(-1).all() or valid.numel() == 0:
        raise ValueError("each replay sequence must contain a real transition")
    actual = actions[valid]
    if not (((actual == 0) | (actual == 1)).all() and (actual.sum(-1) == 1).all()):
        raise ValueError("real actions must be one-hot")
    if (actual * (mask[:, :-1][valid] != 1)).any():
        raise ValueError("illegal recorded action")
    if not (actions[~valid] == PAD).all():
        raise ValueError("invalid action padding")


def validate_batch(batch) -> None:
    """Fail before upstream normalization/PopArt sees malformed numeric padding."""
    mask = batch.obs["action_mask"]
    validate_replay(mask, batch.actions, batch.rl2s)
    padded = (mask == PAD).all(-1)
    valid = ~padded[:, 1:]
    for key, obs in batch.obs.items():
        if obs.shape[:2] != mask.shape[:2] or obs.ndim < 3:
            raise ValueError(f"observation shape mismatch: {key}")
        if not torch.isfinite(obs).all() or not (obs[padded] == PAD).all():
            raise ValueError(f"invalid observation or padding: {key}")
    if not torch.isfinite(batch.rl2s).all():
        raise ValueError("nonfinite recurrent history")
    for name in ("rews", "dones"):
        value = getattr(batch, name)
        if value.shape != valid.shape + (1,) or not torch.isfinite(value).all():
            raise ValueError(f"invalid {name}")
        if name == "dones" and not ((value[valid] == 0) | (value[valid] == 1)).all():
            raise ValueError("invalid real done flag")
    if batch.time_idxs.shape != padded.shape + (1,):
        raise ValueError("invalid time index shape")
    times = batch.time_idxs.squeeze(-1)
    if not torch.isfinite(times).all() or not (times[~padded] >= 0).all():
        raise ValueError("invalid time index")
    if not (times[:, 1:][valid] == times[:, :-1][valid] + 1).all():
        raise ValueError("nonconsecutive real time indices")
    # AMAGO RLData uses previous reward followed by the executed one-hot action.
    if batch.rl2s.shape[-1] != mask.shape[-1] + 1:
        raise ValueError("invalid recurrent history width")
    expected = torch.cat((batch.rews, batch.actions), dim=-1)
    if not torch.equal(batch.rl2s[:, 1:][valid], expected[valid]):
        raise ValueError("recurrent history does not match actual transition")
