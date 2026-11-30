"""Numeric-only episode wire candidate; no environment or optimizer execution."""
from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass

import numpy as np

WIDTH, ACTIONS, HORIZON = 994, 7, 100
LEGAL = (7, 2)
MAGIC = b'BAGIEP01'
HEADER = struct.Struct('<8sBH')


@dataclass(frozen=True)
class Episode:
    domain: int
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


def validate(ep: Episode) -> int:
    if type(ep.domain) is not int or ep.domain not in (0, 1):
        raise ValueError('invalid domain')
    n = ep.actions.size
    if not 1 <= n <= HORIZON or ep.observations.shape != (n + 1, WIDTH):
        raise ValueError('invalid episode size')
    if any(x.shape != (n,) for x in (ep.actions, ep.rewards, ep.terminated, ep.truncated)):
        raise ValueError('invalid transition shape')
    if ep.observations.dtype != np.float32 or ep.rewards.dtype != np.float32:
        raise ValueError('expected float32 public observations/rewards')
    if not np.isfinite(ep.observations).all() or not np.isfinite(ep.rewards).all():
        raise ValueError('nonfinite public observation/reward')
    if ep.actions.dtype not in (np.dtype('int32'), np.dtype('int64')):
        raise ValueError('expected integer executed actions')
    if not ((ep.actions >= 0) & (ep.actions < LEGAL[ep.domain])).all():
        raise ValueError('illegal executed action')
    if ep.terminated.dtype != np.bool_ or ep.truncated.dtype != np.bool_:
        raise ValueError('expected bool boundary flags')
    ends = ep.terminated | ep.truncated
    if ends[:-1].any() or not ends[-1]:
        raise ValueError('expected complete reset-to-boundary episode')
    return n


def encode(ep: Episode) -> bytes:
    n = validate(ep)
    body = b''.join((HEADER.pack(MAGIC, ep.domain, n),
                     ep.observations.astype('<f4', copy=False).tobytes(),
                     ep.actions.astype('u1').tobytes(),
                     ep.rewards.astype('<f4', copy=False).tobytes(),
                     ep.terminated.astype('u1').tobytes(),
                     ep.truncated.astype('u1').tobytes()))
    return body + hashlib.sha256(body).digest()


def decode(data: bytes) -> Episode:
    if len(data) < HEADER.size + 32:
        raise ValueError('truncated packet')
    magic, domain, n = HEADER.unpack_from(data)
    if magic != MAGIC or domain not in (0, 1) or not 1 <= n <= HORIZON:
        raise ValueError('invalid header')
    size = HEADER.size + (n + 1) * WIDTH * 4 + n * 7 + 32
    if len(data) != size or not hmac.compare_digest(hashlib.sha256(data[:-32]).digest(), data[-32:]):
        raise ValueError('packet size or digest mismatch')
    offset = HEADER.size

    def take(dtype, count):
        nonlocal offset
        out = np.frombuffer(data, dtype=dtype, count=count, offset=offset).copy()
        offset += out.nbytes
        return out

    obs = take('<f4', (n + 1) * WIDTH).reshape(n + 1, WIDTH).astype(np.float32, copy=False)
    actions = take('u1', n).astype(np.int64)
    rewards = take('<f4', n).astype(np.float32, copy=False)
    terminated, truncated = take('u1', n), take('u1', n)
    if not ((terminated <= 1) & (truncated <= 1)).all():
        raise ValueError('invalid boundary flags')
    ep = Episode(domain, obs, actions, rewards, terminated.astype(bool), truncated.astype(bool))
    validate(ep)
    return ep


def amago_fields(ep: Episode) -> dict:
    """Only public numeric learner fields. Truncation ends replay but not TD bootstrap."""
    n = validate(ep)
    actions = np.eye(ACTIONS, dtype=np.float32)[ep.actions]
    masks = np.broadcast_to(np.arange(ACTIONS) < LEGAL[ep.domain], (n + 1, ACTIONS)).astype(np.float32)
    rews = ep.rewards[:, None].copy()
    rl2s = np.concatenate((np.zeros((1, ACTIONS + 1), dtype=np.float32),
                           np.concatenate((rews, actions), axis=-1)), axis=0)
    return {'obs': {'observation': ep.observations.copy(), 'action_mask': masks},
            'actions': actions, 'rews': rews, 'dones': ep.terminated[:, None].astype(np.float32),
            'time_idxs': np.arange(n + 1, dtype=np.int64)[:, None], 'rl2s': rl2s}


def encoder_history(rl2s: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
    """Information matching: zero redundant real history, keep upstream pad sentinel.

    Native public observation already carries previous executed action and end
    flag, but not previous reward. Keep raw rl2 for validation and losses; use
    this derived copy only at the timestep-encoder boundary, not in the replay.
    """
    if rl2s.ndim != 3 or rl2s.shape[-1] != ACTIONS + 1:
        raise ValueError('invalid history shape')
    if action_mask.shape != rl2s.shape[:2] + (ACTIONS,):
        raise ValueError('invalid mask shape')
    padded = (action_mask == 4).all(-1)
    if not np.array_equal(padded, (rl2s == 4).all(-1)):
        raise ValueError('padding mismatch')
    real = action_mask[~padded]
    if not (((real == 0) | (real == 1)).all() and (real == 1).any(-1).all()):
        raise ValueError('invalid real action mask')
    if not np.isfinite(rl2s).all():
        raise ValueError('nonfinite history')
    hidden = np.zeros_like(rl2s)
    hidden[padded] = 4
    return hidden
