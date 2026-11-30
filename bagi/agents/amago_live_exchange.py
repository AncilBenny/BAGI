"""Local contract prototype for exact action acknowledgements and replay receipts.

Not a transport, process scheduler, durable checkpoint, or real learner.
Native driver must retain its actual trace independently of these receipts.
"""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from bagi.agents.amago_episode_bridge import HORIZON, LEGAL, WIDTH, Episode, decode, encode


def observation(x):
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape != (WIDTH,):
        raise ValueError('invalid observation contract')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite observation')
    return x.copy()


@dataclass(frozen=True)
class Receipt:
    episode_id: int
    learn: bool
    domain: int
    actions: int
    digest: str


class EpisodeExchange:
    """One active episode, exact request retry, boundary-only receipt.

    The policy callable receives a copy of the complete public history and legal
    action count. No seed, evaluator success or task solution is sent.
    """

    def __init__(self, episode_id, domain, learn, initial):
        if type(episode_id) is not int or episode_id < 0:
            raise ValueError('invalid episode id')
        if type(domain) is not int or domain not in (0, 1) or type(learn) is not bool:
            raise ValueError('invalid episode domain/mode')
        self.episode_id, self.domain, self.learn = episode_id, domain, learn
        self.observations = [observation(initial)]
        self.actions, self.rewards, self.terminated, self.truncated = [], [], [], []
        self.pending = None
        self.last_ack = None

    @property
    def ended(self):
        return bool(self.actions and (self.terminated[-1] or self.truncated[-1]))

    def propose(self, step, current, policy):
        current = observation(current)
        if type(step) is not int or step != len(self.actions) or self.ended or step >= HORIZON:
            raise ValueError('invalid action cursor')
        if not np.array_equal(current, self.observations[-1]):
            raise ValueError('observation differs from last acknowledged state')
        if self.pending is not None:
            return self.pending
        action = policy(np.stack(self.observations), LEGAL[self.domain])
        if type(action) is not int or not 0 <= action < LEGAL[self.domain]:
            raise ValueError('policy returned illegal action')
        self.pending = action
        return action

    def acknowledge(self, step, actual, reward, terminated, truncated, after):
        after = observation(after)
        if type(step) is not int or type(actual) is not int:
            raise ValueError('invalid cursor/action type')
        if type(terminated) is not bool or type(truncated) is not bool:
            raise ValueError('invalid boundary type')
        if type(reward) not in (float, int) or not np.isfinite(reward):
            raise ValueError('invalid reward')
        with np.errstate(over='ignore'):
            reward = float(np.float32(reward))
        if not np.isfinite(reward):
            raise ValueError('reward exceeds float32')
        fields = (step, actual, reward, terminated, truncated, after.tobytes())
        if self.last_ack is not None and step == len(self.actions) - 1:
            if fields != self.last_ack:
                raise ValueError('conflicting acknowledgement retry')
            return len(self.actions)
        if self.ended or step != len(self.actions) or self.pending is None:
            raise ValueError('no matching action proposal')
        if actual != self.pending:
            raise ValueError('native action differs from proposal; reconcile native trace')
        if step == HORIZON - 1 and not (terminated or truncated):
            raise ValueError('missing horizon boundary')
        self.observations.append(after)
        self.actions.append(actual)
        self.rewards.append(reward)
        self.terminated.append(terminated)
        self.truncated.append(truncated)
        self.last_ack = fields
        self.pending = None
        return len(self.actions)

    def packet(self):
        if not self.ended or self.pending is not None:
            raise ValueError('episode is not at boundary')
        return encode(Episode(self.domain, np.stack(self.observations),
                              np.asarray(self.actions, dtype=np.int64),
                              np.asarray(self.rewards, dtype=np.float32),
                              np.asarray(self.terminated, dtype=bool),
                              np.asarray(self.truncated, dtype=bool)))


class ReceiptLedger:
    """In-memory idempotent append at complete boundaries; no optimizer calls."""

    def __init__(self, capacity=256):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('invalid replay capacity')
        self.capacity = capacity
        self.replay = [deque(maxlen=capacity), deque(maxlen=capacity)]
        self.next_id = 0
        self.train_actions = [0, 0]
        self.eval_actions = [0, 0]
        self.last = None

    def commit(self, episode_id, learn, packet):
        if type(episode_id) is not int or type(learn) is not bool:
            raise ValueError('invalid episode id or mode')
        ep = decode(packet)
        receipt = Receipt(episode_id, learn, ep.domain, ep.actions.size,
                          hashlib.sha256(packet).hexdigest())
        if self.last is not None and episode_id == self.next_id - 1:
            if self.last != receipt:
                raise ValueError('conflicting receipt retry')
            return self.last
        if episode_id != self.next_id:
            raise ValueError('out-of-order or stale episode id')
        if learn:
            self.replay[ep.domain].append((episode_id, bytes(packet)))
            self.train_actions[ep.domain] += receipt.actions
        else:
            self.eval_actions[ep.domain] += receipt.actions
        self.last = receipt
        self.next_id += 1
        return receipt


class BoundaryReplay(ReceiptLedger):
    """Prototype deterministic replay sample/checkpoint contract at episode boundaries.

    The native driver and actual optimizer are not implemented here. Sample
    selection is not counted as an optimizer update or transition presentation.
    """

    def __init__(self, capacity=256, seed=151):
        import random

        super().__init__(capacity)
        if type(seed) is not int:
            raise ValueError('invalid sampler seed')
        self.rng = random.Random(seed)
        self.train_episodes = [0, 0]
        self.eval_episodes = [0, 0]

    def commit(self, episode_id, learn, packet):
        before = self.next_id
        result = super().commit(episode_id, learn, packet)
        if self.next_id != before:
            counts = self.train_episodes if learn else self.eval_episodes
            counts[result.domain] += 1
        return result

    def sample(self, counts):
        """Explicit requested per-family episode draws; no hidden balancing."""
        if (len(counts) != 2 or any(type(n) is not int or n < 0 for n in counts)
                or not sum(counts)):
            raise ValueError('invalid sample counts')
        if any(n and not self.replay[i] for i, n in enumerate(counts)):
            raise ValueError('requested empty family')
        return tuple((domain, *self.rng.choice(self.replay[domain]))
                     for domain, count in enumerate(counts) for _ in range(count))

    def snapshot(self):
        """Numeric/primitive data only; caller must prove boundary and atomicity."""
        return {'version': 1, 'capacity': self.capacity, 'next_id': self.next_id,
                'train_actions': self.train_actions.copy(), 'eval_actions': self.eval_actions.copy(),
                'train_episodes': self.train_episodes.copy(), 'eval_episodes': self.eval_episodes.copy(),
                'replay': [list(rows) for rows in self.replay], 'last': None if self.last is None else asdict(self.last),
                'rng': self.rng.getstate()}

    @classmethod
    def restore(cls, state):
        if set(state) != {'version', 'capacity', 'next_id', 'train_actions', 'eval_actions',
                          'train_episodes', 'eval_episodes', 'replay', 'last', 'rng'}:
            raise ValueError('invalid snapshot schema')
        if state['version'] != 1:
            raise ValueError('unsupported snapshot version')
        obj = cls(state['capacity'])
        next_id = state['next_id']
        if type(next_id) is not int or next_id < 0:
            raise ValueError('invalid next episode id')
        for name in ('train_actions', 'eval_actions', 'train_episodes', 'eval_episodes'):
            counts = state[name]
            if len(counts) != 2 or any(type(n) is not int or n < 0 for n in counts):
                raise ValueError('invalid lifetime counters')
            setattr(obj, name, list(counts))
        if sum(obj.train_episodes) + sum(obj.eval_episodes) != next_id:
            raise ValueError('episode counters disagree with cursor')
        for actions, episodes in ((obj.train_actions, obj.train_episodes),
                                  (obj.eval_actions, obj.eval_episodes)):
            if any(not n <= a <= HORIZON * n for n, a in zip(episodes, actions, strict=True)):
                raise ValueError('action budget incompatible with completed episodes')
        if len(state['replay']) != 2:
            raise ValueError('invalid replay domains')
        ids = set()
        for domain, rows in enumerate(state['replay']):
            if len(rows) != min(obj.capacity, obj.train_episodes[domain]):
                raise ValueError('retained replay length mismatch')
            previous = -1
            actions = 0
            for episode_id, packet in rows:
                if (type(episode_id) is not int or not previous < episode_id < next_id
                        or episode_id in ids):
                    raise ValueError('invalid replay cursor/order')
                ep = decode(packet)
                if ep.domain != domain:
                    raise ValueError('wrong replay domain')
                ids.add(episode_id)
                previous = episode_id
                actions += ep.actions.size
                obj.replay[domain].append((episode_id, bytes(packet)))
            if actions > obj.train_actions[domain]:
                raise ValueError('retained replay exceeds lifetime interactions')
            if obj.train_episodes[domain] <= obj.capacity and actions != obj.train_actions[domain]:
                raise ValueError('untruncated replay does not match lifetime interactions')
        raw_last = state['last']
        try:
            last = None if raw_last is None else Receipt(**raw_last)
        except (TypeError, ValueError) as exc:
            raise ValueError('invalid receipt schema') from exc
        if next_id == 0:
            if last is not None:
                raise ValueError('unexpected receipt at empty cursor')
        else:
            if (not isinstance(last, Receipt) or last.episode_id != next_id - 1
                    or last.domain not in (0, 1) or type(last.learn) is not bool
                    or not 1 <= last.actions <= HORIZON):
                raise ValueError('invalid last receipt')
            if last.learn:
                if not obj.replay[last.domain]:
                    raise ValueError('missing last replay receipt')
                recent = obj.replay[last.domain][-1]
                if recent[0] != last.episode_id or hashlib.sha256(recent[1]).hexdigest() != last.digest:
                    raise ValueError('last replay receipt mismatch')
                if decode(recent[1]).actions.size != last.actions:
                    raise ValueError('last receipt action count mismatch')
            elif last.episode_id in ids or obj.eval_episodes[last.domain] == 0:
                raise ValueError('evaluation receipt in training replay')
        obj.next_id, obj.last = next_id, last
        obj.rng.setstate(state['rng'])
        return obj
