"""Draft pure budget contract for the next exploratory competence pilot.

No learner, environments, reserved splits, or execution are invoked here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Pilot:
    seeds: tuple = (151, 157, 163)
    budget: int = 32768
    block: int = 256
    interval: int = 8192
    updates: int = 64
    batch: int = 4
    eval_count: int = 40
    horizon: int = 100
    capacity: int = 256

    def __post_init__(self):
        if (not self.seeds or len(set(self.seeds)) != len(self.seeds)
                or min(self.budget, self.block, self.interval, self.updates,
                       self.batch, self.eval_count, self.horizon, self.capacity) < 1
                or self.budget % (2 * self.interval) or self.interval % self.block):
            raise ValueError('invalid matched competence budget')

    def streams(self, domain, index):
        if domain not in (0, 1) or not 0 <= index < len(self.seeds):
            raise ValueError('invalid family/model index')
        base = 85_000_000 + domain * 10_000_000 + index * 1_000_000
        return base, tuple(range(base + 500_000, base + 500_000 + self.eval_count))

    def totals(self, arms):
        fits = len(self.seeds) * 2 * arms
        return {'native_train_actions': fits * self.budget,
                'optimizer_updates': fits * (self.budget // self.block) * self.updates,
                'sampled_episodes': fits * (self.budget // self.block) * self.updates * self.batch,
                'evaluation_episodes': fits * (self.budget // self.interval + 1) * self.eval_count}


def block_limits(block, lengths, horizon=100):
    """Plan next episode limit from actual executed lengths, not requested lengths."""
    remaining = block
    for length in lengths:
        if type(length) is not int or not 1 <= length <= min(horizon, remaining):
            raise ValueError('invalid actual native interaction budget')
        remaining -= length
    return remaining, min(remaining, horizon)


def check_fit(pilot, domain, index, rows, cursor, update_count, replay_counts, curve):
    """Fail if actual native and monitor records do not match registered budget."""
    base, monitor = pilot.streams(domain, index)
    if [r['seed'] for r in rows] != list(range(base, cursor)):
        raise ValueError('native reset cursor mismatch')
    if any(r['domain'] != domain or not r['learn'] for r in rows):
        raise ValueError('wrong train family/mode')
    if sum(r['actions'] for r in rows) != pilot.budget:
        raise ValueError('native actions mismatch')
    blocks = pilot.budget // pilot.block
    if update_count != blocks * pilot.updates:
        raise ValueError('optimizer count mismatch')
    if replay_counts[domain] != update_count * pilot.batch or replay_counts[1 - domain] != 0:
        raise ValueError('replay episode count mismatch')
    if [p['train_actions'] for p in curve] != list(range(0, pilot.budget + 1, pilot.interval)):
        raise ValueError('monitor action grid mismatch')
    for point in curve:
        if tuple(r['seed'] for r in point['episodes']) != monitor:
            raise ValueError('monitor stream mismatch')
        if any(r['learn'] or r['domain'] != domain for r in point['episodes']):
            raise ValueError('wrong monitor family/mode')
        expected = sum(r['physical_success'] for r in point['episodes']) / pilot.eval_count
        if point['success'] != expected:
            raise ValueError('physical success mismatch')
    return True
