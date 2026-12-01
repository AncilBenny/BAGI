"""Source-bound unchanged DQN acquisition with diagnostic checkpoint retention."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path


def signature(agent):
    import torch

    from bagi.agents.amago_live_worker import fingerprint

    learner = agent.learner
    state = [learner.loss.state_dict(), learner.optimizer.state_dict(),
             learner.rng.getstate(), [g.get_state() for g in learner.generators],
             torch.get_rng_state(), learner.training_actions, learner.updates,
             learner.presentations, learner.episodes, list(map(len, learner.replay)),
             learner.last_samples]
    return fingerprint(state), agent.runtime.snapshot()


def capture(agent, output, domain, seed, arm, point, *, state_signature=signature):
    """Retain a complete boundary without performing a restore, sample or update."""
    steps = point['train_actions']
    name = f'monitor-{domain}-{seed}-{arm}-{steps}'
    before = state_signature(agent)
    digests = agent.checkpoint(output / name, restore=False)
    if state_signature(agent) != before:
        raise RuntimeError('diagnostic checkpoint mutated training state')
    if not digests or 'learner/state.pt' not in digests:
        raise RuntimeError('incomplete monitor checkpoint')
    record = {'domain': domain, 'seed': seed, 'arm': arm, 'train_actions': steps,
              'success': point['success'], 'directory': name, 'digests': digests}
    with (output / 'monitor-checkpoints.jsonl').open('a') as handle:
        handle.write(json.dumps(record, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    return record


def run(output, *, smoke=False):
    from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
    from bagi.experiments.gate_a_replay_competence import run as fit
    from bagi.workshop_runtime import source_revision

    source = source_revision()
    if source != {'commit': os.environ['GITHUB_SHA'], 'tracked_worktree_dirty': False}:
        raise RuntimeError('require exact clean source')
    if {p: version(p) for p in VERSIONS} != VERSIONS:
        raise RuntimeError('native versions mismatch')
    seeds = (151,) if smoke else (151, 157, 163)
    budget, block, interval, updates, count = (32, 8, 8, 2, 1) if smoke else (
        32768, 256, 8192, 64, 40)
    base = 1_900_009_000 if smoke else 85_000_000
    rows = []

    def hook(agent, root, domain, seed, arm, point):
        if point['train_actions'] < budget:
            rows.append(capture(agent, root, domain, seed, arm, point))

    summary = fit(output, seeds=seeds, budget=budget, interval=interval, block=block,
                  updates_per_block=updates, eval_count=count, arms=('failure_weighted',),
                  domains=(0, 1), monitor_hook=hook, seed_base=base)
    expected = {(d, s, t) for d in (0, 1) for s in seeds for t in range(0, budget, interval)}
    actual = {(r['domain'], r['seed'], r['train_actions']) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise RuntimeError('monitor checkpoint coverage mismatch')
    fits = 2 * len(seeds)
    if (summary['actual_training_actions'] != fits * budget
            or summary['actual_optimizer_updates'] != fits * budget // block * updates
            or summary['actual_evaluation_episodes'] != fits * (budget // interval + 1) * count):
        raise RuntimeError('diagnostic budget mismatch')
    (output / 'diagnostic.json').write_text(json.dumps({
        'source': source, 'kind': 'dqn_acquisition_snapshot_diagnostic', 'smoke': smoke,
        'seed_base': base, 'scientific_pass': False, 'snapshots': rows,
        'actual_training_actions': summary['actual_training_actions'],
        'actual_optimizer_updates': summary['actual_optimizer_updates'],
        'actual_evaluation_actions': summary['actual_evaluation_actions'],
        'actual_evaluation_episodes': summary['actual_evaluation_episodes'],
        'actual_replay_presentations': summary['actual_replay_presentations'],
    }, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.output, smoke=args.smoke)
