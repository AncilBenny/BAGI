"""Matched fresh-prefix AMAGO midpoint policy-anchor mechanism pilot."""
import argparse
import contextlib
import copy
import json
import os
import subprocess
import sys
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

from policy_anchor import anchored_forward


def worker(args):
    from bagi.agents.amago_live_worker import Learner, fingerprint

    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        learner = Learner(args.seed, args.checkpoint, args.events, 'restored',
                          resume=True, profile='competence-v1')
        teacher = copy.deepcopy(learner.agent).eval().requires_grad_(False)
        identity = fingerprint(teacher.state_dict())
        learner.event('anchor_reference', digest=identity, update=learner.updates)
        original = learner.agent.forward

        def record(kl, transitions, episodes, base):
            learner.event('anchor_forward', update=learner.updates+1, kl=kl,
                          transitions=transitions, episodes=episodes, base_loss=base)

        learner.agent.forward = partial(anchored_forward, learner.agent, teacher, original,
                                        record=record)
        for line in sys.stdin:
            req = json.loads(line)
            result = learner.call(req)
            protocol.write(json.dumps(result, allow_nan=False)+'\n')
            protocol.flush()
        learner.boundary()
        if fingerprint(teacher.state_dict()) != identity:
            raise ValueError('frozen policy reference changed')
        learner.event('anchor_verified', digest=identity, update=learner.updates)


def run(args):
    from bagi.agents.amago_competence_contract import Pilot, check_fit
    from bagi.experiments.gate_a_amago_competence import fit, require, write_row
    from bagi.experiments.gate_a_amago_live import Client, episode
    from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
    from bagi.workshop_runtime import source_revision

    class AnchorClient(Client):
        def __init__(self, python, checkpoint, events, *, resume=False, seed=151,
                     profile='competence-v1'):
            if not resume:
                super().__init__(python, checkpoint, events, seed=seed, profile=profile)
                return
            require(profile == 'competence-v1', 'profile mismatch')
            command = [str(python), str(Path(__file__).resolve()), '--worker', '--seed', str(seed),
                       '--checkpoint', str(checkpoint), '--events', str(events)]
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         text=True, encoding='utf-8', env=os.environ.copy())

    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source == {'commit': os.environ['GITHUB_SHA'], 'tracked_worktree_dirty': False},
            'execution source')
    require(versions == VERSIONS, 'native versions')
    p = (Pilot(seeds=(151,), budget=16, block=8, interval=8, updates=2, eval_count=1)
         if args.smoke else Pilot())
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    manifest = {'source': source, 'versions': versions, 'config': asdict(p),
                'kind': 'amago_midpoint_policy_anchor', 'smoke': args.smoke,
                'anchor_kl_weight': 1.0, 'scientific_pass': False}
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    results = []
    with (root/'results.jsonl').open('x') as log:
        for domain in (0, 1):
            for index, seed in enumerate(p.seeds):
                base, monitor = p.streams(domain, index)
                if args.smoke:
                    base = 1900003000+domain*1000
                    monitor = (base+500,)
                pair = []
                for arm, client in (('control', Client), ('anchor', AnchorClient)):
                    out = root/f'{domain}-{seed}-{arm}'
                    result = fit(args.learner_python, out, domain, seed, p, base, monitor,
                                 client_type=client, episode=episode)
                    rows = list(map(json.loads, (out/'episodes.jsonl').read_text().splitlines()))
                    if not args.smoke:
                        check_fit(p, domain, index, [r for r in rows if r['learn']],
                                  result['next_reset_seed'], result['optimizer_updates'],
                                  result['sampled_episodes'], result['curve'])
                    checkpoints = list(map(json.loads, (out/'checkpoints.jsonl').read_text().splitlines()))
                    mid = checkpoints[0]['status']['training_digest']
                    events = list(map(json.loads, (out/'worker_events.jsonl').read_text().splitlines()))
                    extra = [e for e in events if e['kind'] == 'anchor_forward']
                    refs = [e for e in events if e['kind'] == 'anchor_reference']
                    verified = [e for e in events if e['kind'] == 'anchor_verified']
                    half = result['optimizer_updates']//2
                    if arm == 'anchor':
                        require(len(refs) == len(verified) == 1 and refs[0]['update'] == half
                                and verified[0]['update'] == 2*half
                                and refs[0]['digest'] == verified[0]['digest'], 'reference state')
                        require([e['update'] for e in extra] == list(range(half+1, 2*half+1)),
                                'anchor update accounting')
                        require(all(e['episodes'] == p.batch and e['transitions'] > 0 for e in extra),
                                'anchor replay accounting')
                        require(sum(e['transitions'] for e in extra) ==
                                result['replay_presentations'] -
                                sum(checkpoints[0]['status']['replay_transitions']),
                                'anchor transition reconciliation')
                    else:
                        require(not extra and not refs and not verified, 'control anchor leakage')
                    result.update(arm=arm, midpoint_training_digest=mid,
                                  anchor_reference=refs[0]['digest'] if refs else None,
                                  anchor_episode_presentations=sum(e['episodes'] for e in extra),
                                  anchor_transition_presentations=sum(e['transitions'] for e in extra))
                    pair.append(result)
                    results.append(result)
                    write_row(log, result)
                require(pair[0]['midpoint_training_digest'] == pair[1]['midpoint_training_digest'],
                        'live matched midpoint state diverged')
                require(pair[0]['curve'][:len(pair[0]['curve'])//2+1]
                        == pair[1]['curve'][:len(pair[1]['curve'])//2+1], 'live prefix monitor divergence')
    totals = {k: sum(r[k] for r in results) for k in ('training_actions', 'optimizer_updates',
              'evaluation_actions', 'evaluation_episodes', 'replay_presentations',
              'anchor_episode_presentations', 'anchor_transition_presentations')}
    expected = p.totals(2)
    require(totals['training_actions'] == expected['native_train_actions']
            and totals['optimizer_updates'] == expected['optimizer_updates']
            and totals['evaluation_episodes'] == expected['evaluation_episodes'], 'total budget')
    summary = {**manifest, 'results': results, 'totals': totals}
    (root/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--learner-python')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--events')
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        run(args)
