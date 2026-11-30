"""Frozen native factorial of archived AMAGO actor and encoder checkpoints."""
import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from amago_stability import ARCHIVE, read_state, require
from amago_swap_contract import ARMS, SLOTS, assemble, compare


def verify_archive(path):
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == ARCHIVE, 'archive hash')


def worker(args):
    from bagi.agents.amago_live_worker import Learner, fingerprint

    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        verify_archive(args.archive)
        with zipfile.ZipFile(args.archive) as z:
            enc, _ = read_state(z, args.domain, args.seed, args.encoder)
            actor, _ = read_state(z, args.domain, args.seed, args.actor)
        for state in (enc, actor):
            require(all(version(p) == v for p, v in state['versions'].items()), 'versions')
        learner = Learner(args.seed, args.output/'unused.pt', args.output/'unused.jsonl',
                          'original', profile='competence-v1')
        weights = assemble(enc['agent'], actor['agent'])
        learner.agent.load_state_dict(weights, strict=True)
        learner.agent.eval()
        digest = fingerprint(weights)
        require(fingerprint(learner.agent.state_dict()) == digest, 'assembly mismatch')
        for line in sys.stdin:
            request = json.loads(line)
            op = request['op']
            require(op in ('identity', 'status', 'begin', 'act', 'ack', 'finish'),
                    'frozen protocol forbids mutation')
            if op == 'identity':
                learner.boundary()
                result = {'model_digest': fingerprint(learner.agent.state_dict()),
                          'encoder': args.encoder, 'actor': args.actor}
            else:
                if op == 'begin':
                    require(request['learn'] is False and request['domain'] == args.domain,
                            'frozen family mismatch')
                result = learner.call(request)
            protocol.write(json.dumps(result, allow_nan=False)+'\n')
            protocol.flush()
        learner.boundary()
        require(fingerprint(learner.agent.state_dict()) == digest, 'model mutated')
        require(learner.updates == learner.target_updates == 0, 'unexpected update')
        require(sum(learner.ledger.train_actions) == 0, 'unexpected training')


def run(args):
    from bagi.agents.amago_competence_contract import Pilot
    from bagi.experiments.gate_a_amago_competence import write_row
    from bagi.experiments.gate_a_amago_live import Client, episode
    from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
    from bagi.workshop_runtime import source_revision

    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source == {'commit': os.environ['GITHUB_SHA'], 'tracked_worktree_dirty': False},
            'execution source')
    require(versions == VERSIONS, 'native dependency versions')
    verify_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    p = Pilot()
    results = []
    manifest = {'source': source, 'archive_sha256': ARCHIVE, 'versions': versions,
                'kind': 'frozen_actor_encoder_factorial', 'scientific_pass': False}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (zipfile.ZipFile(args.archive) as z, (args.output/'results.jsonl').open('x') as log):
        for domain in (0, 1):
            for index, seed in enumerate(p.seeds):
                _, seeds = p.streams(domain, index)
                history = list(map(json.loads, z.read(
                    f'amago-{domain}-{seed}/monitor.jsonl').splitlines()))
                anchors = dict(zip(SLOTS, (history[2], history[4])))
                require([anchors[k]['train_actions'] for k in SLOTS] == [16384, 32768],
                        'historical checkpoint monitor mismatch')
                for enc, actor in ARMS:
                    out = args.output/f'{domain}-{seed}-{enc}-{actor}'
                    out.mkdir()
                    client = Client.__new__(Client)
                    command = [args.learner_python, str(Path(__file__).resolve()),
                               str(args.archive), str(out), '--worker', '--domain', str(domain),
                               '--seed', str(seed), '--encoder', enc, '--actor', actor]
                    client.proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                                   stdout=subprocess.PIPE, text=True)
                    try:
                        identity = client.call('identity')
                        before = client.call('status')
                        rows = []
                        with ((out/'native_trace.jsonl').open('x') as trace,
                              (out/'episodes.jsonl').open('x') as ep_log):
                            for reset in seeds:
                                row = episode(client, domain, False, out, trace,
                                              reset_seed=reset, retry=False, retain_packet=False)
                                write_row(ep_log, row)
                                rows.append(row)
                        after = client.call('status')
                        require(identity == client.call('identity'), 'model changed')
                        require(before['training_digest'] == after['training_digest'],
                                'training state changed')
                        require(sum(after['train_actions']) == after['updates']
                                == after['target_updates'] == 0, 'unexpected training')
                        require(after['eval_episodes'][domain] == len(rows)
                                and after['eval_actions'][domain] == sum(r['actions'] for r in rows),
                                'evaluation budget')
                        archived = anchors[enc]['episodes'] if enc == actor else None
                        result = compare(rows, archived, seeds, domain)
                        result.update(domain=domain, seed=seed, encoder=enc, actor=actor,
                                      identity=identity)
                        results.append(result)
                        write_row(log, result)
                    finally:
                        client.close()
                    print(json.dumps(result), flush=True)
    require(len(results) == 24 and sum(r['episodes'] for r in results) == 960, 'full budget')
    summary = {**manifest, 'results': results, 'actual_training_actions': 0,
               'actual_optimizer_updates': 0, 'actual_target_updates': 0,
               'actual_evaluation_episodes': sum(r['episodes'] for r in results),
               'actual_evaluation_actions': sum(r['actions'] for r in results),
               'historical_anchors_exact': all(r.get('historical_exact', 40) == 40
                                               for r in results)}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--learner-python')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--domain', type=int, choices=(0, 1))
    parser.add_argument('--seed', type=int, choices=(151, 157, 163))
    parser.add_argument('--encoder', choices=SLOTS)
    parser.add_argument('--actor', choices=SLOTS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        run(args)
