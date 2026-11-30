"""Read-only exact AMAGO checkpoint diagnostic; no environment or optimizer steps."""
import argparse
import hashlib
import io
import json
import os
import zipfile
from importlib.metadata import version
from pathlib import Path

import torch

SOURCE = '52a357c4626c897a4781072133fd3fab245d61ba'
ARCHIVE = '88fdab1e478d033e8dd798a9277a50bbc46bbe5ad39683dcecb23eb1be44454d'
UPSTREAM = '54c25ab6da9371614c47352f569a56c0fe938d3b'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_state(z, domain, seed, slot):
    root = f'amago-{domain}-{seed}/'
    row, = [r for r in map(json.loads, z.read(root+'checkpoints.jsonl').splitlines())
            if r['slot'] == slot]
    raw = z.read(root+slot+'.pt')
    require(hashlib.sha256(raw).hexdigest() == row['sha256'], 'checkpoint hash')
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    updates = 4096 if slot == 'midpoint' else 8192
    require(state['source'] == SOURCE and state['seed'] == seed
            and state['profile'] == 'competence-v1', 'checkpoint identity')
    require(state['updates'] == state['target_updates'] == updates
            and state['ledger']['train_actions'][domain] == updates*4, 'budget')
    require(state['training_digest'] == row['status']['training_digest'], 'state digest')
    entries = state['ledger']['replay'][domain]
    pool = dict(entries)
    require(len(pool) == len(entries) == 256 and not state['ledger']['replay'][1-domain],
            'replay identity')
    return state, pool


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    den = a.norm()*b.norm()
    return float(a.dot(b)/den) if den else None


def delta(g, state, group):
    require(group['weight_decay'] == 0 and not group['amsgrad'] and not group['maximize'],
            'unsupported Adam')
    b1, b2 = group['betas']
    t = int(state['step'])+1
    m = b1*state['exp_avg']+(1-b1)*g
    v = b2*state['exp_avg_sq']+(1-b2)*g.square()
    return -group['lr']*(m/(1-b1**t))/((v/(1-b2**t)).sqrt()+group['eps'])


def flatten(xs):
    return torch.cat([x.flatten() for x in xs])


def gradients(agent, state, batch):
    params = list(agent.trainable_params)
    names = {id(p): n for n, p in agent.named_parameters()}
    group, = state['optimizer']['param_groups']
    require(len(params) == len(group['params']) == 28, 'parameter count')
    # Loading maps saved optimizer IDs to the actual upstream parameter order.
    opt = torch.optim.Adam(params, lr=0.0003)
    opt.load_state_dict(state['optimizer'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261130)
        agent.train()
        loss = agent(batch, log_step=False)
        a = agent.update_info['Actor Loss']
        c = agent.critic_loss_weight*agent.update_info['Critic Loss']
        torch.testing.assert_close(loss, a+c)
        ga = torch.autograd.grad(a, params, retain_graph=True, allow_unused=True)
        gc = torch.autograd.grad(c, params, retain_graph=True, allow_unused=True)
        gt = torch.autograd.grad(loss, params)
    ga = [torch.zeros_like(p) if g is None else g for p, g in zip(params, ga)]
    gc = [torch.zeros_like(p) if g is None else g for p, g in zip(params, gc)]
    for x, y, z in zip(ga, gc, gt):
        torch.testing.assert_close(x+y, z, atol=1e-6, rtol=1e-4)
    ds = [delta(g, opt.state[p], group) for p, g in zip(params, gt)]
    groups = {}
    for prefix in ('all', 'tstep_encoder', 'traj_encoder', 'actor', 'critics'):
        ids = [i for i, p in enumerate(params)
               if prefix == 'all' or names[id(p)].startswith(prefix+'.')]
        x, y, d = [flatten([v[i] for i in ids]) for v in (ga, gc, ds)]
        groups[prefix] = {'actor_critic_cosine': cosine(x, y),
                          'actor_descent_cosine': cosine(-x, d),
                          'critic_descent_cosine': cosine(-y, d),
                          'total_descent_cosine': cosine(-x-y, d),
                          'gradient_norm': float((x+y).norm()),
                          'hypothetical_update_norm': float(d.norm())}
    return {'loss': float(loss.detach()), 'groups': groups}


def run(path):
    from bagi.agents.amago_episode_bridge import decode
    from bagi.agents.amago_live_worker import collate, fingerprint, make_agent

    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == ARCHIVE, 'archive hash')
    torch.set_num_threads(1)
    rows = []
    with zipfile.ZipFile(path) as z:
        for domain in (0, 1):
            for seed in (151, 157, 163):
                states, pools, agents = {}, {}, {}
                for slot in ('midpoint', 'final'):
                    s, pool = read_state(z, domain, seed, slot)
                    require(all(version(p) == v for p, v in s['versions'].items()), 'versions')
                    states[slot], pools[slot] = s, pool
                    agent = make_agent('competence-v1').eval()
                    agent.load_state_dict(s['agent'], strict=True)
                    agents[slot] = agent
                before = {k: fingerprint(v.state_dict()) for k, v in agents.items()}
                for pool_name, pool in pools.items():
                    sums = {a+'_'+b: 0.0 for a in agents for b in agents}
                    ids = sorted(pool)
                    count = 0
                    with torch.no_grad():
                        for start in range(0, len(ids), 32):
                            packets = [pool[i] for i in ids[start:start+32]]
                            require(all(decode(p).domain == domain for p in packets), 'domain')
                            batch = collate(packets)
                            mask = ~((batch.rl2s == 4).all(-1))[:, 1:]
                            count += int(mask.sum())
                            for enc, agent in agents.items():
                                o = agent.tstep_encoder(batch.obs, batch.rl2s)
                                h, _ = agent.traj_encoder(o, time_idxs=batch.time_idxs)
                                for head, other in agents.items():
                                    p = other.actor(h, straight_from_obs={
                                        'action_mask': batch.obs['action_mask']})
                                    sums[enc+'_'+head] += float(p.entropy()[:, :-1][mask].sum())
                    require(all(before[k] == fingerprint(v.state_dict())
                                for k, v in agents.items()), 'eval mutated state')
                    sample = sorted(pool, key=lambda i: hashlib.sha256(
                        f'BAGI-stability-v1:{i}'.encode()).digest())[:4]
                    batch = collate([pool[i] for i in sample])
                    grads = {}
                    for slot, state in states.items():
                        clone = make_agent('competence-v1')
                        clone.load_state_dict(state['agent'], strict=True)
                        grads[slot] = gradients(clone, state, batch)
                    rows.append({'domain': domain, 'seed': seed, 'pool': pool_name,
                                 'transitions': count, 'sample_ids': sample,
                                 'entropy': {k: v/count for k, v in sums.items()},
                                 'gradients': grads})
    return {'archive_sha256': ARCHIVE, 'checkpoint_source': SOURCE, 'upstream': UPSTREAM,
            'execution_source': os.environ['GITHUB_SHA'], 'rows': rows,
            'actual_native_actions': 0, 'actual_optimizer_updates': 0,
            'actual_target_updates': 0, 'scientific_pass': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.archive)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
