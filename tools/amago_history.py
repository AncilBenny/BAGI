"""Source-bound exact AMAGO common-history factorial on retained training replay."""
import argparse
import hashlib
import json
import os
import zipfile
from importlib.metadata import version
from pathlib import Path

import torch
from amago_stability import ARCHIVE, SOURCE, UPSTREAM, read_state, require
from history_metrics import ARMS, summarize


def analyze(agents, pool, domain):
    from bagi.agents.amago_episode_bridge import decode
    from bagi.agents.amago_live_worker import collate, fingerprint

    ids = sorted(pool)
    legal = 7 if domain == 0 else 2
    parts = {k: [] for k in ARMS}
    masks = []
    before = {k: fingerprint(v.state_dict()) for k, v in agents.items()}
    with torch.no_grad():
        for start in range(0, len(ids), 32):
            packets = [pool[i] for i in ids[start:start+32]]
            require(all(decode(p).domain == domain for p in packets), 'domain mismatch')
            batch = collate(packets)
            mask = ~((batch.rl2s == 4).all(-1))[:, 1:]
            masks.append(torch.nn.functional.pad(mask, (0, 100-mask.shape[1])))
            for enc, agent in agents.items():
                emb = agent.tstep_encoder(batch.obs, batch.rl2s)
                h, _ = agent.traj_encoder(emb, time_idxs=batch.time_idxs)
                for actor, other in agents.items():
                    dist = other.actor(h, straight_from_obs={
                        'action_mask': batch.obs['action_mask']})
                    p = dist.probs[:, :-1, 0, :legal]
                    require(p.shape[:2] == mask.shape, 'policy shape mismatch')
                    parts[enc+actor].append(
                        torch.nn.functional.pad(p, (0, 0, 0, 100-p.shape[1])))
    require(all(before[k] == fingerprint(v.state_dict())
                for k, v in agents.items()), 'frozen model mutated')
    probs = {k: torch.cat(v) for k, v in parts.items()}
    mask = torch.cat(masks)
    t = torch.arange(100)[None, :]
    last = mask.sum(1, keepdim=True)-1
    strata = {'all': mask, 'first10': mask & (t < 10),
              'after10': mask & (t >= 10), 'last5': mask & (t >= last-4)}
    return {k: summarize(probs, m) for k, m in strata.items()}


def run(path):
    from bagi.agents.amago_live_worker import make_agent

    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == ARCHIVE, 'archive hash')
    torch.set_num_threads(1)
    rows = []
    with zipfile.ZipFile(path) as z:
        for domain in (0, 1):
            for seed in (151, 157, 163):
                pools, agents = {}, {}
                for slot in ('midpoint', 'final'):
                    state, pool = read_state(z, domain, seed, slot)
                    require(all(version(p) == v for p, v in state['versions'].items()), 'versions')
                    agent = make_agent('competence-v1').eval()
                    agent.load_state_dict(state['agent'], strict=True)
                    agents[slot[0]] = agent
                    pools[slot] = pool
                for name, pool in pools.items():
                    rows.append({'domain': domain, 'seed': seed, 'pool': name,
                                 'strata': analyze(agents, pool, domain)})
    count = sum(r['strata']['all']['transitions'] for r in rows)
    require(len(rows) == 12 and count == 107301, 'archived transition coverage')
    return {'execution_source': os.environ['GITHUB_SHA'], 'checkpoint_source': SOURCE,
            'upstream': UPSTREAM, 'archive_sha256': ARCHIVE, 'rows': rows,
            'archived_transitions': count, 'encoder_presentations': 2*count,
            'head_presentations': 4*count, 'actual_native_actions': 0,
            'actual_optimizer_updates': 0, 'actual_target_updates': 0,
            'scientific_pass': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.archive)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
