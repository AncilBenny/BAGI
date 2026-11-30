"""Pure contracts for frozen actor/encoder factorial evaluation."""
from itertools import product

SLOTS = ('midpoint', 'final')
ARMS = tuple(product(SLOTS, repeat=2))


def assemble(encoder, actor):
    if encoder.keys() != actor.keys():
        raise ValueError('checkpoint key mismatch')
    keys = [k for k in encoder if k.startswith('actor.')]
    if not keys:
        raise ValueError('missing actor')
    for k in encoder:
        if encoder[k].shape != actor[k].shape or encoder[k].dtype != actor[k].dtype:
            raise ValueError('checkpoint tensor mismatch')
    return {k: actor[k] if k in keys else v for k, v in encoder.items()}


def compare(rows, archived, seeds, domain):
    if [r['seed'] for r in rows] != list(seeds):
        raise ValueError('reset stream mismatch')
    if any(r['learn'] or r['domain'] != domain or not 1 <= r['actions'] <= 100
           for r in rows):
        raise ValueError('invalid evaluation row')
    result = {'success': sum(r['physical_success'] for r in rows)/len(rows),
              'actions': sum(r['actions'] for r in rows), 'episodes': len(rows)}
    if archived is not None:
        if [r['seed'] for r in archived] != list(seeds):
            raise ValueError('archive reset mismatch')
        fields = ('actions', 'physical_success', 'action_sha256', 'digest')
        result['historical_exact'] = sum(
            all(a[k] == b[k] for k in fields) for a, b in zip(rows, archived))
    return result
