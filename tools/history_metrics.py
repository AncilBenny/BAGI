"""Matched public-history factorial metrics; no native or learning operations."""
from itertools import combinations

import torch

ARMS = ('mm', 'mf', 'fm', 'ff')


def summarize(probs, mask):
    """Probability tensors [episode,time,legal_action], mask [episode,time]."""
    if set(probs) != set(ARMS) or mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError('invalid factorial or mask')
    if not mask.any():
        return {'transitions': 0, 'episodes': 0}
    actions, margins = {}, {}
    for k in ARMS:
        p = probs[k]
        if p.ndim != 3 or p.shape[:2] != mask.shape or p.shape[-1] < 2:
            raise ValueError('invalid probabilities')
        if not torch.isfinite(p[mask]).all() or (p[mask] < 0).any():
            raise ValueError('invalid probabilities')
        torch.testing.assert_close(p[mask].sum(-1), torch.ones_like(p[mask].sum(-1)))
        top = p.topk(2, dim=-1).values
        actions[k] = p.argmax(-1)
        margins[k] = top[..., 0] - top[..., 1]
    counts = mask.sum(1)
    valid = counts > 0
    result = {'transitions': int(mask.sum()), 'episodes': int(valid.sum()),
              'arms': {}, 'pairs': {}}
    for k in ARMS:
        result['arms'][k] = {'mean_margin': float(margins[k][mask].double().mean()),
                             'low_margin_fraction': float((margins[k][mask] < .1).double().mean())}
    for a, b in combinations(ARMS, 2):
        disagree = (actions[a] != actions[b]) & mask
        confident = (margins[a] >= .5) & (margins[b] >= .5)
        result['pairs'][a+'_'+b] = {
            'disagreement': float(disagree.sum()/mask.sum()),
            'episode_balanced_disagreement': float((disagree.sum(1)[valid]/counts[valid]).mean()),
            'confident_disagreement': float((disagree & confident).sum()/mask.sum()),
            'mean_tv': float((.5*(probs[a]-probs[b]).abs().sum(-1))[mask].double().mean()),
        }
    return result
