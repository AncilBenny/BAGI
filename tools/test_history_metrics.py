import pytest
import torch
from history_metrics import ARMS, summarize


def test_paired_and_episode_balanced():
    p = torch.tensor([[[.9, .1], [.9, .1]], [[.9, .1], [.9, .1]]])
    q = p.clone()
    q[1, 0] = torch.tensor([.1, .9])
    mask = torch.tensor([[True, True], [True, False]])
    r = summarize({k: q if k == 'ff' else p for k in ARMS}, mask)
    assert r['transitions'] == 3 and r['episodes'] == 2
    assert r['pairs']['mm_ff']['disagreement'] == pytest.approx(1/3)
    assert r['pairs']['mm_ff']['episode_balanced_disagreement'] == .5
    assert r['pairs']['mm_ff']['confident_disagreement'] == pytest.approx(1/3)
    assert r['pairs']['mm_mf']['disagreement'] == 0


def test_empty_and_invalid():
    mask = torch.zeros((1, 1), dtype=torch.bool)
    assert summarize(dict.fromkeys(ARMS, None), mask)['transitions'] == 0
    p = torch.tensor([[[.7, .7]]])
    with pytest.raises(AssertionError):
        summarize(dict.fromkeys(ARMS, p), ~mask)
