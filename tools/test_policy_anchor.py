import pytest
import torch
from policy_anchor import masked_kl


def test_zero_and_direction():
    p = torch.tensor([[[[.8, .2, 0.]]]], requires_grad=True)
    q = p.detach().clone().requires_grad_()
    mask = torch.ones((1, 1), dtype=torch.bool)
    assert masked_kl(p, q, mask).item() == 0
    logits = torch.zeros(2, requires_grad=True)
    student = torch.cat((logits.softmax(0), torch.zeros(1))).reshape(1, 1, 1, 3)
    loss = masked_kl(p, student, mask)
    loss.backward()
    assert loss.item() > 0 and logits.grad[0] < 0 and logits.grad[1] > 0
    assert p.grad is None


def test_padding_and_support():
    p = torch.tensor([[[[.8, .2, 0.]], [[.2, .8, 0.]]]])
    q = p.clone()
    q[0, 1, 0] = torch.tensor([.9, .1, 0.])
    mask = torch.tensor([[True, False]])
    assert masked_kl(p, q, mask).item() == 0
    q[0, 0, 0] = torch.tensor([.7, .2, .1])
    with pytest.raises(ValueError, match='support'):
        masked_kl(p, q, mask)
    with pytest.raises(ValueError, match='mask'):
        masked_kl(p, q, ~torch.ones_like(mask))
