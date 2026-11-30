import torch

from amago_stability import cosine, delta


def test_adam_matches_torch():
    p = torch.nn.Parameter(torch.tensor([1., -2.]))
    opt = torch.optim.Adam([p], lr=.0003)
    p.grad = torch.tensor([.2, -.7])
    opt.step()
    g = torch.tensor([-.4, .1])
    predicted = delta(g, opt.state[p], opt.param_groups[0])
    before = p.detach().clone()
    p.grad = g
    opt.step()
    torch.testing.assert_close(p.detach()-before, predicted, atol=1e-7, rtol=1e-3)


def test_cosine():
    a = torch.tensor([1., 2.])
    assert abs(cosine(a, -a)+1) < 1e-12
    assert cosine(a, a*0) is None
