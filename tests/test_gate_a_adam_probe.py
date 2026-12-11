"""Check analytic Adam direction against real Adam on synthetic parameters."""
import pytest

pytest.importorskip("torchrl")


@pytest.mark.parametrize("reset", [False, True])
def test_adam_direction(reset):
    import torch

    from bagi.experiments.gate_a_adam_probe import adam_direction

    p = torch.nn.Parameter(torch.tensor([1., -2., .5], dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=.0003)
    for _ in range(3):
        p.grad = torch.tensor([.5, -.1, .3], dtype=p.dtype)
        opt.step()
    grad = torch.tensor([-.7, .2, .9], dtype=p.dtype)
    before = p.detach().clone()
    state = {k: v.clone() for k, v in opt.state[p].items()}
    predicted = adam_direction(opt, [grad], reset=reset)
    assert torch.equal(before, p)
    assert all(torch.equal(v, opt.state[p][k]) for k, v in state.items())
    if reset:
        opt = torch.optim.Adam([p], lr=.0003)
    p.grad = grad
    opt.step()
    assert torch.allclose(predicted, p.detach() - before, atol=1e-12, rtol=1e-8)\n    if reset:\n        assert torch.dot(grad, predicted) < 0
