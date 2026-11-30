import pytest

pytest.importorskip("torchrl")


def test_temporary_parameter_restore_even_on_failure():
    import torch

    from bagi.experiments.gate_a_projection_probe import perturb

    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    initial = p.detach().clone()
    loss, actual = perturb((p,), torch.tensor([.5, -.5]), lambda: float(p.square().sum()))
    assert loss == pytest.approx(6.5)
    assert torch.equal(actual, torch.tensor([.5, -.5]))
    assert torch.equal(p, initial)

    def fail():
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError, match="test failure"):
        perturb((p,), torch.tensor([.5, -.5]), fail)
    assert torch.equal(p, initial)
