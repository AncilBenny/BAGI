import pytest
import torch

from bagi.experiments.adam_halfspace import project_descent


def t(values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.mark.parametrize("d,a,b,expected", [
    ([1, 2], [1, 0], [0, 1], [1, 2]),
    ([-1, 2], [1, 0], [0, 1], [0, 2]),
    ([-1, -2], [1, 0], [0, 1], [0, 0]),
    ([3, 2], [1, 0], [-1, 0], [0, 2]),
    ([-3, 2], [0, 0], [1, 0], [0, 2]),
    ([-3, 2], [0, 0], [0, 0], [-3, 2]),
])
def test_projection(d, a, b, expected):
    assert torch.allclose(project_descent(t(d), t(a), t(b)), t(expected), atol=1e-12)


def test_random_feasible_nonexpansive():
    gen = torch.Generator().manual_seed(221)
    for _ in range(100):
        d, a, b = torch.randn(3, 20, generator=gen, dtype=torch.float64)
        p = project_descent(d, a, b)
        assert a @ p >= -1e-10 and b @ p >= -1e-10
        assert p.norm() <= d.norm() + 1e-10
        assert torch.allclose(project_descent(p, a, b), p, atol=1e-10)


def test_invalid():
    with pytest.raises(ValueError):
        project_descent(t([float("nan")]), t([1]), t([1]))
