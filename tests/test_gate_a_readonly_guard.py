"""Contract tests for read-only diagnostic module-state protection."""
import pytest

torch = pytest.importorskip("torch")

from bagi.experiments.gate_a_readonly_guard import assert_readonly_modules


def test_nonpersistent_buffer_mutation_is_restored_and_rejected():
    module = torch.nn.Module()
    module.register_buffer("scratch", torch.tensor([1.0, 2.0]), persistent=False)
    original = module.scratch

    with pytest.raises(RuntimeError, match="mutated module state"):
        with assert_readonly_modules(module):
            module.scratch.add_(3.0)

    assert module.scratch is original
    assert torch.equal(module.scratch, torch.tensor([1.0, 2.0]))


def test_nonpersistent_buffer_registration_is_restored_and_rejected():
    module = torch.nn.Module()
    module.register_buffer("scratch", torch.tensor([1.0]), persistent=False)

    with pytest.raises(RuntimeError, match="mutated module state"):
        with assert_readonly_modules(module):
            module.register_buffer("temporary", torch.tensor([2.0]), persistent=False)

    assert set(module._buffers) == {"scratch"}
    assert torch.equal(module.scratch, torch.tensor([1.0]))


def test_nonpersistent_buffer_mutation_is_restored_when_body_raises():
    module = torch.nn.Module()
    module.register_buffer("scratch", torch.tensor([1.0]), persistent=False)

    with pytest.raises(ValueError, match="diagnostic failed"):
        with assert_readonly_modules(module):
            module.scratch.zero_()
            raise ValueError("diagnostic failed")

    assert torch.equal(module.scratch, torch.tensor([1.0]))
