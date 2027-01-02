"""Inference-mode and state-invariance guard for read-only module diagnostics."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


def _same_state(module: nn.Module, snapshot: dict[str, torch.Tensor]) -> bool:
    current = module.state_dict()
    return current.keys() == snapshot.keys() and all(
        torch.is_tensor(current[key]) and torch.equal(current[key], value)
        for key, value in snapshot.items()
    )


def _same_buffers(
    module: nn.Module,
    references: dict[str, torch.Tensor | None],
    snapshots: dict[str, torch.Tensor | None],
) -> bool:
    if module._buffers.keys() != references.keys():
        return False
    for name, reference in references.items():
        current = module._buffers[name]
        if current is not reference:
            return False
        prior = snapshots[name]
        if prior is None:
            if current is not None:
                return False
        elif current is None or not torch.equal(current, prior):
            return False
    return True


@contextmanager
def assert_readonly_modules(*roots: nn.Module) -> Iterator[None]:
    """Run diagnostics in eval mode; restore and reject all module-state mutation.

    Parameters, persistent and non-persistent buffers, existing gradients, module
    training flags and Torch CPU/CUDA RNG states are protected. Python and NumPy
    process-global RNG states are not protected. This is a caller-side guard,
    not a replay/optimizer guard; callers must separately snapshot those non-module
    states.
    """
    modules: list[nn.Module] = []
    seen_modules: set[int] = set()
    for root in roots:
        if not isinstance(root, nn.Module):
            raise TypeError("Read-only roots must be torch modules")
        for module in root.modules():
            if id(module) not in seen_modules:
                modules.append(module)
                seen_modules.add(id(module))

    state = {
        id(root): (root, {k: v.detach().clone() for k, v in root.state_dict().items()})
        for root in roots
    }
    buffers = [
        (
            module,
            dict(module._buffers),
            {
                name: None if value is None else value.detach().clone()
                for name, value in module._buffers.items()
            },
        )
        for module in modules
    ]
    flags = [(module, module.training) for module in modules]
    parameters = []
    seen_parameters: set[int] = set()
    for module in modules:
        for parameter in module.parameters(recurse=False):
            if id(parameter) not in seen_parameters:
                parameters.append((parameter, None if parameter.grad is None
                                   else parameter.grad.detach().clone()))
                seen_parameters.add(id(parameter))
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = (torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() and torch.cuda.is_initialized() else None)

    for module in modules:
        module.training = False

    body_failed = False
    try:
        yield
    except BaseException:
        body_failed = True
        raise
    finally:
        changed = any(not _same_state(root, snapshot) for root, snapshot in state.values())
        changed = changed or any(
            not _same_buffers(module, references, snapshots)
            for module, references, snapshots in buffers
        )
        changed = changed or any(
            (parameter.grad is None) != (prior is None)
            or (prior is not None and not torch.equal(parameter.grad, prior))
            for parameter, prior in parameters
        )
        changed = changed or not torch.equal(torch.random.get_rng_state(), cpu_rng)
        if cuda_rng is not None:
            changed = changed or any(
                not torch.equal(current, prior)
                for current, prior in zip(torch.cuda.get_rng_state_all(), cuda_rng, strict=True)
            )

        if changed:
            for module, references, snapshots in buffers:
                module._buffers.clear()
                module._buffers.update(references)
                with torch.no_grad():
                    for name, original in references.items():
                        prior = snapshots[name]
                        if original is not None and prior is not None:
                            original.copy_(prior)
            for root, snapshot in state.values():
                if not _same_state(root, snapshot):
                    root.load_state_dict(snapshot, strict=True)
            for parameter, prior in parameters:
                if prior is None:
                    parameter.grad = None
                elif parameter.grad is None or not torch.equal(parameter.grad, prior):
                    parameter.grad = prior.clone()
        for module, training in flags:
            module.training = training
        if not torch.equal(torch.random.get_rng_state(), cpu_rng):
            torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if changed and not body_failed:
            raise RuntimeError("Read-only diagnostic mutated module state, gradients or RNG")
