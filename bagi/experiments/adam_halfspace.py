"""Euclidean projection of an Adam descent direction onto two task halfspaces."""
import torch


def project_descent(direction, a, b):
    """Return closest feasible direction: g dot d >= 0 for each nonzero gradient."""
    if direction.ndim != 1 or a.shape != direction.shape or b.shape != direction.shape:
        raise ValueError("Expected equal flat vectors")
    d, a, b = (v.detach().double() for v in (direction, a, b))
    if not all(torch.isfinite(v).all() for v in (d, a, b)):
        raise ValueError("Nonfinite direction or gradient")
    normals = [g / g.norm() for g in (a, b) if float(g.norm()) > 0]
    if not normals:
        return direction.detach().clone()
    g = torch.stack(normals)
    tolerance = 1e-12 * max(float(d.norm()), 1e-30)
    if bool((g @ d >= 0).all()):
        return direction.detach().clone()
    candidates = [torch.zeros_like(d)]
    candidates.extend(d - (n @ d) * n for n in normals)
    if len(normals) == 2:
        _, singular, vh = torch.linalg.svd(g, full_matrices=False)
        basis = vh[singular > 1e-14]
        candidates.append(d - basis.T @ (basis @ d))
    feasible = [x for x in candidates if bool((g @ x >= -tolerance).all())]
    result = min(feasible, key=lambda x: float((x - d).square().sum()))
    return result.to(direction.dtype)
