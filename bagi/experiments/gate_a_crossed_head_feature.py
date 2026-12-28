"""Pure crossed online/target Q-head × recurrent-feature diagnostics.

The caller must supply verified, identical replay histories and deterministic,
read-only head callables evaluated in inference mode. This module never samples
replay, advances RNG state, or mutates learner/target modules.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _distribution(values: torch.Tensor) -> dict[str, float]:
    flat = values.detach().double().reshape(-1)
    _require(flat.numel() > 0 and bool(torch.isfinite(flat).all()),
             "Diagnostic values must be nonempty and finite")
    q = torch.quantile(flat, flat.new_tensor((0.5, 0.9, 0.99)))
    return {"median": float(q[0]), "p90": float(q[1]), "p99": float(q[2])}


def _contrast(values: torch.Tensor) -> dict[str, float]:
    flat = values.detach().double().reshape(-1)
    _require(flat.numel() > 0 and bool(torch.isfinite(flat).all()),
             "Factorial contrast must be nonempty and finite")
    return {"mean_abs": float(flat.abs().mean()), "l2": float(flat.norm())}


@torch.no_grad()
def crossed_head_feature_metrics(
    online_features: torch.Tensor,
    target_features: torch.Tensor,
    online_head: Callable[[torch.Tensor], torch.Tensor],
    target_head: Callable[[torch.Tensor], torch.Tensor],
    legal_actions: int,
) -> dict[str, object]:
    """Evaluate the 2×2 head/feature factorial on one fixed batch.

    Cell names encode (head, feature): online_online, online_target,
    target_online, target_target. Contrasts use target-minus-online signs.
    The interaction is the difference-in-differences:
    (target head × target features) - (target head × online features)
    - (online head × target features) + (online head × online features).
    """
    _require(torch.is_tensor(online_features) and torch.is_tensor(target_features),
             "Features must be tensors")
    _require(online_features.ndim == target_features.ndim == 2
             and online_features.shape == target_features.shape
             and online_features.shape[0] > 0,
             "Online/target feature batches must have the same nonempty [N,H] shape")
    _require(bool(torch.isfinite(online_features).all())
             and bool(torch.isfinite(target_features).all()),
             "Features must be finite")
    # bool is a subclass of int in Python, but True/False are not action counts.
    _require(type(legal_actions) is int and legal_actions >= 2,
             "At least two legal actions are required")

    raw = {
        "online_online": online_head(online_features),
        "online_target": online_head(target_features),
        "target_online": target_head(online_features),
        "target_target": target_head(target_features),
    }
    q: dict[str, torch.Tensor] = {}
    expected_shape = None
    for name, values in raw.items():
        _require(torch.is_tensor(values) and values.ndim == 2
                 and values.shape[0] == online_features.shape[0],
                 f"{name} head output must have shape [N,A]")
        _require(values.shape[1] >= legal_actions,
                 f"{name} head has fewer outputs than legal actions")
        legal = values[:, :legal_actions]
        _require(bool(torch.isfinite(legal).all()), f"{name} legal Q values must be finite")
        if expected_shape is None:
            expected_shape = legal.shape
        _require(legal.shape == expected_shape, "Crossed legal-Q shapes differ")
        q[name] = legal

    reference = q["online_online"]
    reference_actions = reference.argmax(dim=-1)
    cells = {}
    for name, values in q.items():
        top = values.topk(2, dim=-1).values
        cells[name] = {
            "action_agreement_with_online_online": float(
                (values.argmax(dim=-1) == reference_actions).double().mean()
            ),
            "mean_abs_q_delta_from_online_online": float((values - reference).abs().mean()),
            "abs_q_delta_quantiles": _distribution((values - reference).abs()),
            "margin_quantiles": _distribution(top[:, 0] - top[:, 1]),
        }

    oo = q["online_online"]
    ot = q["online_target"]
    to = q["target_online"]
    tt = q["target_target"]
    contrasts = {
        "head_effect_at_online_features": to - oo,
        "head_effect_at_target_features": tt - ot,
        "feature_effect_under_online_head": ot - oo,
        "feature_effect_under_target_head": tt - to,
        "head_feature_interaction": tt - to - ot + oo,
    }
    return {
        "episodes_or_batches": int(online_features.shape[0]),
        "legal_actions": legal_actions,
        "cells": cells,
        "factorial_contrasts": {
            name: _contrast(values) for name, values in contrasts.items()
        },
        "contrast_sign": "target-minus-online; interaction is difference-in-differences",
        "reference_cell": "online_online",
        "interpretation": "counterfactual function evaluations; not executed actions or updates",
    }


def head_parameter_delta_metrics(
    online_state: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
) -> dict[str, object]:
    """Report per-tensor and global parameter deltas without changing either state."""
    _require(online_state.keys() == target_state.keys(),
             "Online/target head state keys differ")
    records = []
    online_sq = target_sq = delta_sq = 0.0
    for name in online_state:
        online = online_state[name].detach().double()
        target = target_state[name].detach().double()
        _require(online.shape == target.shape and bool(torch.isfinite(online).all())
                 and bool(torch.isfinite(target).all()),
                 f"Invalid state tensor: {name}")
        delta = target - online
        online_norm = float(online.norm())
        target_norm = float(target.norm())
        delta_norm = float(delta.norm())
        online_sq += online_norm ** 2
        target_sq += target_norm ** 2
        delta_sq += delta_norm ** 2
        records.append({
            "name": name,
            "online_l2": online_norm,
            "target_l2": target_norm,
            "target_minus_online_l2": delta_norm,
            "relative_to_online_l2": delta_norm / online_norm if online_norm else None,
        })
    online_norm = online_sq ** 0.5
    return {
        "online_l2": online_norm,
        "target_l2": target_sq ** 0.5,
        "target_minus_online_l2": delta_sq ** 0.5,
        "relative_to_online_l2": (delta_sq ** 0.5) / online_norm if online_norm else None,
        "tensors": records,
    }
