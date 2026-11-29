"""Explore acquisition/retention trade-offs without changing the learner architecture."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bagi.experiments.gate_a_retention_fit import RetentionDQN, run

MODES = ("half_anchor", "quarter_anchor", "project_anchor")


def weighted_gradients(a, b, ratio, *, project=False):
    """Mix old/new gradients with relative old norm ratio; optional A-GEM projection."""
    na = torch.sqrt(sum(g.square().sum() for g in a))
    nb = torch.sqrt(sum(g.square().sum() for g in b))
    if not torch.isfinite(na) or not torch.isfinite(nb):
        raise ValueError("Nonfinite task gradient norm")
    if min(float(na), float(nb)) <= 1e-8:
        return [(x + y) * .5 for x, y in zip(a, b, strict=True)]
    scale = torch.maximum(na, nb)
    unit_a = [x / na for x in a]
    unit_b = [y / nb for y in b]
    if project:
        dot = sum((x * y).sum() for x, y in zip(unit_a, unit_b, strict=True))
        # Remove only the component opposing the old anchored objective.
        # Do not renormalize the projected B gradient.
        conflict = torch.minimum(dot, torch.zeros_like(dot))
        unit_b = [y - conflict * x for x, y in zip(unit_a, unit_b, strict=True)]
    return [(ratio * x + y) * (scale / (1 + ratio))
            for x, y in zip(unit_a, unit_b, strict=True)]


class PlasticRetentionDQN(RetentionDQN):
    checkpoint_format = "bagi-torchrl-plastic-retention-v1"
    modes = MODES
    anchor_modes = MODES
    balance_modes = MODES

    def combine_gradients(self, a, b):
        ratio = .5 if self.mode == "half_anchor" else .25
        return weighted_gradients(a, b, ratio, project=self.mode == "project_anchor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--sequential", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.sequential, args.output, learner_type=PlasticRetentionDQN,
        arms=MODES, kind="gate_a_plastic_retention")
