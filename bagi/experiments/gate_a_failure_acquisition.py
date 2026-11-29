"""Registered matched CartPole input and failure-weighting acquisition probe."""
import argparse
from importlib.metadata import version
from pathlib import Path

from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import run

ARMS = ("no_previous_action", "failure_weighted", "combined_acquisition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if {p: version(p) for p in VERSIONS} != VERSIONS:
        raise ValueError("Require exact historical comparator dependencies")
    run(args.output, arms=ARMS, domains=(1,), updates_per_block=64)
