"""Freeze winning CartPole policies; establish navigation with the same learner."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import torch

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_frozen_td import checked_checkpoint
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, run
from bagi.workshop_runtime import source_revision

INPUT_SOURCE = "d02acff17991cd01adfd4de90633d0f497eefe38"
INPUT_SUMMARY_SHA = "9fdc8cc5f40e124fd5cb36f4260ad4ccc32715abcca500a5a54cfc57376d6845"
FRESH_BASE = 115_500_000
FRESH_COUNT = 100
ARM = "failure_weighted"


def fresh_seeds(index):
    if not 0 <= index < len(SEEDS):
        raise ValueError("Invalid model seed index")
    base = FRESH_BASE + 1_000_000 * index
    return range(base, base + FRESH_COUNT)


def confirm(inputs, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    if source["tracked_worktree_dirty"] is not False or versions != VERSIONS:
        raise ValueError("Require clean source and frozen versions")
    inputs, output = Path(inputs), Path(output)
    raw = (inputs / "summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_SUMMARY_SHA:
        raise ValueError("Frozen input summary hash mismatch")
    historical = json.loads(raw)
    if (historical["source"] != {"commit": INPUT_SOURCE, "tracked_worktree_dirty": False}
            or historical["versions"] != versions or historical["scientific_pass"] is not False):
        raise ValueError("Frozen source mismatch")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.monotonic()
    results = []
    with (output / "evaluation.jsonl").open("x") as handle:
        for index, seed in enumerate(SEEDS):
            prior, = [r for r in historical["results"] if r["seed"] == seed and r["arm"] == ARM]
            if prior["domain"] != 1 or not prior["qualifies"]:
                raise ValueError("Frozen input did not pass exploratory gate")
            path = inputs / f"final-1-{seed}-{ARM}"
            agent = NativeReplayRuntime(ARM, seed)
            agent.learner = checked_checkpoint(path, prior, FailureWeightedDQN)
            before = {k: v.clone() for k, v in agent.learner.loss.state_dict().items()}
            original = prior["curve"][-1]["episodes"]
            check = agent.evaluate(1, [r["seed"] for r in original])
            if check["episodes"] != original:
                raise RuntimeError("Historical greedy trace mismatch")
            fresh = agent.evaluate(1, fresh_seeds(index))
            for key, value in agent.learner.loss.state_dict().items():
                if not torch.equal(value, before[key]):
                    raise RuntimeError("Frozen network mutated")
            item = {
                "seed": seed, "arm": ARM, "domain": 1,
                "historical_check": check, "fresh": fresh,
                "qualifies": fresh["success"] >= 0.90,
            }
            results.append(item)
            handle.write(json.dumps(item) + "\n")
            handle.flush()
            print(json.dumps({"seed": seed, "fresh_success": fresh["success"],
                              "fresh_actions": fresh["actions"]}), flush=True)
    summary = {
        "source": source, "versions": versions, "scientific_pass": False,
        "kind": "gate_a_cartpole_frozen_fresh_resets", "input_source": INPUT_SOURCE,
        "input_summary_sha256": INPUT_SUMMARY_SHA,
        "results": results,
        "all_seeds_competent": all(r["qualifies"] for r in results),
        "actual_training_actions": 0, "actual_optimizer_updates": 0,
        "actual_replay_presentations": 0,
        "actual_evaluation_actions": sum(
            r[k]["actions"] for r in results for k in ("historical_check", "fresh")
        ),
        "actual_evaluation_episodes": sum(
            len(r[k]["episodes"]) for r in results for k in ("historical_check", "fresh")
        ),
        "seconds": time.monotonic() - start,
        "limitations": "Fresh reset seeds only, not independent initial-condition groups.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def navigation(output):
    if {p: version(p) for p in VERSIONS} != VERSIONS:
        raise ValueError("Require exact comparator dependencies")
    return run(output, arms=(ARM,), domains=(0,), updates_per_block=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    confirm(args.inputs, args.output / "cartpole")
    navigation(args.output / "navigation")
