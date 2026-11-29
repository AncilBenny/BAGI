"""Exploratory native sequential transfer using one persistent replay learner."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from statistics import mean, stdev

import torch

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.workshop_runtime import source_revision

SOURCE = "d8255c9f1e13a28dea86172567d6774aa8046fb1"
SUMMARY_HASH = "1e5f14e2b9c326d780d80544444ec1b3e276af8cf1c213adf4813b810e63e92e"
ARMS = ("carry", "fresh", "frozen")
ARM = "failure_weighted"


def digests(path):
    result = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            with p.open("rb") as handle:
                result[str(p.relative_to(path))] = hashlib.file_digest(
                    handle, "sha256",
                ).hexdigest()
    return result


def restore(agent, path):
    agent.learner = FailureWeightedDQN.load(path / "learner")
    agent.runtime.load(path / "runtime.json")


def streams(index, count):
    base = 125_000_000 + 1_000_000 * index
    return base, range(base + 500_000, base + 500_000 + count), range(
        base + 700_000, base + 700_000 + count,
    )


def frozen_block(agent, block, cursor):
    rows = []
    remaining = block
    while remaining:
        row = agent.episode(1, cursor + len(rows), learn=False, limit=min(remaining, 100))
        rows.append(row)
        remaining -= row["actions"]
    return rows


def auc(values):
    return sum((a + b) / 2 for a, b in pairwise(values)) / (len(values) - 1)


def run_arm(agent, arm, index, seed, output, trace, probes, *,
            budget=32768, interval=8192, block=256, updates=64, eval_count=40):
    if arm not in ARMS or min(budget, interval, block, updates, eval_count) < 1:
        raise ValueError("Invalid sequential setting")
    if budget % (2 * interval) or interval % block:
        raise ValueError("Require complete blocks and midpoint")
    cursor, b_monitor, a_monitor = streams(index, eval_count)
    start = counters(agent.learner)
    start_replay = [len(r) for r in agent.learner.replay]
    if start_replay[1] or (arm == "fresh" and any(start_replay)):
        raise ValueError("Unexpected pre-exposure replay")
    frozen_state = {k: v.clone() for k, v in agent.learner.loss.state_dict().items()}
    frozen_rng = agent.learner.rng.getstate()
    frozen_generators = [g.get_state().clone() for g in agent.learner.generators]
    frozen_runtime = agent.runtime.snapshot()
    curve, midpoint = [], None
    for pos in range(0, budget + 1, interval):
        point = {"exposure_actions": pos, "a": agent.evaluate(0, a_monitor),
                 "b": agent.evaluate(1, b_monitor)}
        curve.append(point)
        probes.write(json.dumps(dict(point, seed=seed, arm=arm)) + "\n")
        probes.flush()
        if pos == budget:
            break
        if pos == budget // 2:
            path = output / f"mid-{seed}-{arm}"
            midpoint = agent.checkpoint(path, restore=True)
            shutil.rmtree(path)
        for _ in range(interval // block):
            rows = (frozen_block(agent, block, cursor) if arm == "frozen"
                    else agent.block(1, block, cursor, updates))
            cursor += len(rows)
            for row in rows:
                trace.write(json.dumps(dict(row, model_seed=seed, arm=arm)) + "\n")
            trace.flush()
    delta = tuple(a - b for a, b in zip(counters(agent.learner), start, strict=True))
    expected = (0, 0) if arm == "frozen" else (budget, budget // block * updates)
    if delta[:2] != expected or (arm == "frozen" and delta[2] != 0):
        raise RuntimeError("Incorrect sequential accounting")
    if len(agent.learner.replay[0]) != start_replay[0]:
        raise RuntimeError("Old-family replay unexpectedly changed size")
    if arm == "frozen":
        if (agent.learner.rng.getstate() != frozen_rng
                or agent.runtime.snapshot() != frozen_runtime
                or any(not torch.equal(g.get_state(), old) for g, old in zip(
                    agent.learner.generators, frozen_generators, strict=True,
                ))
                or any(not torch.equal(v, frozen_state[k])
                       for k, v in agent.learner.loss.state_dict().items())):
            raise RuntimeError("Frozen exposure mutated learning state")
    a_values = [p["a"]["success"] for p in curve]
    b_values = [p["b"]["success"] for p in curve]
    return {
        "seed": seed, "arm": arm, "curve": curve,
        "a_initial": a_values[0], "a_final": a_values[-1],
        "a_final_loss": a_values[0] - a_values[-1],
        "a_worst_loss": a_values[0] - min(a_values),
        "b_final": b_values[-1], "b_auc": auc(b_values),
        "exposure_actions": budget, "training_actions": delta[0],
        "optimizer_updates": delta[1], "replay_presentations": delta[2],
        "evaluation_actions": sum(p[d]["actions"] for p in curve for d in ("a", "b")),
        "evaluation_episodes": 2 * eval_count * len(curve),
        "initial_replay_episodes": start_replay,
        "final_replay_episodes": [len(r) for r in agent.learner.replay],
        "initial_counters": start, "next_reset_seed": cursor,
        "midpoint_digests": midpoint,
        "final_digests": agent.checkpoint(output / f"final-{seed}-{arm}", restore=False),
    }


def run(inputs, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    if source["tracked_worktree_dirty"] is not False or versions != VERSIONS:
        raise ValueError("Require clean source and frozen dependencies")
    inputs, output = Path(inputs), Path(output)
    raw = (inputs / "navigation/summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUMMARY_HASH:
        raise ValueError("Frozen summary mismatch")
    prior = json.loads(raw)
    if (prior["source"] != {"commit": SOURCE, "tracked_worktree_dirty": False}
            or prior["versions"] != versions or prior["scientific_pass"] is not False):
        raise ValueError("Frozen provenance mismatch")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = {
        "source": source, "versions": versions, "scientific_pass": False,
        "kind": "gate_a_sequential_replay_pilot", "input_source": SOURCE,
        "input_summary_sha256": SUMMARY_HASH,
        "config": {"seeds": SEEDS, "arms": ARMS, "budget": 32768, "block": 256,
                   "updates_per_block": 64, "interval": 8192, "eval_count": 40,
                   "epsilon": 0.2, "episode_batch": 4, "capacity_per_domain": 256},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results, checks = [], []
    with ((output / "exposure.jsonl").open("x") as trace,
          (output / "evaluation.jsonl").open("x") as probes):
        for index, seed in enumerate(SEEDS):
            initial, = [r for r in prior["results"] if r["seed"] == seed and r["arm"] == ARM]
            path = inputs / "navigation" / f"final-0-{seed}-{ARM}"
            if (initial["domain"] != 0 or not initial["qualifies"]
                    or digests(path) != initial["final_digests"]):
                raise ValueError("Invalid frozen A checkpoint")
            for arm in ARMS:
                agent = NativeReplayRuntime(ARM, seed)
                # Only a verified, trusted CI-produced bundle is loaded; copy it so
                # any memory-mapped replay backing files cannot modify frozen inputs.
                with tempfile.TemporaryDirectory() as scratch:
                    if arm != "fresh":
                        copy = Path(scratch) / "initial"
                        shutil.copytree(path, copy)
                        restore(agent, copy)
                        if (counters(agent.learner) != (
                                initial["training_actions"], initial["optimizer_updates"],
                                initial["replay_presentations"])
                                or len(agent.learner.replay[0]) != 256):
                            raise RuntimeError("Incorrect carried state")
                        historical = initial["curve"][-1]["episodes"]
                        check = agent.evaluate(0, [r["seed"] for r in historical])
                        if check["episodes"] != historical:
                            raise RuntimeError("Historical A greedy trace mismatch")
                        checks.append({"seed": seed, "arm": arm, **check})
                    result = run_arm(agent, arm, index, seed, output, trace, probes)
                results.append(result)
                if digests(path) != initial["final_digests"]:
                    raise RuntimeError("Frozen source mutated")
                print(json.dumps({k: result[k] for k in (
                    "seed", "arm", "a_initial", "a_final", "a_worst_loss",
                    "b_final", "b_auc", "training_actions", "optimizer_updates",
                    "replay_presentations",
                )}), flush=True)
    paired = []
    for seed in SEEDS:
        arms = {r["arm"]: r for r in results if r["seed"] == seed}
        c, f, z = (arms[a] for a in ARMS)
        gain = c["b_auc"] - f["b_auc"]
        retained = (c["a_initial"] >= .90 and c["a_final"] >= .90
                    and c["a_worst_loss"] <= .10 + 1e-12)
        paired.append({
            "seed": seed, "b_auc_gain": gain, "a_retained": retained,
            "b_competent": c["b_final"] >= .90,
            "fresh_b_competent": f["b_final"] >= .90,
            "frozen_b_auc": z["b_auc"],
            "joint_competence": retained and c["b_final"] >= .90,
            "qualifies_transfer": (retained and c["b_final"] >= .90
                                   and f["b_final"] >= .90 and gain >= .10
                                   and c["b_auc"] > z["b_auc"]),
        })
    summary = {
        **manifest, "results": results, "historical_checks": checks, "paired": paired,
        "mean_paired_b_auc_gain": mean(p["b_auc_gain"] for p in paired),
        "seed_sd_paired_b_auc_gain": stdev(p["b_auc_gain"] for p in paired),
        "all_seeds_joint_competence": all(p["joint_competence"] for p in paired),
        "all_seeds_transfer_gate": all(p["qualifies_transfer"] for p in paired),
        "actual_exposure_actions": sum(r["exposure_actions"] for r in results),
        "actual_training_actions": sum(r["training_actions"] for r in results),
        "actual_optimizer_updates": sum(r["optimizer_updates"] for r in results),
        "actual_replay_presentations": sum(r["replay_presentations"] for r in results),
        "actual_evaluation_actions": (sum(r["evaluation_actions"] for r in results)
                                      + sum(r["actions"] for r in checks)),
        "actual_evaluation_episodes": (sum(r["evaluation_episodes"] for r in results)
                                       + sum(len(r["episodes"]) for r in checks)),
        "seconds": time.monotonic() - started,
        "limitations": "Exploratory repeated reset monitors, three seeds, no independent "
                       "maintained continual baseline or reserved confirmation groups.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
