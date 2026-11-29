"""Frozen public-observation and TD diagnostics for audited CartPole fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from bagi.agents.torchrl_recurrent import (
    PersistentFeedForwardDQN,
    PersistentRecurrentDQN,
    inputs,
)
from bagi.experiments.cumulative_transfer import TASKS
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_competence import NativePPOEnv
from bagi.experiments.gate_a_shared_interface import SharedActuators
from bagi.workshop_runtime import source_revision

SOURCES = {
    "density": "b270b94aabd4b06bd34765afd253d9e68a72db1a",
    "feedforward": "c34c5fe88e728f68ccd40ff84ae58aff6bdbced0",
}
SEEDS = (151, 157, 163)


def checked_checkpoint(path, result, cls):
    expected = result["final_digests"]
    actual = {}
    for file in sorted(path.rglob("*")):
        if file.is_file():
            with file.open("rb") as handle:
                actual[str(file.relative_to(path))] = hashlib.file_digest(
                    handle, "sha256",
                ).hexdigest()
    if actual != expected:
        raise ValueError("Frozen checkpoint file digest mismatch")
    # No replay deserialization: only the verified tensor/primitive state payload.
    state = torch.load(path / "learner/state.pt", map_location="cpu", weights_only=True)
    learner = cls(state["seed"], capacity=state["capacity"], hidden=state["hidden"])
    if (state["format"] != cls.checkpoint_format
            or state["seed"] != result["seed"]
            or state["versions"] != {p: version(p) for p in state["versions"]}
            or state["training_actions"] != result["training_actions"]
            or state["updates"] != result["optimizer_updates"]
            or state["presentations"] != result["replay_presentations"]):
        raise ValueError("Frozen checkpoint provenance mismatch")
    learner.loss.load_state_dict(state["loss"], strict=True)
    return learner


def reconstruct(row):
    """Replay only already recorded executed actions, not policy-generated exposure."""
    actions = row["executed_actions"]
    if (len(actions) != row["actions"] or not 1 <= len(actions) <= 100
            or hashlib.sha256(bytes(actions)).hexdigest() != row["action_sha256"]
            or not set(actions) <= {0, 1}):
        raise ValueError("Invalid frozen native trace")
    env = SharedActuators(NativePPOEnv(TASKS[1], row["seed"]))
    try:
        obs, _ = env.reset()
        observations, rewards = [obs], []
        term = trunc = False
        for i, action in enumerate(actions):
            obs, reward, term, trunc, _ = env.step([0, action])
            if env.env.episode_actions[-1] != action:
                raise RuntimeError("Native action mismatch")
            if (term or trunc) and i != len(actions) - 1:
                raise RuntimeError("Premature native end")
            observations.append(obs)
            rewards.append(float(reward))
        physical = bool(term or trunc) and bool(env.env.rows[-1]["physical_success"])
        if (bool(term) != row["terminated"] or bool(term or trunc) != row["native_end"]
                or physical != row["physical_success"]
                or not math.isclose(sum(rewards), row["reward"], abs_tol=1e-6)):
            raise RuntimeError("Frozen outcome mismatch")
        return torch.tensor(np.stack(observations)), torch.tensor(rewards), bool(term)
    finally:
        env.close()


@torch.no_grad()
def values(learner, obs):
    return learner.policy(inputs(obs, 2))["action_value"][0, :, :2]


@torch.no_grad()
def diagnostics(learner, obs, actions, rewards, terminated):
    online = values(learner, obs)
    with learner.loss.target_value_network_params.to_module(learner.policy):
        target = values(learner, obs).clone()
    action = torch.as_tensor(actions, dtype=torch.long)
    chosen = online[:-1].gather(-1, action[:, None]).squeeze(-1)
    greedy = online[1:].argmax(-1, keepdim=True)
    bootstrap = target[1:].gather(-1, greedy).squeeze(-1)
    mask = torch.ones_like(rewards)
    mask[-1] = not terminated
    td_target = rewards + 0.99 * mask * bootstrap
    # Off-manifold sensitivity only: not alternative valid observations or policies.
    no_action = obs.clone()
    no_action[:, 986:993] = 0
    no_physics = obs.clone()
    no_physics[:, 980:984] = 0
    no_end = obs.clone()
    no_end[-1, 993] = 0
    altered_action = values(learner, no_action)
    altered_physics = values(learner, no_physics)
    altered_end = values(learner, no_end)[-1]
    with learner.loss.target_value_network_params.to_module(learner.policy):
        end_target = values(learner, no_end)[-1].clone()
    end_bootstrap = end_target[altered_end.argmax()]
    return {
        "q_mean": online[:-1].mean(-1).tolist(),
        "q_margin": (online[:-1, 1] - online[:-1, 0]).tolist(),
        "abs_td": (chosen - td_target).abs().tolist(),
        "target": td_target.tolist(),
        "greedy": online[:-1].argmax(-1).tolist(),
        "action_ablation_flip": (
            online[:-1].argmax(-1) != altered_action[:-1].argmax(-1)
        ).tolist(),
        "physics_ablation_flip": (
            online[:-1].argmax(-1) != altered_physics[:-1].argmax(-1)
        ).tolist(),
        "end_flag": float(obs[-1, 993]),
        "end_bootstrap_delta": float(0.99 * mask[-1] * (end_bootstrap - bootstrap[-1])),
        "final_reward": float(rewards[-1]),
        "final_q": float(chosen[-1]),
    }


def run(density, feedforward, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    if source["tracked_worktree_dirty"] is not False or versions != VERSIONS:
        raise ValueError("Require clean source and frozen dependency versions")
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    start = time.monotonic()
    results = []
    total = 0
    with (output / "diagnostics.jsonl").open("x") as handle:
        for arm, root in (("density", density), ("feedforward", feedforward)):
            root = Path(root)
            summary = json.loads((root / "summary.json").read_text())
            if (summary["source"]["commit"] != SOURCES[arm]
                    or summary["source"]["tracked_worktree_dirty"] is not False
                    or summary["versions"] != versions or summary["scientific_pass"] is not False):
                raise ValueError("Frozen summary provenance mismatch")
            rows = [json.loads(line) for line in (root / "training.jsonl").read_text().splitlines()]
            for seed in SEEDS:
                result, = [r for r in summary["results"] if r["seed"] == seed and r["arm"] == arm]
                folder = f"final-{seed}-density" if arm == "density" else (
                    f"final-1-{seed}-feedforward"
                )
                cls = PersistentRecurrentDQN if arm == "density" else PersistentFeedForwardDQN
                learner = checked_checkpoint(root / folder, result, cls)
                train = [r for r in rows if r["model_seed"] == seed and r["arm"] == arm]
                if sum(r["actions"] for r in train) != 32768:
                    raise ValueError("Frozen training budget mismatch")
                # The final 256 complete trajectories are the retained FIFO replay population.
                retained = train[-256:]
                evaluation = result["curve"][-1]["episodes"]
                if len(retained) != 256 or len(evaluation) != 40:
                    raise ValueError("Unexpected frozen episode population")
                for kind, group in (("retained", retained), ("greedy", evaluation)):
                    aggregate = {"interior": [], "termination": [], "timeout_or_cut": []}
                    action_flips = physics_flips = actions = matches = 0
                    end_deltas = []
                    for row in group:
                        obs, rewards, terminated = reconstruct(row)
                        d = diagnostics(learner, obs, row["executed_actions"], rewards, terminated)
                        n = row["actions"]
                        matches += sum(a == b for a, b in zip(
                            d["greedy"], row["executed_actions"], strict=True,
                        ))
                        if kind == "greedy" and d["greedy"] != row["executed_actions"]:
                            raise RuntimeError("Frozen greedy trace differs")
                        actions += n
                        action_flips += sum(d["action_ablation_flip"])
                        physics_flips += sum(d["physics_ablation_flip"])
                        end_deltas.append(abs(d["end_bootstrap_delta"]))
                        for j in range(n):
                            category = "interior" if j < n - 1 else (
                                "termination" if terminated else "timeout_or_cut"
                            )
                            aggregate[category].append([
                                d["q_mean"][j], abs(d["q_margin"][j]),
                                d["abs_td"][j], d["target"][j],
                            ])
                        handle.write(json.dumps({
                            "arm": arm, "model_seed": seed, "population": kind,
                            "reset_seed": row["seed"], "actions": n,
                            "terminated": terminated, "physical_success": row["physical_success"],
                            **d,
                        }) + "\n")
                    total += actions
                    item = {
                        "arm": arm, "seed": seed, "population": kind,
                        "episodes": len(group), "actions": actions,
                        "greedy_agreement": matches / actions,
                        "previous_action_ablation_flip": action_flips / actions,
                        "physics_ablation_flip": physics_flips / actions,
                        "mean_abs_end_bootstrap_delta": float(np.mean(end_deltas)),
                        "by_position": {
                            k: {"count": len(v), "mean_q_margin_td_target": np.mean(
                                v, axis=0,
                            ).tolist() if v else None}
                            for k, v in aggregate.items()
                        },
                    }
                    results.append(item)
                    print(json.dumps(item), flush=True)
    summary = {
        "kind": "gate_a_frozen_td_diagnostic", "source": source, "versions": versions,
        "frozen_sources": SOURCES, "scientific_pass": False,
        "actual_training_actions": 0, "actual_optimizer_updates": 0,
        "actual_replay_presentations": 0, "actual_evaluation_actions": total,
        "actual_evaluation_episodes": sum(r["episodes"] for r in results),
        "seconds": time.monotonic() - start, "results": results,
        "limitations": "Inspected streams; reconstructed trajectories and off-manifold "
                       "sensitivity, not causal learning evidence or independent confirmation.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--density", type=Path, required=True)
    parser.add_argument("--feedforward", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.density, args.feedforward, args.output)
