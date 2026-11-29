"""Exploratory retention interventions on the existing recurrent DQN."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from bagi.agents.torchrl_recurrent import LEGAL, FailureWeightedDQN, inputs
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.experiments.gate_a_retention import audit_output, unpack_output
from bagi.experiments.gate_a_sequential_replay import (
    ARM,
    SOURCE,
    audit_inputs,
    digests,
    require,
    run_arm,
    unpack_verified,
)
from bagi.workshop_runtime import source_revision

ARMS = ("balanced", "anchor", "balanced_anchor")


def balance_gradients(a, b):
    """Equal L2 influence, retaining the larger task's magnitude before global clip."""
    na = torch.sqrt(sum(g.square().sum() for g in a))
    nb = torch.sqrt(sum(g.square().sum() for g in b))
    if not torch.isfinite(na) or not torch.isfinite(nb):
        raise ValueError("Nonfinite gradient norm")
    # Do not amplify a near-zero numerical gradient.
    if min(float(na), float(nb)) <= 1e-8:
        return [(x + y) * .5 for x, y in zip(a, b, strict=True)]
    scale = torch.maximum(na, nb)
    return [(x / na + y / nb) * (scale * .5) for x, y in zip(a, b, strict=True)]


class RetentionDQN(FailureWeightedDQN):
    checkpoint_format = "bagi-torchrl-retention-v1"
    modes = ARMS
    anchor_modes = ("anchor", "balanced_anchor")
    balance_modes = ("balanced", "balanced_anchor")

    def combine_gradients(self, a, b):
        return balance_gradients(a, b)

    @classmethod
    def from_initial(cls, path, mode):
        if mode not in cls.modes:
            raise ValueError("Invalid retention mode")
        base = FailureWeightedDQN.load(path)
        # Preserve the actual parameter/optimizer/replay object graph from the
        # restored learner; do not create a replacement optimizer.
        result = cls.__new__(cls)
        result.__dict__.update(base.__dict__)
        result.mode = mode
        result.teacher = copy.deepcopy(base.net).requires_grad_(False).eval()
        result.anchor_presentations = 0
        return result

    def anchor_loss(self, row):
        n = int(row["length"])
        td = inputs(row["observations"][:n], LEGAL[0])
        args = [td[k] for k in ("observation", "first", "shifted", "legal")]
        with torch.no_grad():
            target = self.teacher(*args)[..., :LEGAL[0]]
        current = self.policy(td)["action_value"][..., :LEGAL[0]]
        return (current - target).square().mean()

    def replay_domains(self, offset):
        return tuple((offset + i) % 2 for i in range(4))

    def update(self, batch_size=4):
        if self.history or batch_size != 4 or not all(len(r) for r in self.replay):
            raise ValueError("Retention update requires two populated replay families")
        offset = self.rng.randrange(2)
        losses = [[], []]
        ids, count, anchor_count = [], 0, 0
        for domain in self.replay_domains(offset):
            row = self.replay[domain].sample()[0]
            n = int(row["length"])
            count += n
            ids.append((domain, int(row["episode_id"])))
            loss = self.episode_loss(row, domain)
            if domain == 0 and self.mode in self.anchor_modes:
                loss = loss + self.anchor_loss(row)
                anchor_count += n
            losses[domain].append(loss)
        a, b = (torch.stack(group).mean() for group in losses)
        loss = (a + b) * .5
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite retention loss")
        self.optimizer.zero_grad()
        if self.mode in self.balance_modes:
            params = tuple(self.policy.parameters())
            ga = torch.autograd.grad(a, params)
            gb = torch.autograd.grad(b, params)
            for p, g in zip(params, self.combine_gradients(ga, gb), strict=True):
                p.grad = g.detach()
        else:
            loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.updater.step()
        self.updates += 1
        self.presentations += count
        self.anchor_presentations += anchor_count
        self.last_samples = tuple(ids)
        return float(loss.detach())

    def save(self, path):
        super().save(path)
        torch.save({"mode": self.mode, "teacher": self.teacher.state_dict(),
                    "anchor_presentations": self.anchor_presentations},
                   Path(path) / "retention.pt")

    @classmethod
    def load(cls, path):
        result = super().load(path)
        state = torch.load(Path(path) / "retention.pt", map_location="cpu", weights_only=True)
        if (state["mode"] not in cls.modes or type(state["anchor_presentations"]) is not int
                or state["anchor_presentations"] < 0):
            raise ValueError("Invalid retention checkpoint")
        result.mode = state["mode"]
        result.teacher = copy.deepcopy(result.net).requires_grad_(False).eval()
        result.teacher.load_state_dict(state["teacher"], strict=True)
        result.anchor_presentations = state["anchor_presentations"]
        return result


def run(initial_archive, sequential_archive, output, *, learner_type=RetentionDQN,
        arms=ARMS, kind="gate_a_retention_interventions"):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, sequential = root / "initial", root / "sequential"
        unpack_verified(initial_archive, initial)
        unpack_output(sequential_archive, sequential)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        sequential_audit = audit_output(sequential, versions)
        historical = json.loads((sequential / "summary.json").read_text())
        original = [digests(p) for p in (initial, sequential)]
        results = []
        for index, seed in enumerate(SEEDS):
            initial_path = initial / "navigation" / f"final-0-{seed}-{ARM}"
            historical_arms = {r["arm"]: r for r in historical["results"] if r["seed"] == seed}
            for mode in arms:
                target = output / mode
                target.mkdir(exist_ok=True)
                with tempfile.TemporaryDirectory() as scratch:
                    path = Path(scratch) / "initial"
                    shutil.copytree(initial_path, path)
                    agent = NativeReplayRuntime(ARM, seed)
                    agent.learner = learner_type.from_initial(path / "learner", mode)
                    agent.runtime.load(path / "runtime.json")
                    prior_seed, = [r for r in prior["results"] if r["seed"] == seed]
                    require(counters(agent.learner) == (
                        prior_seed["training_actions"], prior_seed["optimizer_updates"],
                        prior_seed["replay_presentations"]), "Initial counters mismatch")
                    require(len(agent.learner.replay[0]) == 256, "Initial replay mismatch")
                    teacher = {k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
                          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
                        result = run_arm(agent, "carry", index, seed, target, trace, probes)
                    require(all(torch.equal(v, teacher[k]) for k, v in
                                agent.learner.teacher.state_dict().items()), "Teacher changed")
                    result["intervention"] = mode
                    result["anchor_presentations"] = agent.learner.anchor_presentations
                    require(bool(result["anchor_presentations"]) == (mode in learner_type.anchor_modes),
                            "Anchor accounting mismatch")
                    require(result["curve"][0] == historical_arms["carry"]["curve"][0],
                            "Initial monitor mismatch against original control")
                    fresh, carry = historical_arms["fresh"], historical_arms["carry"]
                    result["cached_fresh_b_auc"] = fresh["b_auc"]
                    result["cached_carry_b_auc"] = carry["b_auc"]
                    result["cached_fresh_b_final"] = fresh["b_final"]
                    result["b_auc_gain_vs_fresh"] = result["b_auc"] - fresh["b_auc"]
                    result["joint_competence"] = (
                        result["a_initial"] >= .90 and result["a_final"] >= .90
                        and result["a_worst_loss"] <= .10 + 1e-12 and result["b_final"] >= .90
                    )
                    result["qualifies_transfer"] = (
                        result["joint_competence"] and fresh["b_final"] >= .90
                        and result["b_auc_gain_vs_fresh"] >= .10
                        and result["b_auc"] > historical_arms["frozen"]["b_auc"]
                    )
                    results.append(result)
                    print(json.dumps({k: result[k] for k in (
                        "seed", "intervention", "a_initial", "a_final", "a_worst_loss",
                        "b_final", "b_auc", "b_auc_gain_vs_fresh", "joint_competence",
                        "qualifies_transfer", "training_actions", "optimizer_updates",
                        "replay_presentations", "anchor_presentations",
                    )}), flush=True)
        require(original == [digests(p) for p in (initial, sequential)], "Frozen input changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": kind, "initial_audit": initial_audit,
               "sequential_audit": sequential_audit, "results": results,
               "cached_control_run": 46242382078,
               "all_seeds_joint_competence": {
                   mode: all(r["joint_competence"] for r in results if r["intervention"] == mode)
                   for mode in arms},
               "all_seeds_transfer_gate": {
                   mode: all(r["qualifies_transfer"] for r in results if r["intervention"] == mode)
                   for mode in arms},
               "seconds": time.monotonic() - started}
    for key in ("exposure_actions", "training_actions", "optimizer_updates",
                "replay_presentations", "anchor_presentations", "evaluation_actions",
                "evaluation_episodes"):
        summary["actual_" + key] = sum(r[key] for r in results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--sequential", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.sequential, args.output)
