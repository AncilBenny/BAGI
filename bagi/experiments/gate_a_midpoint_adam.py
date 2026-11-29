"""Matched midpoint Adam-state ablations on the existing persistent learner."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import torch

from bagi.experiments.gate_a_adam_probe import audit_match, unpack_match
from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.experiments.gate_a_replay_match import CarryB4, replay_accounting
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

PROBE_SOURCE = "3a427c86f53b34cbd99858244e9b67a419317523"
PROBE_SHA = "4c950c90baf93f904125cbc94d91cc1646ee5b7208175f00233aec314e4ab9aa"
MODES = ("reset_moments", "scale_lr")
TRANSITION_UPDATES = 12288
LR_FACTOR = 5.


class MidpointAdamDQN(CarryB4):
    checkpoint_format = "bagi-torchrl-midpoint-adam-v1"
    modes = MODES
    anchor_modes = MODES
    balance_modes = MODES
    transition_updates = TRANSITION_UPDATES

    def intervene(self):
        require(self.updates == self.transition_updates and bool(self.optimizer.state),
                "Unexpected optimizer transition")
        if self.mode == "reset_moments":
            # Diagnostic ablation, not a fully persistent optimizer.
            self.optimizer.state.clear()
        elif self.mode == "scale_lr":
            # Preserve all Adam state and the same parameter/optimizer object graph.
            for group in self.optimizer.param_groups:
                require(group["lr"] == .0003, "Unexpected base learning rate")
                group["lr"] *= LR_FACTOR
        else:
            raise ValueError("Invalid optimizer intervention")

    def update(self, batch_size=4):
        if self.updates == self.transition_updates:
            self.intervene()
        return super().update(batch_size)


def audit_probe(archive, versions):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == PROBE_SHA,
                "Adam probe archive digest mismatch")
    with ZipFile(archive) as bundle:
        require(bundle.namelist() == ["summary.json"], "Unexpected probe archive contents")
        s = json.loads(bundle.read("summary.json"))
    require(s["source"] == {"commit": PROBE_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and s["actual_training_actions"] == s["actual_optimizer_updates"]
            == s["actual_evaluation_actions"] == 0 and s["actual_gradient_pairs"] == 576
            and [r["seed"] for r in s["results"]] == list(SEEDS), "Probe provenance mismatch")
    ratios = []
    for result in s["results"]:
        for stage in ("pre", "carry", "fresh"):
            require(result[stage]["pairs"] == len(result[stage]["records"]) == 64,
                    "Probe pair count mismatch")
        records = result["carry"]["records"]
        carried = mean(r["mixed_adam_norm"] for r in records)
        reset = mean(r["mixed_reset_adam_norm"] for r in records)
        require(carried > 0 and reset / carried > 5, "Magnitude hypothesis not supported")
        ratios.append(reset / carried)
    return {"archive_sha256": PROBE_SHA, "reset_to_carried_norm_ratios": ratios,
            "gradient_pairs": 576}


def run(initial_archive, match_archive, probe_archive, output):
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
        initial, match = root / "initial", root / "match"
        unpack_verified(initial_archive, initial)
        unpack_match(match_archive, match)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        match_audit = audit_match(match, versions)
        probe_audit = audit_probe(probe_archive, versions)
        historical = json.loads((match / "summary.json").read_text())
        original = [digests(p) for p in (initial, match)]
        results = []
        for index, seed in enumerate(SEEDS):
            reference, = [r for r in historical["results"]
                          if r["seed"] == seed and r["intervention"] == "carry_b4"]
            fresh, = [r for r in historical["cached"]
                      if r["seed"] == seed and r["intervention"] == "fresh"]
            frozen, = [r for r in historical["cached"]
                       if r["seed"] == seed and r["intervention"] == "frozen"]
            for mode in MODES:
                target = output / mode
                target.mkdir(exist_ok=True)
                agent = NativeReplayRuntime(ARM, seed)
                with tempfile.TemporaryDirectory() as scratch:
                    path = Path(scratch) / "initial"
                    shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", path)
                    agent.learner = MidpointAdamDQN.from_initial(path / "learner", mode)
                    agent.runtime.load(path / "runtime.json")
                    require(tuple(reference["initial_counters"]) == counters(agent.learner)
                            and agent.learner.updates == 8192
                            and len(agent.learner.replay[0]) == 256, "Initial state mismatch")
                    teacher = {k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
                          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
                        result = run_arm(agent, "carry", index + STREAM_OFFSET, seed,
                                         target, trace, probes)
                    require(result["curve"][:3] == reference["curve"][:3],
                            "Pre-intervention monitor mismatch")
                    require(all(torch.equal(v, teacher[k]) for k, v in
                                agent.learner.teacher.state_dict().items()), "Teacher changed")
                    expected_lr = .0003 * (LR_FACTOR if mode == "scale_lr" else 1)
                    require(all(g["lr"] == expected_lr for g in agent.learner.optimizer.param_groups),
                            "Final learning rate mismatch")
                    steps = {int(s["step"]) for s in agent.learner.optimizer.state.values()}
                    require(steps == ({4096} if mode == "reset_moments" else {16384}),
                            "Adam lifetime step mismatch")
                    result["intervention"] = mode
                    result["anchor_presentations"] = agent.learner.anchor_presentations
                    result.update(replay_accounting(result, 4))
                    result["gain_vs_carried"] = result["b_auc"] - reference["b_auc"]
                    result["gain_vs_fresh"] = result["b_auc"] - fresh["b_auc"]
                    result["joint_competence"] = (
                        result["a_initial"] >= .90 and result["a_final"] >= .90
                        and result["a_worst_loss"] <= .10 + 1e-12 and result["b_final"] >= .90)
                    result["qualifies_transfer"] = (
                        result["joint_competence"] and fresh["b_final"] >= .90
                        and result["gain_vs_fresh"] >= .10 and result["b_auc"] > frozen["b_auc"])
                    result["persistent_optimizer"] = mode == "scale_lr"
                    results.append(result)
                    print(json.dumps({k: v for k, v in result.items()
                                      if k not in ("curve", "midpoint_digests", "final_digests")}),
                          flush=True)
        require(original == [digests(p) for p in (initial, match)], "Frozen inputs changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_midpoint_adam", "initial_audit": initial_audit,
               "match_audit": match_audit, "probe_audit": probe_audit,
               "results": results, "cached_control_run": 46271227071,
               "seconds": time.monotonic() - started}
    for mode in MODES:
        group = [r for r in results if r["intervention"] == mode]
        gains = [r["gain_vs_fresh"] for r in group]
        summary[mode] = {"joint_all_seeds": all(r["joint_competence"] for r in group),
                         "transfer_all_seeds": all(r["qualifies_transfer"] for r in group),
                         "mean_gain_vs_fresh": mean(gains), "sd_gain_vs_fresh": stdev(gains)}
    for key in ("exposure_actions", "training_actions", "optimizer_updates",
                "replay_presentations", "anchor_presentations", "evaluation_actions",
                "evaluation_episodes", "a_episode_presentations", "b_episode_presentations",
                "a_transition_presentations", "b_transition_presentations"):
        summary["actual_" + key] = sum(r[key] for r in results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.match, args.probe, args.output)
