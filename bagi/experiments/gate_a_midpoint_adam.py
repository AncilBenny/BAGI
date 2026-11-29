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
    auc,
    audit_inputs,
    digests,
    require,
    streams,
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


def segment(agent, seed, mode, cursor, start, stop, b_monitor, a_monitor, target,
            *, evaluate_start=True):
    """Record actual interaction once; shared prefix is not replayed for each arm."""
    target.mkdir(exist_ok=True)
    curve = []
    before = counters(agent.learner)
    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
        for pos in range(start, stop + 1, 8192):
            if pos != start or evaluate_start:
                point = {"exposure_actions": pos, "a": agent.evaluate(0, a_monitor),
                         "b": agent.evaluate(1, b_monitor)}
                curve.append(point)
                probes.write(json.dumps(dict(point, seed=seed, arm=mode)) + "\n")
                probes.flush()
            if pos == stop:
                break
            for _ in range(32):
                rows = agent.block(1, 256, cursor, 64)
                cursor += len(rows)
                for row in rows:
                    trace.write(json.dumps(dict(row, model_seed=seed, arm=mode)) + "\n")
                trace.flush()
    delta = tuple(a - b for a, b in zip(counters(agent.learner), before, strict=True))
    require(delta[:2] == (stop - start, (stop - start) // 4), "Segment budget mismatch")
    return cursor, curve, delta


def curve_metrics(curve):
    a = [p["a"]["success"] for p in curve]
    b = [p["b"]["success"] for p in curve]
    return {"a_initial": a[0], "a_final": a[-1], "a_worst_loss": a[0] - min(a),
            "a_final_loss": a[0] - a[-1], "b_final": b[-1], "b_auc": auc(b)}


def compare_prefix(actual, historical):
    return [{"exposure_actions": p["exposure_actions"], "exact": p == q,
             "actual_a": p["a"]["success"], "archived_a": q["a"]["success"],
             "actual_b": p["b"]["success"], "archived_b": q["b"]["success"]}
            for p, q in zip(actual, historical, strict=True)]


def run(initial_archive, match_archive, probe_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    modes = ("unchanged", *MODES)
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
        results, prefixes = [], []
        for index, seed in enumerate(SEEDS):
            reference, = [r for r in historical["results"]
                          if r["seed"] == seed and r["intervention"] == "carry_b4"]
            fresh, = [r for r in historical["cached"]
                      if r["seed"] == seed and r["intervention"] == "fresh"]
            frozen, = [r for r in historical["cached"]
                       if r["seed"] == seed and r["intervention"] == "frozen"]
            agent = NativeReplayRuntime(ARM, seed)
            with tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / "initial"
                shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", path)
                agent.learner = CarryB4.from_initial(path / "learner", "quarter_anchor")
                agent.runtime.load(path / "runtime.json")
                require(tuple(reference["initial_counters"]) == counters(agent.learner)
                        and agent.learner.updates == 8192
                        and len(agent.learner.replay[0]) == 256, "Initial state mismatch")
                teacher = {k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                cursor, b_monitor, a_monitor = streams(index + STREAM_OFFSET, 40)
                cursor, prefix, delta = segment(agent, seed, "prefix", cursor, 0, 16384,
                                               b_monitor, a_monitor, output / "prefix")
                midpoint = output / f"midpoint-{seed}"
                midpoint_hash = agent.checkpoint(midpoint, restore=True)
                require(agent.learner.updates == TRANSITION_UPDATES, "Midpoint step mismatch")
                prefix_record = {"seed": seed, "curve": prefix, "training_actions": delta[0],
                                 "optimizer_updates": delta[1], "replay_presentations": delta[2],
                                 "anchor_presentations": agent.learner.anchor_presentations,
                                 "evaluation_actions": sum(p[d]["actions"] for p in prefix
                                                           for d in ("a", "b")),
                                 "evaluation_episodes": 240, "next_reset_seed": cursor,
                                 "midpoint_digests": midpoint_hash,
                                 "historical_comparison": compare_prefix(prefix, reference["curve"][:3])}
                prefixes.append(prefix_record)
                print(json.dumps({k: v for k, v in prefix_record.items()
                                  if k not in ("curve", "midpoint_digests")}), flush=True)
                for mode in modes:
                    target = output / mode
                    # Copy checkpoint bytes to isolate potentially memory-mapped replay files.
                    branch = Path(scratch) / mode
                    shutil.copytree(midpoint, branch)
                    require(digests(branch) == midpoint_hash, "Branch input digest mismatch")
                    agent = NativeReplayRuntime(ARM, seed)
                    agent.learner = CarryB4.load(branch / "learner")
                    agent.runtime.load(branch / "runtime.json")
                    if mode != "unchanged":
                        agent.learner.__class__ = MidpointAdamDQN
                        agent.learner.mode = mode
                    require(agent.learner.updates == TRANSITION_UPDATES, "Branch step mismatch")
                    before_anchor = agent.learner.anchor_presentations
                    next_cursor, suffix, delta = segment(agent, seed, mode, cursor, 16384, 32768,
                                                        b_monitor, a_monitor, target,
                                                        evaluate_start=False)
                    require(digests(midpoint) == midpoint_hash, "Shared midpoint changed")
                    require(all(torch.equal(v, teacher[k]) for k, v in
                                agent.learner.teacher.state_dict().items()), "Teacher changed")
                    expected_lr = .0003 * (LR_FACTOR if mode == "scale_lr" else 1)
                    require(all(g["lr"] == expected_lr for g in agent.learner.optimizer.param_groups),
                            "Final learning rate mismatch")
                    steps = {int(s["step"]) for s in agent.learner.optimizer.state.values()}
                    require(steps == ({4096} if mode == "reset_moments" else {16384}),
                            "Adam lifetime step mismatch")
                    curve = prefix + suffix
                    result = {"seed": seed, "arm": "carry", "intervention": mode, "curve": curve,
                              **curve_metrics(curve), "training_actions": delta[0],
                              "exposure_actions": delta[0], "optimizer_updates": delta[1],
                              "replay_presentations": delta[2],
                              "anchor_presentations": agent.learner.anchor_presentations - before_anchor,
                              "evaluation_actions": sum(p[d]["actions"] for p in suffix
                                                        for d in ("a", "b")),
                              "evaluation_episodes": 160, "next_reset_seed": next_cursor,
                              "final_digests": agent.checkpoint(target / f"final-{seed}-carry",
                                                                restore=False)}
                    result.update(replay_accounting(result, 4))
                    result["gain_vs_historical_fresh"] = result["b_auc"] - fresh["b_auc"]
                    result["joint_competence"] = (
                        result["a_initial"] >= .90 and result["a_final"] >= .90
                        and result["a_worst_loss"] <= .10 + 1e-12 and result["b_final"] >= .90)
                    result["historical_transfer_threshold"] = (
                        result["joint_competence"] and fresh["b_final"] >= .90
                        and result["gain_vs_historical_fresh"] >= .10
                        and result["b_auc"] > frozen["b_auc"])
                    result["persistent_optimizer"] = mode != "reset_moments"
                    results.append(result)
                    print(json.dumps({k: v for k, v in result.items()
                                      if k not in ("curve", "final_digests")}), flush=True)
                require(digests(midpoint) == midpoint_hash, "Midpoint mutated")
        require(original == [digests(p) for p in (initial, match)], "Frozen inputs changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_shared_midpoint_adam", "initial_audit": initial_audit,
               "match_audit": match_audit, "probe_audit": probe_audit,
               "prefixes": prefixes, "results": results, "historical_control_run": 46271227071,
               "seconds": time.monotonic() - started}
    control = {r["seed"]: r for r in results if r["intervention"] == "unchanged"}
    for mode in modes:
        group = [r for r in results if r["intervention"] == mode]
        gains = [r["b_auc"] - control[r["seed"]]["b_auc"] for r in group]
        summary[mode] = {"joint_all_seeds": all(r["joint_competence"] for r in group),
                         "paired_gain_vs_shared_control": gains,
                         "mean_gain_vs_shared_control": mean(gains),
                         "sd_gain_vs_shared_control": stdev(gains)}
    for key in ("training_actions", "optimizer_updates", "replay_presentations",
                "anchor_presentations", "evaluation_actions", "evaluation_episodes"):
        summary["actual_" + key] = sum(r[key] for r in [*prefixes, *results])
    summary["actual_exposure_actions"] = summary["actual_training_actions"]
    require(summary["actual_training_actions"] == 196608
            and summary["actual_optimizer_updates"] == 49152
            and summary["actual_evaluation_episodes"] == 2160, "Shared budget mismatch")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("results", "prefixes")}),
          flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.match, args.probe, args.output)
