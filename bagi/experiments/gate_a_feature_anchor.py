"""Matched old recurrent feature preservation with persistent optimizer state."""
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

from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.experiments.gate_a_replay_match import CarryB4, replay_accounting
from bagi.experiments.gate_a_representation_probe import STAGES, audit_mid, unpack_mid
from bagi.experiments.gate_a_retention import rows, same_replay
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

REP_SOURCE = "98d524a957ba8e2b26534b67ea2d2e51d108f03b"
REP_SHA = "13e2ab4c49bd3975624781aa6d0ecaa99a45c4b027bf753be00fe60f31fc4716"
MODES = ("feature_anchor", "unchanged", "fresh", "frozen")


def normalized_feature_loss(current, reference):
    """Unitless old-feature error; preserve coordinate identity without resets."""
    return (current - reference).square().mean() / reference.square().mean().clamp_min(1e-6)


class FeatureAnchorDQN(CarryB4):
    checkpoint_format = "bagi-torchrl-feature-anchor-v1"
    modes = ("feature_anchor",)
    anchor_modes = modes
    balance_modes = modes

    def feature_loss(self, row):
        n = int(row["length"])
        x = row["observations"][:n].unsqueeze(0)
        with torch.no_grad():
            reference = self.teacher.lstm(x)[0]
        current = self.net.lstm(x)[0]
        return normalized_feature_loss(current, reference)

    def anchor_loss(self, row):
        # Same old-Q anchor and quarter old/new gradient normalization;
        # add a unitless, unit-weight feature term on exactly the old samples.
        return super().anchor_loss(row) + self.feature_loss(row)


def audit_rep(archive, versions):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == REP_SHA,
                "Representation archive digest mismatch")
    with ZipFile(archive) as bundle:
        require(bundle.namelist() == ["summary.json"], "Unexpected diagnostic archive")
        s = json.loads(bundle.read("summary.json"))
    require(s["source"] == {"commit": REP_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and s["actual_training_actions"] == s["actual_optimizer_updates"]
            == s["actual_evaluation_actions"] == 0 and s["actual_gradient_pairs"] == 288,
            "Representation provenance mismatch")
    require([(r["seed"], r["stage"]) for r in s["results"]]
            == [(seed, stage) for seed in SEEDS for stage in STAGES], "Stage mismatch")
    observations = []
    for seed in SEEDS:
        stages = {r["stage"]: r for r in s["results"] if r["seed"] == seed}
        for r in stages.values():
            require(r["optimizer"]["pairs"] == len(r["optimizer"]["records"]) == 16,
                    "Gradient pair mismatch")
        pre, late = stages["pre"]["a"], stages["unchanged"]["a"]
        require(late["relative_activity_le_0_01"] > pre["relative_activity_le_0_01"]
                and late["output_saturation"] > pre["output_saturation"]
                and late["activation_variance"] < pre["activation_variance"],
                "Old representation diagnostic hypothesis not supported")
        observations.append({"seed": seed, "a_low_activity_pre": pre["relative_activity_le_0_01"],
                             "a_low_activity_late": late["relative_activity_le_0_01"],
                             "a_output_saturation_pre": pre["output_saturation"],
                             "a_output_saturation_late": late["output_saturation"]})
    return {"archive_sha256": REP_SHA, "gradient_pairs": 288, "observations": observations}


def run(initial_archive, mid_archive, rep_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    results = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, mid = root / "initial", root / "mid"
        unpack_verified(initial_archive, initial)
        unpack_mid(mid_archive, mid)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        mid_audit = audit_mid(mid, versions)
        rep_audit = audit_rep(rep_archive, versions)
        original = [digests(p) for p in (initial, mid)]
        for index, seed in enumerate(SEEDS):
            initial_points = []
            for mode in MODES:
                target = output / mode
                target.mkdir(exist_ok=True)
                agent = NativeReplayRuntime(ARM, seed)
                arm = "carry" if mode in ("feature_anchor", "unchanged") else mode
                with tempfile.TemporaryDirectory() as scratch:
                    if mode != "fresh":
                        path = Path(scratch) / "initial"
                        shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", path)
                        if mode == "feature_anchor":
                            agent.learner = FeatureAnchorDQN.from_initial(
                                path / "learner", "feature_anchor")
                        elif mode == "unchanged":
                            agent.learner = CarryB4.from_initial(path / "learner", "quarter_anchor")
                        else:
                            agent.learner = type(agent.learner).load(path / "learner")
                        agent.runtime.load(path / "runtime.json")
                        require(agent.learner.updates == 8192
                                and len(agent.learner.replay[0]) == 256,
                                "Initial state mismatch")
                        old = rows(agent.learner.replay[0])
                    else:
                        old = []
                    teacher = ({k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                               if arm == "carry" else None)
                    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
                          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
                        result = run_arm(agent, arm, index + STREAM_OFFSET, seed,
                                         target, trace, probes)
                    if mode != "fresh":
                        initial_points.append(result["curve"][0])
                        require(same_replay(old, rows(agent.learner.replay[0])),
                                "Old replay changed")
                    if teacher is not None:
                        require(all(torch.equal(v, teacher[k]) for k, v in
                                    agent.learner.teacher.state_dict().items()), "Teacher changed")
                    expected_steps = 8192 if mode in ("fresh", "frozen") else 16384
                    require({int(s["step"]) for s in agent.learner.optimizer.state.values()}
                            == {expected_steps}, "Adam state continuity mismatch")
                    result["intervention"] = mode
                    result["anchor_presentations"] = getattr(agent.learner, "anchor_presentations", 0)
                    result["feature_pair_presentations"] = (
                        result["anchor_presentations"] if mode == "feature_anchor" else 0)
                    result.update(replay_accounting(result, 0 if mode == "frozen" else 4))
                    result["joint_competence"] = (
                        arm == "carry" and result["a_initial"] >= .90 and result["a_final"] >= .90
                        and result["a_worst_loss"] <= .10 + 1e-12 and result["b_final"] >= .90)
                    results.append(result)
                    print(json.dumps({k: v for k, v in result.items()
                                      if k not in ("curve", "midpoint_digests", "final_digests")}),
                          flush=True)
            require(all(p == initial_points[0] for p in initial_points),
                    "Initial monitor mismatch")
        require(original == [digests(p) for p in (initial, mid)], "Frozen inputs changed")
    for seed in SEEDS:
        group = {r["intervention"]: r for r in results if r["seed"] == seed}
        fresh, frozen, control = (group[k] for k in ("fresh", "frozen", "unchanged"))
        for mode in ("feature_anchor", "unchanged"):
            r = group[mode]
            gain = r["b_auc"] - fresh["b_auc"]
            r.update({"gain_vs_fresh": gain, "gain_vs_unchanged": r["b_auc"] - control["b_auc"],
                      "normalized_fwt": gain / (1 - fresh["b_auc"]) if fresh["b_auc"] < 1 else None,
                      "bwt": r["a_final"] - r["a_initial"],
                      "peak_forgetting": max(p["a"]["success"] for p in r["curve"]) - r["a_final"],
                      "qualifies_transfer": r["joint_competence"] and fresh["b_final"] >= .90
                      and gain >= .10 and r["b_auc"] > frozen["b_auc"]})
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_feature_anchor", "initial_audit": initial_audit,
               "midpoint_audit": mid_audit, "representation_audit": rep_audit,
               "results": results, "seconds": time.monotonic() - started}
    for mode in ("feature_anchor", "unchanged"):
        group = [r for r in results if r["intervention"] == mode]
        gains = [r["gain_vs_fresh"] for r in group]
        paired = [r["gain_vs_unchanged"] for r in group]
        summary[mode] = {"joint_all_seeds": all(r["joint_competence"] for r in group),
                         "transfer_all_seeds": all(r["qualifies_transfer"] for r in group),
                         "mean_gain_vs_fresh": mean(gains), "sd_gain_vs_fresh": stdev(gains),
                         "paired_gain_vs_unchanged": paired,
                         "mean_gain_vs_unchanged": mean(paired),
                         "sd_gain_vs_unchanged": stdev(paired)}
    for key in ("exposure_actions", "training_actions", "optimizer_updates",
                "replay_presentations", "anchor_presentations", "feature_pair_presentations",
                "evaluation_actions", "evaluation_episodes", "a_episode_presentations",
                "b_episode_presentations", "a_transition_presentations", "b_transition_presentations"):
        summary["actual_" + key] = sum(r[key] for r in results)
    require(summary["actual_training_actions"] == 294912
            and summary["actual_exposure_actions"] == 393216
            and summary["actual_optimizer_updates"] == 73728
            and summary["actual_evaluation_episodes"] == 4800, "Aggregate budget mismatch")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--mid", type=Path, required=True)
    parser.add_argument("--representation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.mid, args.representation, args.output)
