"""New-stream exploratory retention comparison with replay-driven gradient weighting."""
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

from bagi.agents.torchrl_recurrent import LEGAL, inputs
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_plastic_retention import PlasticRetentionDQN, weighted_gradients
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.experiments.gate_a_sequential_replay import (
    ARM,
    SOURCE,
    audit_inputs,
    check_episode,
    check_point,
    digests,
    read_rows,
    require,
    restore,
    run_arm,
    streams,
    unpack_verified,
)
from bagi.workshop_runtime import source_revision

PRIOR_SOURCE = "8b70b1919b925f2f360292e6faf531da942a1c05"
PRIOR_SHA = "083eb8aae26b4d48c6f4f71823bb8b0e8fe714e851c4426dd3c466ea41530bba"
MODES = ("quarter_anchor", "adaptive_anchor")
ARMS = (*MODES, "fresh", "frozen")
STREAM_OFFSET = 10


def adaptive_ratio(disagreements, count):
    if not 0 <= disagreements <= count or count < 1:
        raise ValueError("Invalid replay disagreement accounting")
    return .25 + .75 * disagreements / count


class AdaptiveRetentionDQN(PlasticRetentionDQN):
    checkpoint_format = "bagi-torchrl-adaptive-retention-v1"
    modes = MODES
    anchor_modes = MODES
    balance_modes = MODES

    def update(self, batch_size=4):
        # Transient statistics are recomputed from the sampled A episodes.
        self.disagreements = self.anchor_count = 0
        return super().update(batch_size)

    def anchor_loss(self, row):
        n = int(row["length"])
        td = inputs(row["observations"][:n], LEGAL[0])
        args = [td[k] for k in ("observation", "first", "shifted", "legal")]
        with torch.no_grad():
            target = self.teacher(*args)[..., :LEGAL[0]]
        current = self.policy(td)["action_value"][..., :LEGAL[0]]
        self.disagreements += int((current.detach().argmax(-1) != target.argmax(-1)).sum())
        self.anchor_count += n
        return (current - target).square().mean()

    def combine_gradients(self, a, b):
        ratio = (adaptive_ratio(self.disagreements, self.anchor_count)
                 if self.mode == "adaptive_anchor" else .25)
        return weighted_gradients(a, b, ratio)


def unpack_prior(archive, destination):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == PRIOR_SHA,
                "Plastic retention archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) and all(
            not Path(name).is_absolute() and ".." not in Path(name).parts for name in names
        ), "Unsafe archive paths")
        bundle.extractall(destination)


def audit_prior(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": PRIOR_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False,
            "Plastic retention provenance mismatch")
    require(len(s["results"]) == 9, "Prior arm count mismatch")
    files = traces = points = 0
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index, 40)
        for mode in ("half_anchor", "quarter_anchor", "project_anchor"):
            result, = [r for r in s["results"]
                       if r["seed"] == seed and r["intervention"] == mode]
            rows = read_rows(root / mode / f"exposure-{seed}.jsonl")
            require([r["seed"] for r in rows] == list(range(base, base + len(rows))),
                    "Prior reset stream mismatch")
            for row in rows:
                check_episode(row, 1, True)
            require(sum(r["actions"] for r in rows) == result["training_actions"] == 32768
                    and result["optimizer_updates"] == 8192, "Prior training count mismatch")
            curve = result["curve"]
            require([p["exposure_actions"] for p in curve] == list(range(0, 32769, 8192)),
                    "Prior monitor schedule mismatch")
            for point in curve:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
            require(read_rows(root / mode / f"evaluation-{seed}.jsonl")
                    == [dict(p, seed=seed, arm="carry") for p in curve],
                    "Prior monitor trace mismatch")
            hashes = digests(root / mode / f"final-{seed}-carry")
            require(bool(hashes) and hashes == result["final_digests"], "Prior checkpoint mismatch")
            files += len(hashes)
            traces += len(rows)
            points += len(curve)
    for key, count in (("training_actions", 294912), ("optimizer_updates", 73728),
                       ("replay_presentations", 6837662), ("anchor_presentations", 1061913),
                       ("evaluation_actions", 135029), ("evaluation_episodes", 3600)):
        require(sum(r[key] for r in s["results"]) == s["actual_" + key] == count,
                "Prior aggregate mismatch")
    return {"source": PRIOR_SOURCE, "archive_sha256": PRIOR_SHA,
            "checkpoint_files": files, "trace_rows": traces, "monitor_points": points}


def run(initial_archive, prior_archive, output):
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
        initial, previous = root / "initial", root / "previous"
        unpack_verified(initial_archive, initial)
        unpack_prior(prior_archive, previous)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        prior_audit = audit_prior(previous, versions)
        original = [digests(p) for p in (initial, previous)]
        results = []
        for index, seed in enumerate(SEEDS):
            initial_path = initial / "navigation" / f"final-0-{seed}-{ARM}"
            for mode in ARMS:
                target = output / mode
                target.mkdir(exist_ok=True)
                agent = NativeReplayRuntime(ARM, seed)
                with tempfile.TemporaryDirectory() as scratch:
                    if mode != "fresh":
                        path = Path(scratch) / "initial"
                        shutil.copytree(initial_path, path)
                        if mode in MODES:
                            agent.learner = AdaptiveRetentionDQN.from_initial(path / "learner", mode)
                            agent.runtime.load(path / "runtime.json")
                        else:
                            restore(agent, path)
                        require(len(agent.learner.replay[0]) == 256, "Initial replay mismatch")
                        record, = [r for r in prior["results"] if r["seed"] == seed]
                        require(counters(agent.learner) == (
                            record["training_actions"], record["optimizer_updates"],
                            record["replay_presentations"]), "Initial counters mismatch")
                    teacher = ({k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                               if mode in MODES else None)
                    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
                          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
                        result = run_arm(agent, "carry" if mode in MODES else mode,
                                         index + STREAM_OFFSET, seed, target, trace, probes)
                    if teacher is not None:
                        require(all(torch.equal(v, teacher[k]) for k, v in
                                    agent.learner.teacher.state_dict().items()), "Teacher changed")
                    result["intervention"] = mode
                    result["anchor_presentations"] = getattr(agent.learner, "anchor_presentations", 0)
                    results.append(result)
                    print(json.dumps({k: result[k] for k in (
                        "seed", "intervention", "a_initial", "a_final", "a_worst_loss",
                        "b_final", "b_auc", "training_actions", "optimizer_updates",
                        "replay_presentations", "anchor_presentations",
                    )}), flush=True)
        require(original == [digests(p) for p in (initial, previous)], "Frozen input changed")
    paired = []
    for seed in SEEDS:
        group = {r["intervention"]: r for r in results if r["seed"] == seed}
        fresh, frozen, quarter = (group[k] for k in ("fresh", "frozen", "quarter_anchor"))
        for mode in MODES:
            r = group[mode]
            require(r["curve"][0] == frozen["curve"][0], "Initial carried monitor mismatch")
            gain = r["b_auc"] - fresh["b_auc"]
            joint = (r["a_initial"] >= .90 and r["a_final"] >= .90
                     and r["a_worst_loss"] <= .10 + 1e-12 and r["b_final"] >= .90)
            paired.append({"seed": seed, "intervention": mode, "joint_competence": joint,
                           "fresh_competent": fresh["b_final"] >= .90,
                           "gain_vs_fresh": gain, "gain_vs_quarter": r["b_auc"] - quarter["b_auc"],
                           "qualifies_transfer": joint and fresh["b_final"] >= .90
                           and gain >= .10 and r["b_auc"] > frozen["b_auc"]})
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_adaptive_retention", "initial_audit": initial_audit,
               "prior_audit": prior_audit, "stream_offset": STREAM_OFFSET,
               "results": results, "paired": paired, "seconds": time.monotonic() - started}
    for mode in MODES:
        group = [r for r in paired if r["intervention"] == mode]
        gains = [r["gain_vs_fresh"] for r in group]
        summary[mode] = {"joint_all_seeds": all(r["joint_competence"] for r in group),
                         "transfer_all_seeds": all(r["qualifies_transfer"] for r in group),
                         "mean_gain_vs_fresh": mean(gains), "sd_gain_vs_fresh": stdev(gains)}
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
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.prior, args.output)
