"""Source-bound audit and new-task replay episode matching."""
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

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.gate_a_adaptive_retention import ARMS, STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_plastic_retention import PlasticRetentionDQN
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.experiments.gate_a_sequential_replay import (
    ARM,
    SOURCE,
    auc,
    audit_inputs,
    check_episode,
    check_point,
    digests,
    read_rows,
    require,
    run_arm,
    streams,
    unpack_verified,
)
from bagi.workshop_runtime import source_revision

PRIOR_SOURCE = "652b389242aa98e610544d2d4f3ee5b5d929e08b"
PRIOR_SHA = "1970153f87201ba1714e92bf9701812368eed03eb5aadc5d4825fb65cac1ce1f"
NEW = ("carry_b4", "fresh_b2")


class CarryB4(PlasticRetentionDQN):
    checkpoint_format = "bagi-torchrl-carry-b4-v1"

    def replay_domains(self, offset):
        return (*super().replay_domains(offset), 1, 1)


class FreshB2(FailureWeightedDQN):
    checkpoint_format = "bagi-torchrl-fresh-b2-v1"

    def update(self, batch_size=4):
        if batch_size != 4 or len(self.replay[0]) or not len(self.replay[1]):
            raise ValueError("Fresh B-only control required")
        return super().update(2)


def unpack_prior(archive, destination):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == PRIOR_SHA,
                "Adaptive archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) and all(
            not Path(name).is_absolute() and ".." not in Path(name).parts for name in names
        ), "Unsafe archive paths")
        bundle.extractall(destination)


def audit_prior(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": PRIOR_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and s["stream_offset"] == STREAM_OFFSET and len(s["results"]) == 12,
            "Adaptive provenance mismatch")
    files = traces = points = 0
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index + STREAM_OFFSET, 40)
        for mode in ARMS:
            result, = [r for r in s["results"]
                       if r["seed"] == seed and r["intervention"] == mode]
            arm = "carry" if mode.endswith("_anchor") else mode
            require(result["arm"] == arm, "Prior arm mismatch")
            rows = read_rows(root / mode / f"exposure-{seed}.jsonl")
            require([r["seed"] for r in rows] == list(range(base, base + len(rows))),
                    "Prior reset stream mismatch")
            for row in rows:
                check_episode(row, 1, mode != "frozen")
                require(row["model_seed"] == seed and row["arm"] == arm, "Trace identity mismatch")
            require(sum(r["actions"] for r in rows) == result["exposure_actions"] == 32768
                    and result["next_reset_seed"] == base + len(rows), "Exposure count mismatch")
            require((result["training_actions"], result["optimizer_updates"]) ==
                    ((0, 0) if mode == "frozen" else (32768, 8192)),
                    "Training count mismatch")
            curve = result["curve"]
            require([p["exposure_actions"] for p in curve] == list(range(0, 32769, 8192)),
                    "Prior monitor schedule mismatch")
            for point in curve:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
            a = [p["a"]["success"] for p in curve]
            b = [p["b"]["success"] for p in curve]
            require((a[0], a[-1], a[0] - min(a), b[-1], auc(b)) ==
                    (result["a_initial"], result["a_final"], result["a_worst_loss"],
                     result["b_final"], result["b_auc"]), "Prior metric mismatch")
            require(result["evaluation_actions"] ==
                    sum(p[d]["actions"] for p in curve for d in ("a", "b"))
                    and result["evaluation_episodes"] == 400, "Monitor count mismatch")
            require(read_rows(root / mode / f"evaluation-{seed}.jsonl")
                    == [dict(p, seed=seed, arm=arm) for p in curve], "Monitor trace mismatch")
            hashes = digests(root / mode / f"final-{seed}-{arm}")
            require(bool(hashes) and hashes == result["final_digests"], "Checkpoint mismatch")
            require(0 <= result["anchor_presentations"] <= result["replay_presentations"],
                    "Replay count mismatch")
            if mode == "frozen":
                require(result["anchor_presentations"] == result["replay_presentations"] == 0,
                        "Frozen replay changed")
            files += len(hashes)
            traces += len(rows)
            points += len(curve)
    for key, count in (("exposure_actions", 393216), ("training_actions", 294912),
                       ("optimizer_updates", 73728), ("replay_presentations", 7744171),
                       ("anchor_presentations", 707942), ("evaluation_actions", 200224),
                       ("evaluation_episodes", 4800)):
        require(sum(r[key] for r in s["results"]) == s["actual_" + key] == count,
                "Prior aggregate mismatch")
    return s, {"source": PRIOR_SOURCE, "archive_sha256": PRIOR_SHA,
               "checkpoint_files": files, "trace_rows": traces, "monitor_points": points}


def replay_accounting(result, b_per_update):
    updates = result["optimizer_updates"]
    old = result["anchor_presentations"]
    new = result["replay_presentations"] - old
    require(old >= 0 and new >= 0, "Invalid replay split")
    return {"a_transition_presentations": old, "b_transition_presentations": new,
            "a_episode_presentations": updates * 2 if old else 0,
            "b_episode_presentations": updates * b_per_update}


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
        historical, prior_audit = audit_prior(previous, versions)
        original = [digests(p) for p in (initial, previous)]
        results, cached = [], []
        for index, seed in enumerate(SEEDS):
            old = {r["intervention"]: r for r in historical["results"] if r["seed"] == seed}
            for mode, per_update in (("quarter_anchor", 2), ("fresh", 4), ("frozen", 0)):
                record = old[mode]
                cached.append({"seed": seed, "intervention": mode, "b_auc": record["b_auc"],
                               "a_final": record["a_final"], "b_final": record["b_final"],
                               **replay_accounting(record, per_update)})
            for mode in NEW:
                target = output / mode
                target.mkdir(exist_ok=True)
                agent = NativeReplayRuntime(ARM, seed)
                with tempfile.TemporaryDirectory() as scratch:
                    if mode == "carry_b4":
                        path = Path(scratch) / "initial"
                        shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", path)
                        agent.learner = CarryB4.from_initial(path / "learner", "quarter_anchor")
                        agent.runtime.load(path / "runtime.json")
                        require(len(agent.learner.replay[0]) == 256, "Old replay mismatch")
                        require(tuple(old["quarter_anchor"]["initial_counters"]) ==
                                counters(agent.learner), "Initial counter mismatch")
                        teacher = {k: v.clone() for k, v in agent.learner.teacher.state_dict().items()}
                    else:
                        agent.learner.__class__ = FreshB2
                        # Same initialized object graph; format changes only on future saves.
                        teacher = None
                    arm = "carry" if mode == "carry_b4" else "fresh"
                    with ((target / f"exposure-{seed}.jsonl").open("x") as trace,
                          (target / f"evaluation-{seed}.jsonl").open("x") as probes):
                        result = run_arm(agent, arm, index + STREAM_OFFSET, seed, target, trace, probes)
                    if teacher is not None:
                        require(all(torch.equal(v, teacher[k]) for k, v in
                                    agent.learner.teacher.state_dict().items()), "Teacher changed")
                    reference = old["quarter_anchor" if arm == "carry" else "fresh"]
                    require(result["curve"][0] == reference["curve"][0], "Initial monitor mismatch")
                    result["intervention"] = mode
                    result["anchor_presentations"] = getattr(agent.learner, "anchor_presentations", 0)
                    result.update(replay_accounting(result, 4 if arm == "carry" else 2))
                    result["gain_vs_same_state"] = result["b_auc"] - reference["b_auc"]
                    result["gain_vs_fresh_b4"] = result["b_auc"] - old["fresh"]["b_auc"]
                    result["joint_competence"] = (
                        arm == "carry" and result["a_initial"] >= .90 and result["a_final"] >= .90
                        and result["a_worst_loss"] <= .10 + 1e-12 and result["b_final"] >= .90)
                    results.append(result)
                    print(json.dumps({k: v for k, v in result.items()
                                      if k not in ("curve", "midpoint_digests", "final_digests")}),
                          flush=True)
        require(original == [digests(p) for p in (initial, previous)], "Frozen inputs changed")
    gains = [r["gain_vs_fresh_b4"] for r in results if r["intervention"] == "carry_b4"]
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_replay_match", "initial_audit": initial_audit,
               "prior_audit": prior_audit, "results": results, "cached": cached,
               "mean_carry_gain_vs_fresh_b4": mean(gains), "sd_carry_gain_vs_fresh_b4": stdev(gains),
               "seconds": time.monotonic() - started}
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
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.prior, args.output)
