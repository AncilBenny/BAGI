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
from zipfile import ZipFile

import torch

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, NativeReplayRuntime, counters
from bagi.workshop_runtime import source_revision

SOURCE = "d8255c9f1e13a28dea86172567d6774aa8046fb1"
ARCHIVE_SHA256 = "b3ff7f92fc9a3a801f07a1e76ff5791eaa62c7602c81abd36f5cdc731b3c654f"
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
    if arm == "frozen" and (
        agent.learner.rng.getstate() != frozen_rng
        or agent.runtime.snapshot() != frozen_runtime
        or any(not torch.equal(g.get_state(), old) for g, old in zip(
            agent.learner.generators, frozen_generators, strict=True,
        ))
        or any(not torch.equal(v, frozen_state[k])
               for k, v in agent.learner.loss.state_dict().items())
    ):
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


def unpack_verified(archive, destination):
    with Path(archive).open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != ARCHIVE_SHA256:
        raise ValueError("Frozen artifact archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or any(
            Path(name).is_absolute() or ".." in Path(name).parts for name in names
        ):
            raise ValueError("Unsafe or duplicate archive path")
        bundle.extractall(destination)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_episode(row, domain, learn):
    actions = row["executed_actions"]
    require(1 <= len(actions) == row["actions"] <= 100, "Episode length mismatch")
    require(all(type(a) is int and 0 <= a < (7, 2)[domain] for a in actions),
            "Illegal recorded action")
    require(hashlib.sha256(bytes(actions)).hexdigest() == row["action_sha256"],
            "Episode action digest mismatch")
    require(row["learn"] is learn and (row["terminated"] or row["truncated"]),
            "Episode boundary mismatch")
    success = (row["terminated"] if domain == 0 else
               row["truncated"] and not row["terminated"] and len(actions) == 100)
    require(row["physical_success"] == success, "Physical success flag mismatch")


def check_point(point, domain, seeds):
    rows = point["episodes"]
    require([r["seed"] for r in rows] == list(seeds), "Monitor reset stream mismatch")
    for row in rows:
        check_episode(row, domain, False)
    require(point["actions"] == sum(r["actions"] for r in rows)
            and point["success"] == mean(r["physical_success"] for r in rows),
            "Monitor aggregate mismatch")


def audit_inputs(inputs, prior, versions):
    nav = inputs / "navigation"
    training = read_rows(nav / "training.jsonl")
    evaluation = read_rows(nav / "evaluation.jsonl")
    cart = json.loads((inputs / "cartpole/summary.json").read_text())
    require(cart["source"] == prior["source"] and cart["versions"] == versions
            and cart["scientific_pass"] is False and cart["all_seeds_competent"],
            "CartPole provenance or competence mismatch")
    require(read_rows(inputs / "cartpole/evaluation.jsonl") == cart["results"],
            "CartPole trace mismatch")
    require([r["seed"] for r in prior["results"]] == list(SEEDS)
            and [r["seed"] for r in cart["results"]] == list(SEEDS),
            "Model seed mismatch")
    expected_points = []
    nav_actions = cart_actions = files = 0
    for index, (result, confirmation) in enumerate(zip(
        prior["results"], cart["results"], strict=True,
    )):
        seed = SEEDS[index]
        base = 85_000_000 + index * 1_000_000
        rows = [r for r in training if r["model_seed"] == seed]
        require([r["seed"] for r in rows] == list(range(base, base + len(rows))),
                "Navigation training reset stream mismatch")
        for row in rows:
            check_episode(row, 0, True)
            require(row["arm"] == ARM, "Training arm mismatch")
        require(sum(r["actions"] for r in rows) == result["training_actions"] == 32768
                and result["optimizer_updates"] == 8192
                and result["next_reset_seed"] == base + len(rows),
                "Navigation training accounting mismatch")
        require([p["train_actions"] for p in result["curve"]]
                == list(range(0, 32769, 8192)), "Navigation evaluation schedule mismatch")
        for point in result["curve"]:
            check_point(point, 0, range(base + 500_000, base + 500_040))
            expected_points.append(dict(point, domain=0, seed=seed, arm=ARM))
            nav_actions += point["actions"]
        require(result["domain"] == 0 and result["arm"] == ARM and result["qualifies"]
                and result["final_success"] == result["curve"][-1]["success"] >= .90,
                "Navigation competence mismatch")
        path = nav / f"final-0-{seed}-{ARM}"
        hashes = digests(path)
        require(hashes == result["final_digests"] and bool(hashes),
                "Frozen checkpoint file digest mismatch")
        files += len(hashes)
        historical = confirmation["historical_check"]
        check_point(historical, 1, range(95_500_000 + index * 1_000_000,
                                        95_500_040 + index * 1_000_000))
        fresh = confirmation["fresh"]
        check_point(fresh, 1, range(115_500_000 + index * 1_000_000,
                                   115_500_100 + index * 1_000_000))
        require(confirmation["qualifies"] and fresh["success"] >= .90,
                "CartPole competence mismatch")
        cart_actions += historical["actions"] + fresh["actions"]
    require(evaluation == expected_points and len(evaluation) == 15,
            "Navigation trace mismatch")
    require(sum(r["actions"] for r in training) == prior["actual_training_actions"] == 98304
            and prior["actual_optimizer_updates"] == 24576
            and nav_actions == prior["actual_evaluation_actions"]
            and prior["actual_evaluation_episodes"] == 600
            and cart_actions == cart["actual_evaluation_actions"]
            and cart["actual_evaluation_episodes"] == 420
            and cart["actual_training_actions"] == cart["actual_optimizer_updates"] == 0,
            "Dual competence accounting mismatch")
    return {"archive_sha256": ARCHIVE_SHA256, "checkpoint_files": files,
            "navigation_training_rows": len(training), "navigation_eval_points": 15,
            "navigation_eval_actions": nav_actions, "cartpole_eval_actions": cart_actions,
            "evaluation_episodes": 1020}


def run(inputs, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    if source["tracked_worktree_dirty"] is not False or versions != VERSIONS:
        raise ValueError("Require clean source and frozen dependencies")
    inputs, output = Path(inputs), Path(output)
    raw = (inputs / "navigation/summary.json").read_bytes()
    summary_hash = hashlib.sha256(raw).hexdigest()
    prior = json.loads(raw)
    if (prior["source"] != {"commit": SOURCE, "tracked_worktree_dirty": False}
            or prior["versions"] != versions or prior["scientific_pass"] is not False):
        raise ValueError("Frozen provenance mismatch")
    audit = audit_inputs(inputs, prior, versions)
    print(json.dumps({"input_audit": audit, "navigation_summary_sha256": summary_hash}),
          flush=True)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = {
        "source": source, "versions": versions, "scientific_pass": False,
        "kind": "gate_a_sequential_replay_pilot", "input_source": SOURCE,
        "input_summary_sha256": summary_hash, "input_audit": audit,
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
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        unpack_verified(args.archive, directory)
        run(directory, args.output)
