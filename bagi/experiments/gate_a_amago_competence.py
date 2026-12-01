"""Matched exploratory competence pilot; no sequential/held-out claims."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from statistics import mean, stdev

from bagi.agents.amago_competence_contract import Pilot, block_limits, check_fit

PROFILE = "competence-v1"


def write_row(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked_save(client, path, *, slot):
    result = client.call("save", slot=slot)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    require(result["sha256"] == digest, "checkpoint digest mismatch")
    require(result["status"] == client.call("status"), "checkpoint mutated state")
    return result


def fit(python, output, domain, seed, pilot, base, monitor, *, client_type, episode, on_monitor=None):
    """Drive existing public native wrapper with exact actual-action budgets."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    mid = output / "midpoint.pt"
    events = output / "worker_events.jsonl"
    cursor, spent, updates = base, 0, 0
    lengths, rows, curve = {}, [], []
    sample_episodes, presentations = [0, 0], [0, 0]
    mid_result = None
    with ((output / "native_trace.jsonl").open("x") as trace,
          (output / "episodes.jsonl").open("x") as ep_log,
          (output / "monitor.jsonl").open("x") as monitor_log,
          (output / "checkpoints.jsonl").open("x") as checkpoints):
        client = client_type(python, mid, events, seed=seed, profile=PROFILE)
        try:
            for point in range(0, pilot.budget + 1, pilot.interval):
                require(spent == point, "native action grid mismatch")
                before = client.call("status")
                evaluation = []
                for reset in monitor:
                    row = episode(client, domain, False, output, trace, reset_seed=reset,
                                  retry=False, retain_packet=False, full_digest=False)
                    evaluation.append(row)
                    write_row(ep_log, row)
                after = client.call("status")
                require(before["training_digest"] == after["training_digest"],
                        "monitor changed training state")
                result = {"train_actions": spent,
                          "success": mean(r["physical_success"] for r in evaluation),
                          "actions": sum(r["actions"] for r in evaluation), "episodes": evaluation}
                curve.append(result)
                write_row(monitor_log, result)
                if on_monitor is not None:
                    on_monitor(client, result, output)
                if point == pilot.budget:
                    break
                if point == pilot.budget // 2:
                    mid_result = checked_save(client, mid, slot="midpoint")
                    write_row(checkpoints, {"slot": "midpoint", "next_reset_seed": cursor,
                                            **mid_result})
                    client.close()
                    client = None
                    client = client_type(python, mid, events, seed=seed, profile=PROFILE, resume=True)
                    require(client.call("status") == mid_result["status"], "midpoint restore mismatch")
                    require(cursor == base + mid_result["status"]["train_episodes"][domain],
                            "restored native reset cursor mismatch")
                for _ in range(pilot.interval // pilot.block):
                    lengths_in_block = []
                    while True:
                        remaining, limit = block_limits(pilot.block, lengths_in_block, pilot.horizon)
                        if not remaining:
                            break
                        row = episode(client, domain, True, output, trace, reset_seed=cursor,
                                      limit=limit, retry=False, retain_packet=False, full_digest=False)
                        require(row["seed"] == cursor and row["domain"] == domain and row["learn"],
                                "wrong native episode identity")
                        lengths_in_block.append(row["actions"])
                        block_limits(pilot.block, lengths_in_block, pilot.horizon)
                        require(row["episode_id"] not in lengths, "duplicate train episode")
                        lengths[row["episode_id"]] = row["actions"]
                        rows.append(row)
                        write_row(ep_log, row)
                        spent += row["actions"]
                        cursor += 1
                    counts = [0, 0]
                    counts[domain] = pilot.batch
                    for _ in range(pilot.updates):
                        outcome = client.call("update", counts=counts, digest=False)
                        updates += 1
                        require(math.isfinite(outcome["loss"]), "nonfinite update")
                        samples = outcome["sample_ids"]
                        require(len(samples) == pilot.batch and all(d == domain and i in lengths
                                for d, i in samples), "wrong sample identity")
                        sample_episodes[domain] += len(samples)
                        presentations[domain] += sum(lengths[i] for _, i in samples)
                        status = outcome["status"]
                        require(status["updates"] == status["target_updates"] == updates,
                                "optimizer/target count mismatch")
                        require(status["replay_episodes"] == sample_episodes
                                and status["replay_transitions"] == presentations,
                                "actual replay accounting mismatch")
                    status = client.call("status", digest=False)
                    require(status["train_actions"][domain] == spent, "worker native counter mismatch")
                    print(json.dumps({"domain": domain, "seed": seed, "actions": spent,
                                      "updates": updates}), flush=True)
            final = checked_save(client, output / "final.pt", slot="final")
            write_row(checkpoints, {"slot": "final", "next_reset_seed": cursor, **final})
        finally:
            if client is not None:
                client.close()
    require(mid_result is not None, "midpoint missing")
    # Independent full-fit accounting (base/monitor can be engineering-only).
    require(sum(r["actions"] for r in rows) == pilot.budget, "native total mismatch")
    require([r["seed"] for r in rows] == list(range(base, cursor)), "reset stream mismatch")
    require(updates == pilot.budget // pilot.block * pilot.updates, "update budget mismatch")
    require(sample_episodes[domain] == updates * pilot.batch, "sample budget mismatch")
    values = [p["success"] for p in curve]
    auc = sum((a + b) / 2 for a, b in pairwise(values)) / (len(values) - 1)
    return {"domain": domain, "seed": seed, "arm": "amago", "curve": curve,
            "success_auc": auc, "final_success": values[-1], "qualifies": values[-1] >= 0.9,
            "training_actions": spent, "optimizer_updates": updates,
            "replay_presentations": sum(presentations), "sampled_episodes": sample_episodes,
            "evaluation_actions": sum(p["actions"] for p in curve),
            "evaluation_episodes": sum(len(p["episodes"]) for p in curve),
            "next_reset_seed": cursor, "midpoint_sha256": mid_result["sha256"],
            "final_sha256": final["sha256"]}


def run(output, python, *, smoke=False):
    from bagi.experiments.gate_a_amago_live import Client, episode
    from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
    from bagi.experiments.gate_a_replay_competence import run as comparator
    from bagi.workshop_runtime import source_revision

    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "require exact clean native source and dependencies")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    p = Pilot(seeds=(151,), budget=16, block=8, interval=8, updates=2, eval_count=1) if smoke else Pilot()
    manifest = {"source": source, "versions": versions, "kind": "amago_competence_smoke" if smoke
                else "gate_a_amago_matched_competence", "scientific_pass": False,
                "profile": PROFILE, "config": asdict(p), "smoke": smoke}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    with (root / "amago_results.jsonl").open("x") as log:
        for domain in (0, 1):
            for index, seed in enumerate(p.seeds):
                base, monitor = p.streams(domain, index)
                if smoke:
                    base = 1900001000 + domain * 1000
                    monitor = (base + 500,)
                result = fit(python, root / f"amago-{domain}-{seed}", domain, seed, p, base, monitor,
                             client_type=Client, episode=episode)
                if not smoke:
                    episodes = [json.loads(x) for x in (root / f"amago-{domain}-{seed}" /
                                "episodes.jsonl").read_text().splitlines()]
                    check_fit(p, domain, index, [r for r in episodes if r["learn"]],
                              result["next_reset_seed"], result["optimizer_updates"],
                              result["sampled_episodes"], result["curve"])
                results.append(result)
                write_row(log, result)
    if not smoke:
        other = comparator(root / "comparator", seeds=p.seeds, budget=p.budget, interval=p.interval,
                           block=p.block, updates_per_block=p.updates, eval_count=p.eval_count,
                           arms=("failure_weighted",), domains=(0, 1))
        results.extend(other["results"])
    comparison = []
    for domain in (0, 1):
        group = [r for r in results if r["domain"] == domain and r["arm"] == "amago"]
        item = {"domain": domain, "auc_mean": mean(r["success_auc"] for r in group),
                "all_seeds_competent": all(r["qualifies"] for r in group)}
        if not smoke:
            matches = {r["seed"]: r for r in results if r["domain"] == domain
                       and r["arm"] == "failure_weighted"}
            paired = [r["success_auc"] - matches[r["seed"]]["success_auc"] for r in group]
            item.update(paired_auc_delta=paired, mean_delta=mean(paired), sd_delta=stdev(paired),
                        comparator_competent=all(r["qualifies"] for r in matches.values()))
        comparison.append(item)
    summary = {**manifest, "results": results, "comparison": comparison,
               "actual_training_actions": sum(r["training_actions"] for r in results),
               "actual_optimizer_updates": sum(r["optimizer_updates"] for r in results),
               "actual_replay_presentations": sum(r["replay_presentations"] for r in results),
               "actual_evaluation_actions": sum(r["evaluation_actions"] for r in results),
               "actual_evaluation_episodes": sum(r["evaluation_episodes"] for r in results)}
    expected = p.totals(1 if smoke else 2)
    require(summary["actual_training_actions"] == expected["native_train_actions"]
            and summary["actual_optimizer_updates"] == expected["optimizer_updates"]
            and summary["actual_evaluation_episodes"] == expected["evaluation_episodes"],
            "aggregate budget mismatch")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--learner-python", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.output, args.learner_python, smoke=args.smoke)
