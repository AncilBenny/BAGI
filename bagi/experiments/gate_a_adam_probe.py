"""Frozen optimizer-direction diagnostics; no native execution or learning updates."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_plastic_retention import weighted_gradients
from bagi.experiments.gate_a_replay_competence import SEEDS, counters
from bagi.experiments.gate_a_replay_match import NEW, CarryB4, FreshB2
from bagi.experiments.gate_a_retention import rows, same_replay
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
    streams,
    unpack_verified,
)
from bagi.workshop_runtime import source_revision

PRIOR_SOURCE = "8a0eae06c094efabbf38ad5cd19a8149e2c05dfb"
PRIOR_SHA = "dd5233ef4f4fda8f69cdbfa91d9a7a57df2571b273a9b0e91b1c1ce4f1c24383"


def unpack_match(archive, destination):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == PRIOR_SHA,
                "Replay match archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) and all(
            not Path(name).is_absolute() and ".." not in Path(name).parts for name in names
        ), "Unsafe archive paths")
        bundle.extractall(destination)


def audit_match(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": PRIOR_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and len(s["results"]) == 6, "Replay match provenance mismatch")
    files = traces = points = 0
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index + STREAM_OFFSET, 40)
        for mode in NEW:
            result, = [r for r in s["results"]
                       if r["seed"] == seed and r["intervention"] == mode]
            arm = "carry" if mode == "carry_b4" else "fresh"
            exposure = read_rows(root / mode / f"exposure-{seed}.jsonl")
            require(result["arm"] == arm and
                    [r["seed"] for r in exposure] == list(range(base, base + len(exposure))),
                    "Exposure identity mismatch")
            for row in exposure:
                check_episode(row, 1, True)
                require(row["model_seed"] == seed and row["arm"] == arm, "Trace identity mismatch")
            require(sum(r["actions"] for r in exposure) == result["exposure_actions"]
                    == result["training_actions"] == 32768
                    and result["optimizer_updates"] == 8192, "Exposure count mismatch")
            curve = result["curve"]
            require([p["exposure_actions"] for p in curve] == list(range(0, 32769, 8192)),
                    "Monitor schedule mismatch")
            for point in curve:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
            a = [p["a"]["success"] for p in curve]
            b = [p["b"]["success"] for p in curve]
            require((a[0], a[-1], a[0] - min(a), b[-1], auc(b)) ==
                    (result["a_initial"], result["a_final"], result["a_worst_loss"],
                     result["b_final"], result["b_auc"]), "Prior metric mismatch")
            require(read_rows(root / mode / f"evaluation-{seed}.jsonl")
                    == [dict(p, seed=seed, arm=arm) for p in curve]
                    and result["evaluation_episodes"] == 400
                    and result["evaluation_actions"] ==
                    sum(p[d]["actions"] for p in curve for d in ("a", "b")),
                    "Monitor trace mismatch")
            hashes = digests(root / mode / f"final-{seed}-{arm}")
            require(bool(hashes) and hashes == result["final_digests"], "Checkpoint digest mismatch")
            require(result["a_transition_presentations"] == result["anchor_presentations"]
                    and result["a_transition_presentations"] + result["b_transition_presentations"]
                    == result["replay_presentations"], "Replay split mismatch")
            files += len(hashes)
            traces += len(exposure)
            points += len(curve)
    for key, count in (("training_actions", 196608), ("optimizer_updates", 49152),
                       ("replay_presentations", 5849764), ("anchor_presentations", 353971),
                       ("evaluation_actions", 136992), ("evaluation_episodes", 2400)):
        require(sum(r[key] for r in s["results"]) == s["actual_" + key] == count,
                "Aggregate mismatch")
    return {"archive_sha256": PRIOR_SHA, "checkpoint_files": files,
            "trace_rows": traces, "monitor_points": points}


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors])


def clipped(gradients, limit=10.):
    norm = flatten(gradients).norm()
    require(torch.isfinite(norm), "Nonfinite gradient")
    return [g.detach() * min(1., limit / (float(norm) + 1e-6)) for g in gradients]


def adam_direction(optimizer, gradients, *, reset=False):
    """Compute the hypothetical descent vector, without calling optimizer.step."""
    output = []
    index = 0
    for group in optimizer.param_groups:
        require(not group.get("amsgrad") and not group.get("maximize")
                and not group.get("weight_decay"), "Unsupported Adam configuration")
        beta1, beta2 = group["betas"]
        for param in group["params"]:
            g = gradients[index]
            index += 1
            state = optimizer.state.get(param, {})
            if reset or not state:
                m, v, step = torch.zeros_like(g), torch.zeros_like(g), 1
            else:
                m, v = state["exp_avg"], state["exp_avg_sq"]
                step = int(state["step"]) + 1
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g.square()
            direction = -group["lr"] * (m / (1 - beta1 ** step)) / (
                (v / (1 - beta2 ** step)).sqrt() + group["eps"])
            output.append(direction.detach())
    require(index == len(gradients), "Optimizer parameter count mismatch")
    return flatten(output)


def cosine(a, b):
    norm = float(a.norm() * b.norm())
    return float(a @ b) / norm if norm else 0.


def gradients(model, episodes, domain, *, anchored=False):
    losses = []
    for row in episodes:
        loss = model.episode_loss(row, domain)
        if anchored:
            loss = loss + model.anchor_loss(row)
        losses.append(loss)
    return torch.autograd.grad(torch.stack(losses).mean(), tuple(model.policy.parameters()))


def probe(model, old, new):
    params = tuple(model.policy.parameters())
    opt_params = tuple(p for g in model.optimizer.param_groups for p in g["params"])
    require(len(params) == len(opt_params) and all(p is q for p, q in zip(
        params, opt_params, strict=True)), "Optimizer parameter order mismatch")
    before = (counters(model), model.rng.getstate(),
              [g.get_state().clone() for g in model.generators])
    records = []
    # 64 paired batches: two A and four B episodes in sorted episode-ID order.
    for offset in range(64):
        ga = gradients(model, old[2 * offset:2 * offset + 2], 0)
        gb = gradients(model, new[4 * offset:4 * offset + 4], 1)
        a, b = flatten(ga), flatten(gb)
        # Report raw A TD and the actual anchored A objective separately.
        aa = (gradients(model, old[2 * offset:2 * offset + 2], 0, anchored=True)
              if isinstance(model, CarryB4) else ga)
        anchor = flatten(aa)
        mixed = clipped(weighted_gradients(aa, gb, .25))
        b_only = clipped(gb)
        directions = {"mixed_raw": flatten(mixed),
                      "mixed_adam": adam_direction(model.optimizer, mixed),
                      "mixed_reset_adam": adam_direction(model.optimizer, mixed, reset=True),
                      "b_only_adam": adam_direction(model.optimizer, b_only)}
        record = {"raw_a_b_cosine": cosine(a, b),
                  "anchor_b_cosine": cosine(anchor, b)}
        for name, direction in directions.items():
            require(torch.isfinite(direction).all(), "Nonfinite hypothetical direction")
            record[name + "_a_cosine"] = cosine(a, direction)
            record[name + "_b_cosine"] = cosine(b, direction)
            record[name + "_norm"] = float(direction.norm())
        records.append(record)
    require(counters(model) == before[0] and model.rng.getstate() == before[1]
            and all(torch.equal(g.get_state(), state) for g, state in
                    zip(model.generators, before[2], strict=True)), "Probe changed counters/RNG")
    summary = {key: mean(row[key] for row in records) for key in records[0]}
    for name in ("mixed_raw", "mixed_adam", "mixed_reset_adam", "b_only_adam"):
        summary[name + "_a_conflict_fraction"] = mean(row[name + "_a_cosine"] > 0 for row in records)
        summary[name + "_b_conflict_fraction"] = mean(row[name + "_b_cosine"] > 0 for row in records)
    return {"pairs": len(records), "means": summary, "records": records}


def inspect_seed(initial, match, scratch, seed):
    paths = (initial / "navigation" / f"final-0-{seed}-{ARM}",
             match / "carry_b4" / f"final-{seed}-carry",
             match / "fresh_b2" / f"final-{seed}-fresh")
    models = []
    for index, (path, cls) in enumerate(zip(paths, (FailureWeightedDQN, CarryB4, FreshB2), strict=True)):
        copy = scratch / str(index)
        shutil.copytree(path, copy)
        models.append(cls.load(copy / "learner"))
    pre, carry, fresh = models
    old, new = rows(pre.replay[0]), rows(carry.replay[1])
    require(len(old) == len(new) == 256 and same_replay(old, rows(carry.replay[0]))
            and not len(fresh.replay[0]), "Replay identity mismatch")
    before = [{k: v.clone() for k, v in m.loss.state_dict().items()} for m in models]
    optimizer_before = [[{k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}
                         for state in m.optimizer.state.values()] for m in models]
    result = {"seed": seed, "pre": probe(pre, old, new),
              "carry": probe(carry, old, new), "fresh": probe(fresh, old, new)}
    for m, snapshot, opt in zip(models, before, optimizer_before, strict=True):
        require(all(torch.equal(v, snapshot[k]) for k, v in m.loss.state_dict().items()),
                "Probe changed model state")
        for state, prior in zip(m.optimizer.state.values(), opt, strict=True):
            require(state.keys() == prior.keys() and all(
                torch.equal(v, prior[k]) if torch.is_tensor(v) else v == prior[k]
                for k, v in state.items()), "Probe changed Adam state")
    return result


def run(initial_archive, match_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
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
        original = [digests(p) for p in (initial, match)]
        results = [inspect_seed(initial, match, root / str(seed), seed) for seed in SEEDS]
        require(original == [digests(p) for p in (initial, match)], "Frozen inputs changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_adam_direction_probe", "initial_audit": initial_audit,
               "match_audit": match_audit, "actual_training_actions": 0,
               "actual_optimizer_updates": 0, "actual_evaluation_actions": 0,
               "actual_gradient_pairs": 576, "seconds": time.monotonic() - started,
               "results": results}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for result in results:
        for stage in ("pre", "carry", "fresh"):
            print(json.dumps({"seed": result["seed"], "stage": stage,
                              "pairs": result[stage]["pairs"], **result[stage]["means"]}), flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.match, args.output)
