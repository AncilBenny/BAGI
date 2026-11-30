"""Retrospective nonlinear loss response to one hypothetical Adam direction."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import tempfile
from importlib.metadata import version
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch

from bagi.agents.torchrl_recurrent import FailureWeightedDQN
from bagi.experiments.adam_halfspace import project_descent
from bagi.experiments.gate_a_adam_probe import adam_direction, clipped, cosine, flatten, gradients
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_feature_anchor import FeatureAnchorDQN
from bagi.experiments.gate_a_feature_outcome_probe import (
    STAGES,
    audit_feature,
    checkpoint,
    equal_state,
    unpack_feature,
)
from bagi.experiments.gate_a_plastic_retention import weighted_gradients
from bagi.experiments.gate_a_replay_competence import SEEDS, counters
from bagi.experiments.gate_a_replay_match import CarryB4
from bagi.experiments.gate_a_representation_probe import domain_metrics
from bagi.experiments.gate_a_retention import rows, same_replay
from bagi.experiments.gate_a_sequential_replay import (
    ARM,
    SOURCE,
    audit_inputs,
    digests,
    require,
    unpack_verified,
)
from bagi.workshop_runtime import source_revision

PRIOR_SOURCE = "79408a9a66290a95a2ca1ff3fdffdefa38ad9c4b"
PRIOR_SHA = "d46a6eff3009c4d8eac05f27deabe507aa709ade093aa8589051390202e4c161"
BATCHES = 16


def prior_records(archive, versions):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == PRIOR_SHA,
                "Prior diagnostic digest mismatch")
    with ZipFile(archive) as bundle:
        require(bundle.namelist() == ["summary.json"] and bundle.testzip() is None,
                "Prior archive membership mismatch")
        s = json.loads(bundle.read("summary.json"))
    require(s["source"] == {"commit": PRIOR_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and s["actual_gradient_pairs"] == 192
            and s["actual_training_actions"] == s["actual_optimizer_updates"]
            == s["actual_evaluation_actions"] == s["actual_evaluation_episodes"] == 0
            and [(r["seed"], r["stage"]) for r in s["results"]]
            == [(seed, stage) for seed in SEEDS for stage in STAGES],
            "Prior diagnostic provenance mismatch")
    require(all(r["optimizer"]["pairs"] == len(r["optimizer"]["records"]) == BATCHES
                for r in s["results"]), "Prior pair count")
    return {(r["seed"], r["stage"]): r["optimizer"]["records"] for r in s["results"]}


@torch.no_grad()
def losses(model, batches):
    result = {}
    for name, (a, b) in batches.items():
        for domain, group, task in ((0, a, "a"), (1, b, "b")):
            value = torch.stack([model.episode_loss(row, domain) for row in group]).mean()
            require(torch.isfinite(value), "Nonfinite counterfactual loss")
            result[name + "_" + task] = float(value)
    return result


@torch.no_grad()
def perturb(parameters, direction, evaluate):
    """Transiently change disposable online tensors; restore even after an exception."""
    original = [p.detach().clone() for p in parameters]
    require(sum(p.numel() for p in parameters) == direction.numel(), "Direction length")
    try:
        offset = 0
        for p, saved in zip(parameters, original, strict=True):
            delta = direction[offset:offset + p.numel()].reshape_as(p)
            p.copy_(saved - delta)
            offset += p.numel()
        actual = flatten([saved - p for p, saved in zip(parameters, original, strict=True)])
        return evaluate(), actual
    finally:
        for p, saved in zip(parameters, original, strict=True):
            p.copy_(saved)


def describe(records):
    result = {}
    for arm in ("unmodified", "projected"):
        result[arm] = {key: mean(r[arm]["delta"][key] for r in records)
                       for key in records[0][arm]["delta"]}
        for split in ("fit", "probe"):
            result[arm][split + "_joint_nonincrease"] = mean(
                r[arm]["delta"][split + "_a"] <= 0 and r[arm]["delta"][split + "_b"] <= 0
                for r in records)
    result["mean_relative_correction"] = mean(r["relative_correction"] for r in records)
    return result


def inspect(model, old, new, registered):
    parameters = tuple(model.policy.parameters())
    opt = tuple(p for g in model.optimizer.param_groups for p in g["params"])
    require(len(opt) == len(parameters)
            and all(p is q for p, q in zip(opt, parameters, strict=True)), "Parameter order")
    state = copy.deepcopy(model.loss.state_dict())
    optimizer = copy.deepcopy(model.optimizer.state_dict())
    teacher = (copy.deepcopy(model.teacher.state_dict())
               if isinstance(model, CarryB4) else None)
    before = (counters(model), model.rng.getstate(), model.episodes,
              model.anchor_presentations if teacher is not None else None)
    rngs = [g.get_state().clone() for g in model.generators]
    torch_rng = torch.random.get_rng_state()
    replay = [rows(buffer) for buffer in model.replay]
    # Match the original inspect_model call order before comparing archived directions.
    domain_metrics(model, old[:32], 0)
    domain_metrics(model, new[:64], 1)
    captured = []
    for index, prior in enumerate(registered):
        a, b = old[2 * index:2 * index + 2], new[4 * index:4 * index + 4]
        # Second disjoint set of exploratory replay episodes, NOT independent holdouts.
        j = index + BATCHES
        batches = {"fit": (a, b),
                   "probe": (old[2 * j:2 * j + 2], new[4 * j:4 * j + 4])}
        ga, gb = gradients(model, a, 0), gradients(model, b, 1)
        aa = gradients(model, a, 0, anchored=True) if teacher is not None else ga
        raw_a, raw_b = flatten(ga), flatten(gb)
        direction = adam_direction(model.optimizer, clipped(weighted_gradients(aa, gb, .25)))
        for name, value in (("adam_a_cosine", cosine(raw_a, direction)),
                            ("adam_b_cosine", cosine(raw_b, direction)),
                            ("adam_norm", float(direction.norm()))):
            require(isclose(prior[name], value, rel_tol=2e-4, abs_tol=2e-6),
                    f"Prior direction did not reproduce: pair={index} {name} "
                    f"prior={prior[name]:.17g} current={value:.17g}")
        captured.append((index, batches, raw_a, raw_b, direction))
    # Do not interleave gradient generation with transient parameter writes.
    require(equal_state(model.loss.state_dict(), state), "Direction capture mutated state")
    output = []
    for index, batches, raw_a, raw_b, direction in captured:
        projected = project_descent(direction, raw_a, raw_b)
        base = losses(model, batches)
        record = {"index": index, "base": base,
                  "fit_episode_ids": [[int(row["episode_id"]) for row in group]
                                      for group in batches["fit"]],
                  "probe_episode_ids": [[int(row["episode_id"]) for row in group]
                                        for group in batches["probe"]],
                  "relative_correction": float((projected - direction).norm())
                  / max(float(direction.norm()), 1e-30)}
        for name, d in (("unmodified", direction), ("projected", projected)):
            after, actual = perturb(parameters, d, lambda batches=batches: losses(model, batches))
            require(equal_state(model.loss.state_dict(), state), "Online/target restore mismatch")
            record[name] = {"delta": {k: after[k] - base[k] for k in base},
                            "computed_norm": float(d.norm()),
                            "temporary_actual_norm": float(actual.norm()),
                            "computed_cosines": [cosine(raw_a, d), cosine(raw_b, d)],
                            "temporary_actual_cosines": [cosine(raw_a, actual),
                                                         cosine(raw_b, actual)],
                            "linear_predicted_delta": [-float(raw_a @ d), -float(raw_b @ d)]}
        output.append(record)
    require(equal_state(model.loss.state_dict(), state)
            and equal_state(model.optimizer.state_dict(), optimizer)
            and before == (counters(model), model.rng.getstate(), model.episodes,
                           model.anchor_presentations if teacher is not None else None)
            and all(torch.equal(g.get_state(), v)
                    for g, v in zip(model.generators, rngs, strict=True))
            and torch.equal(torch.random.get_rng_state(), torch_rng)
            and all(same_replay(old_rows, rows(buf))
                    for old_rows, buf in zip(replay, model.replay, strict=True)),
            "Probe mutated checkpoint state")
    if teacher is not None:
        require(equal_state(model.teacher.state_dict(), teacher), "Teacher mutated")
    return {"pairs": len(output), "summary": describe(output), "records": output}


def run(initial_archive, feature_archive, prior_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    registered = prior_records(prior_archive, versions)
    results = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, feature = root / "initial", root / "feature"
        unpack_verified(initial_archive, initial)
        unpack_feature(feature_archive, feature)
        s = json.loads((initial / "navigation/summary.json").read_text())
        require(s["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and s["versions"] == versions and s["scientific_pass"] is False,
                "Initial provenance")
        initial_audit = audit_inputs(initial, s, versions)
        _, feature_audit = audit_feature(feature, versions)
        original = [digests(p) for p in (initial, feature)]
        for seed in SEEDS:
            pre_path = root / f"{seed}-pre"
            shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", pre_path)
            pre = FailureWeightedDQN.load(pre_path / "learner")
            models = []
            for stage, cls in zip(STAGES, (FailureWeightedDQN, CarryB4, FeatureAnchorDQN,
                                          FailureWeightedDQN), strict=True):
                path = root / f"{seed}-{stage}"
                shutil.copytree(checkpoint(feature, seed, stage), path)
                models.append(cls.load(path / "learner"))
            frozen, carry, anchored, fresh = models
            old, new = rows(pre.replay[0]), rows(carry.replay[1])
            require(len(old) == len(new) == 256 and not len(fresh.replay[0])
                    and all(same_replay(old, rows(m.replay[0])) for m in models[:3])
                    and equal_state(frozen.loss.state_dict(), pre.loss.state_dict())
                    and equal_state(frozen.optimizer.state_dict(), pre.optimizer.state_dict())
                    and all(equal_state(m.teacher.state_dict(), pre.net.state_dict())
                            for m in (carry, anchored)), "Checkpoint/replay provenance")
            for stage, model in zip(STAGES, models, strict=True):
                print(json.dumps({"seed": seed, "stage": stage,
                                  "phase": "reproduce archived directions"}), flush=True)
                result = inspect(model, old, new, registered[seed, stage])
                results.append({"seed": seed, "stage": stage, **result})
                print(json.dumps({"seed": seed, "stage": stage, **result["summary"]}),
                      flush=True)
        require(original == [digests(p) for p in (initial, feature)], "Archives changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_projection_probe", "initial_audit": initial_audit,
               "feature_audit": feature_audit, "prior_sha256": PRIOR_SHA,
               "actual_training_actions": 0, "actual_optimizer_updates": 0,
               "actual_evaluation_actions": 0, "actual_evaluation_episodes": 0,
               "actual_gradient_pairs": sum(r["pairs"] for r in results),
               "temporary_parameter_perturbations": 2 * sum(r["pairs"] for r in results),
               "limitations": "Exploratory archive loss, fixed target weights, recomputed "
                              "Double DQN action selection; no target update or optimizer step.",
               "results": results}
    require(summary["actual_gradient_pairs"] == 192, "Pair budget")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--feature", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.feature, args.prior, args.output)
