"""Source-bound retrospective probe of the completed feature-anchor pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from importlib.metadata import version
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import torch

from bagi.agents.torchrl_recurrent import LEGAL, FailureWeightedDQN, inputs
from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_feature_anchor import MODES, FeatureAnchorDQN
from bagi.experiments.gate_a_replay_competence import SEEDS, counters
from bagi.experiments.gate_a_replay_match import CarryB4
from bagi.experiments.gate_a_representation_probe import (
    feature_metrics,
    inspect_model,
    physical_outcome_map,
    replay_trace_observation_hashes,
)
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

FEATURE_SOURCE = "f8d2a519fd6d73b87f53e307a97c539c8633c35d"
FEATURE_SHA = "eebe24da574a9dcd6f661e80f0fc9da3f6821669510e2375a3b0b24d00bcf8fc"
STAGES = ("frozen", "unchanged", "feature_anchor", "fresh")
COUNTS = {
    "exposure_actions": 393216,
    "training_actions": 294912,
    "optimizer_updates": 73728,
    "replay_presentations": 12198258,
    "anchor_presentations": 707942,
    "feature_pair_presentations": 353971,
    "evaluation_actions": 220047,
    "evaluation_episodes": 4800,
    "a_episode_presentations": 98304,
    "b_episode_presentations": 294912,
    "a_transition_presentations": 707942,
    "b_transition_presentations": 11490316,
}


def unpack_feature(archive, root):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == FEATURE_SHA,
                "Feature archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) == 325 and all(
            not Path(n).is_absolute() and ".." not in Path(n).parts for n in names
        ), "Feature archive membership mismatch")
        require(bundle.testzip() is None, "Feature archive CRC mismatch")
        bundle.extractall(root)

def checkpoint(root, seed, mode):
    arm = "carry" if mode in ("feature_anchor", "unchanged") else mode
    return root / mode / f"final-{seed}-{arm}"


def audit_feature(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": FEATURE_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and [(r["seed"], r["intervention"]) for r in s["results"]]
            == [(seed, mode) for seed in SEEDS for mode in MODES],
            "Feature provenance mismatch")
    files = traces = points = 0
    names = {"summary.json"}
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index + STREAM_OFFSET, 40)
        group = {r["intervention"]: r for r in s["results"] if r["seed"] == seed}
        require(group["feature_anchor"]["curve"][0] == group["unchanged"]["curve"][0]
                == group["frozen"]["curve"][0], "Live initial point mismatch")
        for mode in MODES:
            r = group[mode]
            arm = "carry" if mode in ("feature_anchor", "unchanged") else mode
            require(r["arm"] == arm, "Arm mismatch")
            path = checkpoint(root, seed, mode)
            hashes = digests(path)
            require(bool(hashes) and hashes == r["final_digests"], "Checkpoint hashes")
            names.update(str(path.relative_to(root) / n) for n in hashes)
            files += len(hashes)
            exposure_path = root / mode / f"exposure-{seed}.jsonl"
            eval_path = root / mode / f"evaluation-{seed}.jsonl"
            names.update(str(p.relative_to(root)) for p in (exposure_path, eval_path))
            exposure = read_rows(exposure_path)
            require([x["seed"] for x in exposure] == list(range(base, base + len(exposure)))
                    and r["next_reset_seed"] == base + len(exposure), "Exposure cursor")
            for x in exposure:
                check_episode(x, 1, mode != "frozen")
                require(x["model_seed"] == seed and x["arm"] == arm, "Trace identity")
            require(sum(x["actions"] for x in exposure) == r["exposure_actions"] == 32768
                    and (r["training_actions"], r["optimizer_updates"])
                    == ((0, 0) if mode == "frozen" else (32768, 8192)), "Budget mismatch")
            curve = r["curve"]
            require([p["exposure_actions"] for p in curve] == list(range(0, 32769, 8192)),
                    "Monitor schedule")
            for point in curve:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
            require(read_rows(eval_path) == [dict(p, seed=seed, arm=arm) for p in curve]
                    and r["evaluation_episodes"] == 400 and r["evaluation_actions"]
                    == sum(p[d]["actions"] for p in curve for d in ("a", "b")),
                    "Evaluation trace mismatch")
            a, b = ([p[d]["success"] for p in curve] for d in ("a", "b"))
            require((r["a_initial"], r["a_final"], r["a_worst_loss"], r["b_final"])
                    == (a[0], a[-1], a[0] - min(a), b[-1])
                    and isclose(r["b_auc"], auc(b), rel_tol=0, abs_tol=1e-14),
                    "Recomputed learning metrics mismatch")
            require(r["a_transition_presentations"] + r["b_transition_presentations"]
                    == r["replay_presentations"]
                    and r["a_transition_presentations"] == r["anchor_presentations"]
                    and r["feature_pair_presentations"]
                    == (r["anchor_presentations"] if mode == "feature_anchor" else 0)
                    and r["a_episode_presentations"] == (16384 if arm == "carry" else 0)
                    and r["b_episode_presentations"] == (0 if mode == "frozen" else 32768),
                    "Replay and anchor accounting mismatch")
            traces += len(exposure)
            points += len(curve)
    require(names == {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
            and (files, traces, points) == (300, 18918, 60), "Unexpected archive contents")
    for key, expected in COUNTS.items():
        require(sum(r[key] for r in s["results"]) == s["actual_" + key] == expected,
                "Aggregate mismatch: " + key)
    return s, {"checkpoint_files": files, "exposure_rows": traces, "monitor_points": points,
               "archive_sha256": FEATURE_SHA}


def equal_state(left, right):
    """Exact tensor/container equality without ambiguous tensor truth values."""
    if torch.is_tensor(left):
        return torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            equal_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(
            equal_state(a, b) for a, b in zip(left, right, strict=True))
    return left == right


@torch.no_grad()
def head_metrics(current, reference, head, teacher):
    """Counterfactual tensor substitutions, never executed native actions."""
    q_ref = teacher(reference)

    def measure(q):
        require(torch.isfinite(q).all() and q.shape == q_ref.shape, "Invalid legal Q")
        top = q.topk(2, dim=-1).values
        return {"teacher_agreement": float((q.argmax(-1) == q_ref.argmax(-1)).float().mean()),
                "mean_abs_q_error": float((q - q_ref).abs().mean()),
                "median_action_margin": float((top[:, 0] - top[:, 1]).median())}

    return {"teacher": measure(q_ref), "actual": measure(head(current)),
            "teacher_head_current_features": measure(teacher(current)),
            "current_head_teacher_features": measure(head(reference))}


@torch.no_grad()
def full_old_metrics(model, pre, old):
    features, reference = [], []
    for row in old:
        n = int(row["length"])
        obs = row["observations"][:n]
        for learner, destination in ((model, features), (pre, reference)):
            h = learner.net.lstm(obs.unsqueeze(0))[0][0]
            legal_q = learner.net.head(h)[:, :LEGAL[0]]
            native_q = learner.policy(inputs(obs, LEGAL[0]))["action_value"][0, :, :LEGAL[0]]
            require(torch.allclose(legal_q, native_q, atol=2e-5, rtol=2e-4),
                    "Reconstructed legal Q differs")
            destination.append(h)
    h, ref = torch.cat(features), torch.cat(reference)
    metric = head_metrics(h, ref, lambda x: model.net.head(x)[:, :LEGAL[0]],
                          lambda x: pre.net.head(x)[:, :LEGAL[0]])
    return {"episodes": len(old), "transitions": len(h),
            "normalized_feature_error": float((h - ref).square().mean()
                                              / ref.square().mean().clamp_min(1e-6)),
            **feature_metrics(h), "q_counterfactual": metric}


def inspect_seed(root, initial, scratch, seed, records):
    classes = (FailureWeightedDQN, CarryB4, FeatureAnchorDQN, FailureWeightedDQN)
    models = []
    for mode, cls in zip(STAGES, classes, strict=True):
        dest = scratch / mode
        shutil.copytree(checkpoint(root, seed, mode), dest)
        learner = cls.load(dest / "learner")
        r = records[mode]
        require(counters(learner) == tuple(
            a + r[k] for a, k in zip(r["initial_counters"],
                ("training_actions", "optimizer_updates", "replay_presentations"), strict=True)),
                "Checkpoint counters mismatch")
        require({int(v["step"]) for v in learner.optimizer.state.values()}
                == {learner.updates}, "Adam clock mismatch")
        models.append(learner)
    pre_path = scratch / "original-pre"
    shutil.copytree(initial / "navigation" / f"final-0-{seed}-{ARM}", pre_path)
    pre = FailureWeightedDQN.load(pre_path / "learner")
    frozen, unchanged, feature, fresh = models
    old, new = rows(pre.replay[0]), rows(unchanged.replay[1])
    # Bind the shared B replay to actual public CartPole histories and physical
    # outcomes from the unchanged live-control exposure trace.  The diagnostic
    # must not infer terminal outcomes from reward or action sequences alone.
    traces = read_rows(root / "unchanged" / f"exposure-{seed}.jsonl")
    observation_by_seed, replay_audit = replay_trace_observation_hashes(traces)
    outcome_by_observation, trace_audit = physical_outcome_map(
        traces, observation_by_seed)
    require(replay_audit["cartpole_trace_replay_episodes"] > 0
            and trace_audit["unique_observation_histories"] > 0,
            "Missing verified public B outcome histories")
    require(len(old) == len(new) == 256 and not len(fresh.replay[0])
            and not len(frozen.replay[1]) and not len(pre.replay[1])
            and all(same_replay(old, rows(m.replay[0])) for m in models[:3]),
            "Replay identity mismatch")
    require(equal_state(frozen.loss.state_dict(), pre.loss.state_dict())
            and equal_state(frozen.optimizer.state_dict(), pre.optimizer.state_dict())
            and counters(frozen) == counters(pre) and frozen.rng.getstate() == pre.rng.getstate()
            and all(torch.equal(a.get_state(), b.get_state()) for a, b in
                    zip(frozen.generators, pre.generators, strict=True)), "Frozen/pre mismatch")
    for learner in (unchanged, feature):
        require(equal_state(learner.teacher.state_dict(), pre.net.state_dict()),
                "Teacher differs from original A model")
        require(learner.anchor_presentations == records[
            "unchanged" if learner is unchanged else "feature_anchor"]["anchor_presentations"],
            "Anchor checkpoint count mismatch")
    output = []
    for stage, model in zip(STAGES, models, strict=True):
        teacher = ({k: v.clone() for k, v in model.teacher.state_dict().items()}
                   if isinstance(model, CarryB4) else None)
        # Existing native loss and analytic Adam implementation: 16 fixed 2A/4B pairs.
        metrics = inspect_model(model, old, new, outcome_by_observation)
        full = full_old_metrics(model, pre, old)
        if teacher is not None:
            require(equal_state(model.teacher.state_dict(), teacher), "Probe mutated teacher")
        output.append({"seed": seed, "stage": stage, **metrics, "full_old_replay": full})
    return output


def run(initial_archive, feature_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, feature = root / "initial", root / "feature"
        unpack_verified(initial_archive, initial)
        unpack_feature(feature_archive, feature)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        s, feature_audit = audit_feature(feature, versions)
        before = [digests(p) for p in (initial, feature)]
        results = []
        for seed in SEEDS:
            group = {r["intervention"]: r for r in s["results"] if r["seed"] == seed}
            results.extend(inspect_seed(feature, initial, root / str(seed), seed, group))
        require(before == [digests(p) for p in (initial, feature)], "Frozen archives changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_feature_outcome_probe", "initial_audit": initial_audit,
               "feature_audit": feature_audit, "actual_training_actions": 0,
               "actual_optimizer_updates": 0, "actual_evaluation_actions": 0,
               "actual_evaluation_episodes": 0,
               "actual_gradient_pairs": sum(r["optimizer"]["pairs"] for r in results),
               "limitations": "Retrospective common replay, no native fit; frozen and fresh "
                              "mixed gradients are counterfactual; head swaps not actions; "
                              "fresh feature coordinates are not causally comparable.",
               "results": results}
    require(summary["actual_gradient_pairs"] == 192, "Gradient-pair budget")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for record in results:
        print(json.dumps({"seed": record["seed"], "stage": record["stage"],
                          "full_old_replay": record["full_old_replay"],
                          "optimizer": {k: v for k, v in record["optimizer"].items()
                                        if k != "records"}}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--feature", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.feature, args.output)
