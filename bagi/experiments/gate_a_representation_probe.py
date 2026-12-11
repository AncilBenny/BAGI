"""Read-only recurrent representation, TD-target and Adam diagnostics."""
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
from torch.nn import functional as F

from bagi.agents.torchrl_recurrent import LEGAL, FailureWeightedDQN, inputs
from bagi.experiments.gate_a_adam_probe import adam_direction, clipped, cosine, flatten, gradients
from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_midpoint_adam import MODES, MidpointAdamDQN, curve_metrics
from bagi.experiments.gate_a_plastic_retention import weighted_gradients
from bagi.experiments.gate_a_replay_competence import SEEDS, counters
from bagi.experiments.gate_a_replay_match import CarryB4, audit_prior, unpack_prior
from bagi.experiments.gate_a_retention import rows, same_replay
from bagi.experiments.gate_a_sequential_replay import (
    ARM,
    SOURCE,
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

MID_SOURCE = "7fe658bb6a8354c7b0f815c23fdea4b8fd5a22b3"
MID_SHA = "1de37599077017e04cfe5a4596b24b7e38ffddc420937afaed25f92bf39c4a58"
STAGES = ("pre", "midpoint", "unchanged", *MODES, "fresh4b")
BATCHES = 16


def unpack_mid(archive, root):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == MID_SHA,
                "Midpoint archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) and all(
            not Path(n).is_absolute() and ".." not in Path(n).parts for n in names
        ), "Unsafe archive paths")
        bundle.extractall(root)


def audit_mid(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": MID_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["scientific_pass"] is False
            and len(s["prefixes"]) == 3 and len(s["results"]) == 9,
            "Midpoint provenance mismatch")
    files = traces = points = 0
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index + STREAM_OFFSET, 40)
        prefix, = [p for p in s["prefixes"] if p["seed"] == seed]
        for mode in ("prefix", "unchanged", *MODES):
            if mode == "prefix":
                record, start, curve = prefix, base, prefix["curve"]
                path, hashes = root / f"midpoint-{seed}", prefix["midpoint_digests"]
                positions = [0, 8192, 16384]
            else:
                record, = [r for r in s["results"]
                           if r["seed"] == seed and r["intervention"] == mode]
                require(record["curve"][:3] == prefix["curve"], "Shared curve mismatch")
                require(all(record[k] == v for k, v in curve_metrics(record["curve"]).items()),
                        "Metric mismatch")
                start, curve = prefix["next_reset_seed"], record["curve"][3:]
                path, hashes = root / mode / f"final-{seed}-carry", record["final_digests"]
                positions = [24576, 32768]
            require(bool(hashes) and digests(path) == hashes, "Checkpoint mismatch")
            files += len(hashes)
            exposure = read_rows(root / mode / f"exposure-{seed}.jsonl")
            require([r["seed"] for r in exposure] == list(range(start, start + len(exposure)))
                    and record["next_reset_seed"] == start + len(exposure),
                    "Exposure stream mismatch")
            for row in exposure:
                check_episode(row, 1, True)
                require(row["model_seed"] == seed and row["arm"] == mode,
                        "Trace identity mismatch")
            require(sum(r["actions"] for r in exposure) == record["training_actions"] == 16384
                    and record["optimizer_updates"] == 4096, "Segment budget mismatch")
            require([p["exposure_actions"] for p in curve] == positions, "Monitor positions")
            for point in curve:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
            require(read_rows(root / mode / f"evaluation-{seed}.jsonl")
                    == [dict(p, seed=seed, arm=mode) for p in curve]
                    and record["evaluation_episodes"] == 80 * len(curve)
                    and record["evaluation_actions"] ==
                    sum(p[d]["actions"] for p in curve for d in ("a", "b")),
                    "Monitor mismatch")
            traces += len(exposure)
            points += len(curve)
    for key, expected in (("training_actions", 196608), ("optimizer_updates", 49152),
                          ("replay_presentations", 10939740), ("anchor_presentations", 705457),
                          ("evaluation_actions", 109798), ("evaluation_episodes", 2160)):
        require(sum(r[key] for r in [*s["prefixes"], *s["results"]])
                == s["actual_" + key] == expected, "Aggregate mismatch")
    return {"archive_sha256": MID_SHA, "checkpoint_files": files,
            "trace_rows": traces, "monitor_points": points}


def quantiles(x):
    x = x.detach().float().reshape(-1)
    require(x.numel() > 0 and torch.isfinite(x).all(), "Invalid diagnostic tensor")
    return [float(v) for v in torch.quantile(x, x.new_tensor([.5, .9, .99]))]


def feature_metrics(h):
    centered = h - h.mean(0)
    spectrum = torch.linalg.svdvals(centered).square()
    total = spectrum.sum()
    if float(total) == 0:
        rank, stable = 0., 0.
    else:
        p = spectrum / total
        rank = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))
        stable = float(total / spectrum.max())
    activity = h.abs().mean(0)
    relative = activity / activity.mean().clamp_min(1e-12)
    return {"activation_abs_mean": float(h.abs().mean()),
            "activation_variance": float(h.var(0, unbiased=False).mean()),
            "hidden_norm": float(h.norm(dim=-1).mean()), "effective_rank": rank,
            "stable_rank": stable, "relative_activity_le_0_01": float((relative <= .01).float().mean())}


@torch.no_grad()
def gate_trace(lstm, x):
    """Exact one-layer zero-start LSTM gate reconstruction, checked against native output."""
    h = x.new_zeros(lstm.hidden_size)
    c = h.clone()
    hidden, gates = [], []
    for obs in x:
        i, f, g, o = (F.linear(obs, lstm.weight_ih_l0, lstm.bias_ih_l0)
                      + F.linear(h, lstm.weight_hh_l0, lstm.bias_hh_l0)).chunk(4)
        i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
        hidden.append(h)
        gates.append(torch.stack((i, f, g, o)))
    hidden, gates = torch.stack(hidden), torch.stack(gates)
    native, _ = lstm(x.unsqueeze(0))
    require(torch.allclose(hidden, native[0], atol=2e-5, rtol=2e-4),
            "Gate reconstruction mismatch")
    return hidden, gates


@torch.no_grad()
def domain_metrics(model, episodes, domain):
    hidden, gates, errors, disagreement, margins = [], [], [], [], []
    for row in episodes:
        n = int(row["length"])
        obs = row["observations"][:n + 1]
        h, gate = gate_trace(model.net.lstm, obs)
        hidden.append(h[:-1])
        gates.append(gate[:-1])
        q = model.policy(inputs(obs, LEGAL[domain]))["action_value"][0, :, :LEGAL[domain]]
        # Check the existing shifted recurrent history against full-history online values.
        shifted = model.policy(inputs(obs[1:], LEGAL[domain], shifted=True, first=obs[0]))
        require(torch.allclose(q[1:], shifted["action_value"][0, :, :LEGAL[domain]],
                               atol=2e-5, rtol=2e-4), "Shifted history mismatch")
        with model.loss.target_value_network_params.to_module(model.policy):
            target = model.policy(inputs(obs, LEGAL[domain]))["action_value"][0, :, :LEGAL[domain]].clone()
        chosen = q[:-1].gather(1, row["actions"][:n].reshape(-1, 1)).squeeze(1)
        greedy = q[1:].argmax(1, keepdim=True)
        bootstrap = target[1:].gather(1, greedy).squeeze(1)
        # This explicit one-step residual is a diagnostic, not a replacement for TorchRL loss.
        td = row["reward"][:n] + .99 * (~row["terminated"][:n]) * bootstrap - chosen
        errors.append(td.abs())
        disagreement.append((q[:-1] - target[:-1]).abs().reshape(-1))
        top = q[:-1].topk(2, dim=1).values
        margins.append(top[:, 0] - top[:, 1])
    gate = torch.cat(gates)
    result = feature_metrics(torch.cat(hidden))
    for index, name in enumerate(("input", "forget", "candidate", "output")):
        values = gate[:, index]
        saturated = values.abs() >= .99 if name == "candidate" else (
            (values <= .01) | (values >= .99))
        result[name + "_saturation"] = float(saturated.float().mean())
    result.update({"transitions": sum(len(h) for h in hidden),
                   "abs_td_quantiles": quantiles(torch.cat(errors)),
                   "online_target_abs_q_quantiles": quantiles(torch.cat(disagreement)),
                   "greedy_margin_quantiles": quantiles(torch.cat(margins))})
    return result


def gradient_metrics(model, old, new):
    named = tuple(model.policy.named_parameters())
    opt = tuple(p for group in model.optimizer.param_groups for p in group["params"])
    require(len(named) == len(opt) and all(p is q for (_, p), q in zip(named, opt, strict=True)),
            "Parameter ordering mismatch")
    output = []
    for index in range(BATCHES):
        a_rows, b_rows = old[2 * index:2 * index + 2], new[4 * index:4 * index + 4]
        ga, gb = gradients(model, a_rows, 0), gradients(model, b_rows, 1)
        aa = gradients(model, a_rows, 0, anchored=True) if isinstance(model, CarryB4) else ga
        mixed = clipped(weighted_gradients(aa, gb, .25))
        direction = adam_direction(model.optimizer, mixed)
        a, b = flatten(ga), flatten(gb)
        record = {"a_b_cosine": cosine(a, b), "adam_a_cosine": cosine(a, direction),
                  "adam_b_cosine": cosine(b, direction), "adam_norm": float(direction.norm()),
                  "mixed_gradient_norm": float(flatten(mixed).norm()), "layers": {}}
        cursor = 0
        for (name, p), g_a, g_b, g in zip(named, ga, gb, mixed, strict=True):
            d = direction[cursor:cursor + p.numel()]
            cursor += p.numel()
            state = model.optimizer.state[p]
            group, = [group for group in model.optimizer.param_groups
                      if any(param is p for param in group["params"])]
            beta1, beta2 = group["betas"]
            step = int(state["step"])
            m = state["exp_avg"] / (1 - beta1 ** step)
            v = (state["exp_avg_sq"] / (1 - beta2 ** step)).sqrt()
            record["layers"][name] = {
                "weight_norm": float(p.detach().norm()), "a_gradient_norm": float(g_a.norm()),
                "b_gradient_norm": float(g_b.norm()), "mixed_gradient_norm": float(g.norm()),
                "adam_norm": float(d.norm()), "update_gradient_ratio": float(d.norm()) /
                max(float(g.norm()), 1e-12),
                "a_adam_cosine": cosine(g_a.flatten(), d),
                "b_adam_cosine": cosine(g_b.flatten(), d),
                "b_near_zero_gradient_fraction": float((g_b.abs() <= 1e-8).float().mean()),
                "sqrt_vhat_quantiles": quantiles(v), "abs_mhat_quantiles": quantiles(m.abs()),
                "scaled_gradient_quantiles": quantiles(g.abs() / (v + group["eps"]))}
        output.append(record)
    return {"pairs": BATCHES, "mean_adam_norm": mean(r["adam_norm"] for r in output),
            "a_conflict_fraction": mean(r["adam_a_cosine"] > 0 for r in output),
            "b_conflict_fraction": mean(r["adam_b_cosine"] > 0 for r in output), "records": output}


def inspect_model(model, old, new):
    snapshot = {k: v.clone() for k, v in model.loss.state_dict().items()}
    states = [{k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
              for s in model.optimizer.state.values()]
    before = counters(model), model.rng.getstate()
    rngs = [g.get_state().clone() for g in model.generators]
    result = {"a": domain_metrics(model, old[:32], 0), "b": domain_metrics(model, new[:64], 1),
              "optimizer": gradient_metrics(model, old, new)}
    require(all(torch.equal(v, snapshot[k]) for k, v in model.loss.state_dict().items())
            and before == (counters(model), model.rng.getstate())
            and all(torch.equal(g.get_state(), s) for g, s in zip(model.generators, rngs, strict=True)),
            "Frozen learner changed")
    for state, prior in zip(model.optimizer.state.values(), states, strict=True):
        require(state.keys() == prior.keys() and all(
            torch.equal(v, prior[k]) if torch.is_tensor(v) else v == prior[k]
            for k, v in state.items()), "Frozen optimizer changed")
    return result


def run(initial_archive, mid_archive, fresh_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    started = time.monotonic()
    results = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, mid, fresh = root / "initial", root / "mid", root / "fresh"
        unpack_verified(initial_archive, initial)
        unpack_mid(mid_archive, mid)
        unpack_prior(fresh_archive, fresh)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        mid_audit = audit_mid(mid, versions)
        _, fresh_audit = audit_prior(fresh, versions)
        original = [digests(p) for p in (initial, mid, fresh)]
        for seed in SEEDS:
            paths = (initial / "navigation" / f"final-0-{seed}-{ARM}",
                     mid / f"midpoint-{seed}", mid / "unchanged" / f"final-{seed}-carry",
                     mid / "reset_moments" / f"final-{seed}-carry",
                     mid / "scale_lr" / f"final-{seed}-carry",
                     fresh / "fresh" / f"final-{seed}-fresh")
            classes = (FailureWeightedDQN, CarryB4, CarryB4, MidpointAdamDQN,
                       MidpointAdamDQN, FailureWeightedDQN)
            models = []
            for stage, path, cls in zip(STAGES, paths, classes, strict=True):
                copy = root / f"{seed}-{stage}"
                shutil.copytree(path, copy)
                models.append(cls.load(copy / "learner"))
            old, new = rows(models[0].replay[0]), rows(models[1].replay[1])
            require(len(old) == len(new) == 256 and not len(models[-1].replay[0])
                    and all(same_replay(old, rows(m.replay[0])) for m in models[1:-1]),
                    "Retained replay mismatch")
            for stage, model in zip(STAGES, models, strict=True):
                record = {"seed": seed, "stage": stage, **inspect_model(model, old, new)}
                results.append(record)
                print(json.dumps({**{k: v for k, v in record.items() if k != "optimizer"},
                                  "optimizer": {k: v for k, v in record["optimizer"].items()
                                                if k != "records"}}), flush=True)
        require(original == [digests(p) for p in (initial, mid, fresh)], "Frozen archives changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_representation_probe", "initial_audit": initial_audit,
               "midpoint_audit": mid_audit, "fresh4b_audit": fresh_audit,
               "actual_training_actions": 0, "actual_optimizer_updates": 0,
               "actual_evaluation_actions": 0, "actual_gradient_pairs": len(results) * BATCHES,
               "seconds": time.monotonic() - started, "results": results}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--mid", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.mid, args.fresh, args.output)
