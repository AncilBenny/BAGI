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
from bagi.experiments.cumulative_transfer import TASKS
from bagi.experiments.gate_a_adam_probe import adam_direction, clipped, cosine, flatten, gradients
from bagi.experiments.gate_a_adaptive_retention import STREAM_OFFSET
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_competence import NativePPOEnv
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
from bagi.experiments.gate_a_shared_interface import SharedActuators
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


def parameter_drift(online, target):
    """Compare matching online/target state tensors without mutating either mapping."""
    require(online.keys() == target.keys(), "Online/target state keys differ")
    records = []
    online_sq = target_sq = drift_sq = 0.0
    for name in online:
        a, b = online[name].detach().double(), target[name].detach().double()
        require(a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),
                "Invalid online/target state tensor")
        delta = float((a - b).norm())
        a_norm, b_norm = float(a.norm()), float(b.norm())
        online_sq += a_norm * a_norm
        target_sq += b_norm * b_norm
        drift_sq += delta * delta
        records.append({"name": name, "online_l2": a_norm, "target_l2": b_norm,
                        "absolute_l2": delta,
                        "relative_to_online_l2": delta / a_norm if a_norm else None})
    online_norm, target_norm, drift = online_sq ** .5, target_sq ** .5, drift_sq ** .5
    return {"online_l2": online_norm, "target_l2": target_norm, "absolute_l2": drift,
            "relative_to_online_l2": drift / online_norm if online_norm else None,
            "tensors": records}


def optimizer_step_metrics(model):
    initialized, missing, mismatched = [], [], []
    for name, parameter in model.policy.named_parameters():
        state = model.optimizer.state.get(parameter, {})
        raw = state.get("step")
        if raw is None:
            missing.append(name)
            continue
        step = int(raw.item()) if torch.is_tensor(raw) else int(raw)
        record = {"name": name, "step": step, "lifetime_updates": model.updates}
        initialized.append(record)
        if step != model.updates:
            mismatched.append(record)
    return {"initialized": initialized, "uninitialized": missing,
            "mismatched": mismatched,
            "source_derived_expected_soft_update_calls": model.updates}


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
    """Reconstruct i/f/g/o gates and validate each recurrent step against native LSTM."""
    native_h = x.new_zeros((1, 1, lstm.hidden_size))
    native_c = native_h.clone()
    hidden, gates = [], []
    for obs in x:
        # Reconstruct each cell from the *native* previous state.  Feeding the
        # independently accumulated manual state back into the next step lets
        # harmless backend/BLAS rounding differences compound over long,
        # high-magnitude replay histories until a later comparison fails.
        h, c = native_h[0, 0], native_c[0, 0]
        i, f, g, o = (F.linear(obs, lstm.weight_ih_l0, lstm.bias_ih_l0)
                      + F.linear(h, lstm.weight_hh_l0, lstm.bias_hh_l0)).chunk(4)
        i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        candidate_c = f * c + i * g
        candidate_h = o * candidate_c.tanh()
        native, (native_h, native_c) = lstm(
            obs.reshape(1, 1, -1), (native_h, native_c))
        require(torch.allclose(candidate_h, native[0, 0], atol=2e-5, rtol=2e-4)
                and torch.allclose(candidate_c, native_c[0, 0], atol=2e-5, rtol=2e-4),
                "Gate reconstruction mismatch at one-step native LSTM comparison")
        hidden.append(native_h[0, 0])
        gates.append(torch.stack((i, f, g, o)))
    return torch.stack(hidden), torch.stack(gates)


@torch.no_grad()
def domain_metrics(model, episodes, domain):
    hidden, gates, errors, disagreement, margins = [], [], [], [], []
    final_td = {"terminated": [], "truncated": []}
    drift = None
    for row in episodes:
        n = int(row["length"])
        obs = row["observations"][:n + 1]
        h, gate = gate_trace(model.net.lstm, obs)
        hidden.append(h[:-1])
        gates.append(gate[:-1])
        q = model.policy(inputs(obs, LEGAL[domain]))["action_value"][0, :, :LEGAL[domain]]
        # Check shifted online history against full-history online values.
        shifted = model.policy(inputs(obs[1:], LEGAL[domain], shifted=True, first=obs[0]))
        require(torch.allclose(q[1:], shifted["action_value"][0, :, :LEGAL[domain]],
                               atol=2e-5, rtol=2e-4), "Shifted online history mismatch")
        online_before = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
        with model.loss.target_value_network_params.to_module(model.policy):
            target_state = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
            target = model.policy(inputs(obs, LEGAL[domain]))["action_value"][0, :, :LEGAL[domain]].clone()
            shifted_target = model.policy(
                inputs(obs[1:], LEGAL[domain], shifted=True, first=obs[0])
            )["action_value"][0, :, :LEGAL[domain]].clone()
        online_after = model.policy.state_dict()
        require(all(torch.equal(online_before[k], online_after[k]) for k in online_before),
                "Target context failed to restore online policy")
        require(torch.allclose(target[1:], shifted_target, atol=2e-5, rtol=2e-4),
                "Shifted target history mismatch")
        drift = parameter_drift(online_before, target_state)
        chosen = q[:-1].gather(1, row["actions"][:n].reshape(-1, 1)).squeeze(1)
        greedy = q[1:].argmax(1, keepdim=True)
        bootstrap = target[1:].gather(1, greedy).squeeze(1)
        # Explicit one-step residual; truncations remain bootstrap-eligible.
        td = row["reward"][:n] + .99 * (~row["terminated"][:n]) * bootstrap - chosen
        errors.append(td.abs())
        if bool(row["terminated"][n - 1]):
            final_td["terminated"].append(td[-1].abs().reshape(1))
        elif bool(row["truncated"][n - 1]):
            final_td["truncated"].append(td[-1].abs().reshape(1))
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
                   "final_transition_td": {
                       key: {"count": len(values),
                             "abs_quantiles": quantiles(torch.cat(values)) if values else None}
                       for key, values in final_td.items()},
                   "online_target_parameter_drift": drift,
                   "online_target_abs_q_quantiles": quantiles(torch.cat(disagreement)),
                   "greedy_margin_quantiles": quantiles(torch.cat(margins))})
    return result


def optimizer_state_readonly(model, parameter):
    """Read Adam state without defaultdict insertion for an unseen parameter."""
    return model.optimizer.state.get(parameter, {})


def adam_moment_metrics(state, group, gradient):
    """Describe stored Adam moments, or mark them unavailable before first use."""
    keys = ("step", "exp_avg", "exp_avg_sq")
    if not state:
        return {"adam_state_initialized": False, "adam_step": None,
                "sqrt_vhat_quantiles": None, "abs_mhat_quantiles": None,
                "scaled_gradient_quantiles": None}
    require(all(key in state for key in keys),
            "Incomplete Adam state: expected step, exp_avg and exp_avg_sq")
    raw_step = state["step"]
    step = int(raw_step.item()) if torch.is_tensor(raw_step) else int(raw_step)
    require(step > 0 and state["exp_avg"].shape == gradient.shape
            and state["exp_avg_sq"].shape == gradient.shape
            and torch.isfinite(state["exp_avg"]).all()
            and torch.isfinite(state["exp_avg_sq"]).all(),
            "Invalid initialized Adam state")
    beta1, beta2 = group["betas"]
    m = state["exp_avg"] / (1 - beta1 ** step)
    v = (state["exp_avg_sq"] / (1 - beta2 ** step)).sqrt()
    return {"adam_state_initialized": True, "adam_step": step,
            "sqrt_vhat_quantiles": quantiles(v), "abs_mhat_quantiles": quantiles(m.abs()),
            "scaled_gradient_quantiles": quantiles(gradient.abs() / (v + group["eps"]))}


LSTM_GATE_NAMES = ("input", "forget", "candidate", "output")
LSTM_PARAMETER_SUFFIXES = {
    "weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0",
}


def lstm_gate_gradient_metrics(named, gradients_a, gradients_b, mixed, direction):
    """Aggregate raw gradients and hypothetical Adam displacement by LSTM gate."""
    parts = {gate: {key: [] for key in ("a", "b", "mixed", "displacement")}
             for gate in LSTM_GATE_NAMES}
    cursor = parameter_count = 0
    for (name, parameter), grad_a, grad_b, grad_mixed in zip(
        named, gradients_a, gradients_b, mixed, strict=True
    ):
        displacement = direction[cursor:cursor + parameter.numel()].reshape_as(parameter)
        cursor += parameter.numel()
        if ".lstm." not in name or name.rsplit(".", 1)[-1] not in LSTM_PARAMETER_SUFFIXES:
            continue
        require(parameter.ndim >= 1 and parameter.shape[0] % 4 == 0,
                "LSTM parameter cannot be split into four gates")
        tensors = {
            "a": grad_a, "b": grad_b, "mixed": grad_mixed,
            "displacement": displacement,
        }
        for key, tensor in tensors.items():
            require(tensor.shape == parameter.shape and torch.isfinite(tensor).all(),
                    "Invalid gate-resolved tensor")
            for gate, chunk in zip(LSTM_GATE_NAMES, tensor.chunk(4, dim=0), strict=True):
                parts[gate][key].append(chunk.reshape(-1))
        parameter_count += 1
    require(cursor == direction.numel(), "Adam displacement length mismatch")
    require(parameter_count == 4, "Expected four parameters for the one-layer LSTM")
    result = {}
    for gate in LSTM_GATE_NAMES:
        values = {key: torch.cat(chunks) for key, chunks in parts[gate].items()}
        a, b = values["a"], values["b"]
        mixed_gradient, displacement = values["mixed"], values["displacement"]
        result[gate] = {
            "a_gradient_norm": float(a.norm()),
            "b_gradient_norm": float(b.norm()),
            "mixed_gradient_norm": float(mixed_gradient.norm()),
            "hypothetical_adam_displacement_norm": float(displacement.norm()),
            "update_gradient_ratio": float(displacement.norm()) /
            max(float(mixed_gradient.norm()), 1e-12),
            "a_b_gradient_cosine": cosine(a, b),
            "a_hypothetical_adam_cosine": cosine(a, displacement),
            "b_hypothetical_adam_cosine": cosine(b, displacement),
            "b_near_zero_gradient_fraction": float((b.abs() <= 1e-8).float().mean()),
        }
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
                  "mixed_gradient_norm": float(flatten(mixed).norm()), "layers": {},
                  "lstm_gates": lstm_gate_gradient_metrics(named, ga, gb, mixed, direction)}
        cursor = 0
        for (name, p), g_a, g_b, g in zip(named, ga, gb, mixed, strict=True):
            d = direction[cursor:cursor + p.numel()]
            cursor += p.numel()
            state = optimizer_state_readonly(model, p)
            group, = [group for group in model.optimizer.param_groups
                      if any(param is p for param in group["params"])]
            moment_metrics = adam_moment_metrics(state, group, g)
            record["layers"][name] = {
                **moment_metrics,
                "weight_norm": float(p.detach().norm()), "a_gradient_norm": float(g_a.norm()),
                "b_gradient_norm": float(g_b.norm()), "mixed_gradient_norm": float(g.norm()),
                "adam_norm": float(d.norm()), "update_gradient_ratio": float(d.norm()) /
                max(float(g.norm()), 1e-12),
                "a_adam_cosine": cosine(g_a.flatten(), d),
                "b_adam_cosine": cosine(g_b.flatten(), d),
                "b_near_zero_gradient_fraction": float((g_b.abs() <= 1e-8).float().mean())}
        output.append(record)
    return {"pairs": BATCHES, "mean_adam_norm": mean(r["adam_norm"] for r in output),
            "a_conflict_fraction": mean(r["adam_a_cosine"] > 0 for r in output),
            "b_conflict_fraction": mean(r["adam_b_cosine"] > 0 for r in output), "records": output}


def observation_sha256(observations):
    """Hash the exact float32 public observation history used by recurrent replay."""
    values = torch.as_tensor(observations, dtype=torch.float32).detach().cpu().contiguous()
    require(values.ndim == 2 and values.shape[0] >= 2 and torch.isfinite(values).all(),
            "Invalid CartPole observation history")
    return hashlib.sha256(values.numpy().tobytes()).hexdigest()


def replay_trace_observation_hashes(traces):
    """Re-execute archived public actions to bind each trace to its full observation history."""
    hashes = {}
    replay_actions = 0
    for row in traces:
        if row.get("domain") != "CartPole-v1":
            continue
        seed = int(row["seed"])
        require(seed not in hashes, "Duplicate CartPole reset seed in one exposure trace")
        actions = row["executed_actions"]
        require(len(actions) == row["actions"] and actions and set(actions) <= {0, 1}
                and hashlib.sha256(bytes(actions)).hexdigest() == row["action_sha256"],
                "Invalid public CartPole trace")
        env = SharedActuators(NativePPOEnv(TASKS[1], seed))
        try:
            observation, _ = env.reset()
            history = [observation]
            rewards, terms, truncs = [], [], []
            for index, action in enumerate(actions):
                observation, reward, terminated, truncated, _ = env.step([0, int(action)])
                history.append(observation)
                rewards.append(float(reward))
                terms.append(bool(terminated))
                truncs.append(bool(truncated))
                require(not (terminated or truncated) or index == len(actions) - 1,
                        "Archived action trace continues after native episode end")
            native_end = terms[-1] or truncs[-1]
            native = env.env.rows[-1] if env.env.rows else None
            if native is not None:
                require(native["seed"] == seed and native["executed_actions"] == actions
                        and native["action_sha256"] == row["action_sha256"]
                        and native["native_end"] == native_end,
                        "Replayed native episode identity mismatch")
            require((not native_end or native is not None)
                    and bool(row["native_end"]) == native_end
                    and bool(row["terminated"]) == terms[-1]
                    and bool(row["truncated"]) == (truncs[-1] or not native_end)
                    and bool(row["physical_success"]) ==
                    (bool(native["physical_success"]) if native is not None else False)
                    and all(not flag for flag in terms[:-1])
                    and all(not flag for flag in truncs[:-1])
                    and abs(sum(rewards) - float(row["reward"])) <= 1e-5,
                    "Replayed public trace disagrees with recorded physical outcome")
            hashes[seed] = observation_sha256(history)
            replay_actions += len(actions)
        finally:
            env.close()
    require(bool(hashes), "No CartPole outcome traces")
    return hashes, {
        "cartpole_trace_replay_episodes": len(hashes),
        "cartpole_trace_replay_actions": replay_actions,
    }


def physical_outcome_map(traces, observation_by_seed):
    """Map trace outcomes by full observation history, never by action sequence alone."""
    outcomes = {}
    action_hashes = set()
    trace_rows = duplicate_actions = duplicate_histories = 0
    for row in traces:
        if row.get("domain") != "CartPole-v1":
            continue
        seed = int(row["seed"])
        identity = observation_by_seed.get(seed)
        require(identity is not None and len(identity) == 64,
                "Missing full-history identity for CartPole trace")
        actions = row["executed_actions"]
        require(len(actions) == row["actions"] and set(actions) <= {0, 1}
                and hashlib.sha256(bytes(actions)).hexdigest() == row["action_sha256"],
                "Invalid public CartPole trace")
        value = {
            "physical_success": bool(row["physical_success"]),
            "terminated": bool(row["terminated"]),
            "truncated": bool(row["truncated"]),
            "actions": int(row["actions"]),
            "reward": float(row["reward"]),
            "action_sha256": row["action_sha256"],
        }
        prior = outcomes.get(identity)
        require(prior is None or prior == value,
                "Conflicting physical outcomes for identical observation history")
        if prior is not None:
            duplicate_histories += 1
        outcomes[identity] = value
        if row["action_sha256"] in action_hashes:
            duplicate_actions += 1
        action_hashes.add(row["action_sha256"])
        trace_rows += 1
    require(bool(outcomes), "No CartPole outcome traces")
    return outcomes, {
        "cartpole_trace_rows": trace_rows,
        "unique_observation_histories": len(outcomes),
        "duplicate_observation_histories": duplicate_histories,
        "unique_action_hashes": len(action_hashes),
        "duplicate_action_hashes": duplicate_actions,
    }

def terminal_group_summary(records):
    """Summarize final replay rows by physical outcome, action and boundary flags."""
    grouped = {}
    for row in records:
        key = (row["physical_success"], row["final_action"],
               row["terminated"], row["truncated"])
        grouped.setdefault(key, []).append(row)

    def q(values, probability):
        values = sorted(float(value) for value in values)
        position = (len(values) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        fraction = position - lower
        return values[lower] * (1 - fraction) + values[upper] * fraction

    result = []
    for (success, action, terminated, truncated), rows_in_group in sorted(grouped.items()):
        item = {
            "physical_success": success,
            "final_action": action,
            "terminated": terminated,
            "truncated": truncated,
            "count": len(rows_in_group),
        }
        for name in ("online_q_chosen", "target_q_chosen", "online_next_max",
                     "target_next_selected", "td_target", "abs_td"):
            values = [row[name] for row in rows_in_group]
            item[name + "_median"] = q(values, .5)
            if name in ("online_q_chosen", "target_q_chosen", "target_next_selected", "abs_td"):
                item[name + "_p90"] = q(values, .9)
        result.append(item)
    return result


@torch.no_grad()
def terminal_q_calibration(model, episodes, outcome_by_observation):
    """Read the same midpoint B replay on each model; no sampler or RNG is advanced."""
    records = []
    transitions = 0
    for row in episodes:
        n = int(row["length"])
        actions = [int(value) for value in row["actions"][:n].tolist()]
        action_hash = hashlib.sha256(bytes(actions)).hexdigest()
        identity = observation_sha256(row["observations"][:n + 1])
        outcome = outcome_by_observation.get(identity)
        require(outcome is not None and outcome["action_sha256"] == action_hash,
                "Replay episode has no exact public observation-history match")
        terminated = bool(row["terminated"][n - 1])
        truncated = bool(row["truncated"][n - 1])
        reward_total = float(row["reward"][:n].sum())
        require(outcome["actions"] == n and outcome["terminated"] == terminated
                and outcome["truncated"] == truncated
                and abs(outcome["reward"] - reward_total) <= 1e-5,
                "Replay/public outcome mismatch")
        obs = row["observations"][:n + 1]
        online = model.policy(inputs(obs, LEGAL[1]))["action_value"][0, :, :LEGAL[1]]
        with model.loss.target_value_network_params.to_module(model.policy):
            target = model.policy(inputs(obs, LEGAL[1]))["action_value"][0, :, :LEGAL[1]].clone()
        final_action = actions[-1]
        next_action = int(online[n].argmax())
        online_q = float(online[n - 1, final_action])
        target_q = float(target[n - 1, final_action])
        online_next_max = float(online[n].max())
        target_next = float(target[n, next_action])
        bootstrap = 0.0 if terminated else .99 * target_next
        reward = float(row["reward"][n - 1])
        td_target = reward + bootstrap
        records.append({
            "physical_success": outcome["physical_success"],
            "final_action": final_action,
            "terminated": terminated,
            "truncated": truncated,
            "length": n,
            "online_q_chosen": online_q,
            "target_q_chosen": target_q,
            "online_next_max": online_next_max,
            "target_next_selected": target_next,
            "bootstrap_contribution": bootstrap,
            "td_target": td_target,
            "abs_td": abs(td_target - online_q),
        })
        transitions += n
    require(len(records) == 256, "Unexpected shared midpoint replay population")
    return {
        "episodes": len(records),
        "transitions": transitions,
        "groups": terminal_group_summary(records),
    }


def inspect_model(model, old, new, outcome_by_observation):
    snapshot = {k: v.clone() for k, v in model.loss.state_dict().items()}
    states = [{k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
              for s in model.optimizer.state.values()]
    before = counters(model), model.rng.getstate()
    rngs = [g.get_state().clone() for g in model.generators]
    replay_before = [rows(buffer) for buffer in model.replay]
    result = {"a": domain_metrics(model, old[:32], 0), "b": domain_metrics(model, new[:64], 1),
              "optimizer": gradient_metrics(model, old, new),
              "adam_step_accounting": optimizer_step_metrics(model),
              "terminal_q": terminal_q_calibration(model, new, outcome_by_observation)}
    require(all(torch.equal(v, snapshot[k]) for k, v in model.loss.state_dict().items())
            and before == (counters(model), model.rng.getstate())
            and all(torch.equal(g.get_state(), s) for g, s in zip(model.generators, rngs, strict=True))
            and all(same_replay(replay_before[i], rows(model.replay[i])) for i in range(2)),
            "Frozen learner or replay changed")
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
        trace_audits = {}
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
            traces = read_rows(mid / "prefix" / f"exposure-{seed}.jsonl")
            observation_by_seed, replay_audit = replay_trace_observation_hashes(traces)
            outcome_by_observation, trace_audit = physical_outcome_map(
                traces, observation_by_seed)
            trace_audit.update(replay_audit)
            trace_audits[str(seed)] = trace_audit
            require(len(old) == len(new) == 256 and not len(models[-1].replay[0])
                    and all(same_replay(old, rows(m.replay[0])) for m in models[1:-1]),
                    "Retained replay mismatch")
            for stage, model in zip(STAGES, models, strict=True):
                record = {"seed": seed, "stage": stage,
                           **inspect_model(model, old, new, outcome_by_observation)}
                results.append(record)
                print(json.dumps({**{k: v for k, v in record.items() if k != "optimizer"},
                                  "optimizer": {k: v for k, v in record["optimizer"].items()
                                                if k != "records"}}), flush=True)
        require(original == [digests(p) for p in (initial, mid, fresh)], "Frozen archives changed")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "kind": "gate_a_representation_probe_with_terminal_q_calibration",
               "initial_audit": initial_audit, "midpoint_audit": mid_audit,
               "fresh4b_audit": fresh_audit, "midpoint_trace_audits": trace_audits,
               "actual_native_actions": 0, "actual_training_actions": 0,
               "actual_optimizer_updates": 0, "actual_replay_presentations": 0,
               "actual_evaluation_actions": 0,
               "replay_episodes_inspected": sum(r["terminal_q"]["episodes"] for r in results),
               "replay_transitions_inspected": sum(r["terminal_q"]["transitions"] for r in results),
               "actual_gradient_pairs": len(results) * BATCHES,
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
