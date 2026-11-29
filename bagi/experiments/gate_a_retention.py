"""Read-only retention diagnostics on verified exploratory replay bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch

from bagi.agents.torchrl_recurrent import LEGAL, FailureWeightedDQN, inputs
from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
from bagi.experiments.gate_a_replay_competence import SEEDS, counters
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

SEQUENTIAL_SOURCE = "d78236983a34806822af9f432b90bbe966ae16ca"
SEQUENTIAL_SHA = "fa22e79d404e672b4acba3fdac908eb90179f2f7d5f2a5bd290973cc3a8f4452"
KEYS = ("observations", "actions", "reward", "terminated", "truncated", "length", "episode_id")


def unpack_output(archive, destination):
    with Path(archive).open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == SEQUENTIAL_SHA,
                "Sequential archive digest mismatch")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)) and all(
            not Path(name).is_absolute() and ".." not in Path(name).parts for name in names
        ), "Unsafe archive paths")
        bundle.extractall(destination)


def rows(buffer):
    result = [buffer[i].clone() for i in range(len(buffer))]
    return sorted(result, key=lambda row: int(row["episode_id"]))


def same_replay(first, second):
    return len(first) == len(second) and all(
        torch.equal(a[key], b[key])
        for a, b in zip(first, second, strict=True) for key in KEYS
    )


def values(learner, row, domain):
    n = int(row["length"])
    with torch.no_grad():
        return learner.policy(inputs(row["observations"][:n], LEGAL[domain]))[
            "action_value"
        ][0, :, :LEGAL[domain]]


def behavior(reference, candidate, episodes, domain):
    count = agree = executed = successes = 0
    margins, errors, losses = [], [], []
    for row in episodes:
        a, b = values(reference, row, domain), values(candidate, row, domain)
        n = int(row["length"])
        require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite Q")
        greedy = a.argmax(-1)
        agree += int((greedy == b.argmax(-1)).sum())
        executed += int((greedy == row["actions"][:n]).sum())
        top = b.topk(2, dim=-1).values
        margins.append(float((top[:, 0] - top[:, 1]).sum()))
        errors.append(float((a - b).abs().mean(-1).sum()))
        with torch.no_grad():
            losses.append(float(candidate.episode_loss(row, domain)))
        successes += int(bool(row["terminated"][n - 1])) if domain == 0 else int(
            n == 100 and bool(row["truncated"][n - 1]) and not bool(row["terminated"][n - 1])
        )
        count += n
    return {"episodes": len(episodes), "transitions": count, "replay_successes": successes,
            "greedy_agreement": agree / count, "reference_executed_agreement": executed / count,
            "candidate_margin": sum(margins) / count, "absolute_q_drift": sum(errors) / count,
            "mean_episode_td_loss": mean(losses)}


def gradient(learner, episodes, domain):
    parameters = tuple(learner.policy.parameters())
    loss = torch.stack([learner.episode_loss(row, domain) for row in episodes]).mean()
    grads = torch.autograd.grad(loss, parameters, allow_unused=False)
    result = torch.cat([g.detach().flatten() for g in grads])
    require(torch.isfinite(result).all(), "Nonfinite gradient")
    return result


def interference(learner, a, b):
    records = []
    # Deterministic episode-ID order, paired batches; no sampler or RNG advancement.
    for offset in range(0, min(len(a), len(b)), 2):
        ga = gradient(learner, a[offset:offset + 2], 0)
        gb = gradient(learner, b[offset:offset + 2], 1)
        na, nb = float(ga.norm()), float(gb.norm())
        dot = float(ga @ gb)
        records.append({"a_norm": na, "b_norm": nb,
                        "cosine": dot / (na * nb) if na and nb else None})
    cosines = [r["cosine"] for r in records if r["cosine"] is not None]
    require(bool(cosines), "All gradient pairs degenerate")
    return {"pairs": len(records), "mean_a_norm": mean(r["a_norm"] for r in records),
            "mean_b_norm": mean(r["b_norm"] for r in records),
            "mean_cosine": mean(cosines), "negative_cosine_fraction": mean(c < 0 for c in cosines),
            "degenerate_pairs": len(records) - len(cosines), "records": records}


def audit_output(root, versions):
    s = json.loads((root / "summary.json").read_text())
    require(s["source"] == {"commit": SEQUENTIAL_SOURCE, "tracked_worktree_dirty": False}
            and s["versions"] == versions and s["input_source"] == SOURCE
            and s["scientific_pass"] is False, "Sequential provenance mismatch")
    exposure = read_rows(root / "exposure.jsonl")
    evaluation = read_rows(root / "evaluation.jsonl")
    points = []
    files = 0
    require(len(s["results"]) == 9, "Unexpected arm count")
    for index, seed in enumerate(SEEDS):
        base, b_seeds, a_seeds = streams(index, 40)
        for arm in ("carry", "fresh", "frozen"):
            result, = [r for r in s["results"] if r["seed"] == seed and r["arm"] == arm]
            traces = [r for r in exposure if r["model_seed"] == seed and r["arm"] == arm]
            require([r["seed"] for r in traces] == list(range(base, base + len(traces))),
                    "Exposure reset mismatch")
            for row in traces:
                check_episode(row, 1, arm != "frozen")
            require(sum(r["actions"] for r in traces) == result["exposure_actions"] == 32768,
                    "Exposure mismatch")
            require([p["exposure_actions"] for p in result["curve"]]
                    == list(range(0, 32769, 8192)), "Monitor schedule mismatch")
            for point in result["curve"]:
                check_point(point["a"], 0, a_seeds)
                check_point(point["b"], 1, b_seeds)
                points.append(dict(point, seed=seed, arm=arm))
            hashes = digests(root / f"final-{seed}-{arm}")
            require(bool(hashes) and hashes == result["final_digests"], "Final digest mismatch")
            files += len(hashes)
    require(points == evaluation and len(points) == 45, "Evaluation trace mismatch")
    require(sum(r["actions"] for r in exposure) == s["actual_exposure_actions"] == 294912,
            "Exposure total mismatch")
    for field, expected in (("training_actions", 196608), ("optimizer_updates", 49152),
                            ("replay_presentations", 5606571)):
        require(sum(r[field] for r in s["results"]) == s["actual_" + field] == expected,
                "Learning counter mismatch")
    return {"checkpoint_files": files, "exposure_rows": len(exposure), "monitor_points": len(points)}


def inspect_seed(initial, final, seed, scratch):
    paths = [initial / "navigation" / f"final-0-{seed}-{ARM}"]
    paths.extend(final / f"final-{seed}-{arm}" for arm in ("carry", "frozen"))
    models = []
    for index, path in enumerate(paths):
        copy = scratch / str(index)
        shutil.copytree(path, copy)
        models.append(FailureWeightedDQN.load(copy / "learner"))
    pre, carry, frozen = models
    old = rows(pre.replay[0])
    new = rows(carry.replay[1])
    require(len(old) == len(new) == 256 and same_replay(old, rows(carry.replay[0]))
            and same_replay(old, rows(frozen.replay[0])), "Old replay content changed")
    require(not len(pre.replay[1]) and not len(frozen.replay[1]), "Unexpected frozen B replay")
    require(all(torch.equal(v, frozen.loss.state_dict()[k])
                for k, v in pre.loss.state_dict().items()), "Frozen weights changed")
    snapshots = [{k: v.clone() for k, v in model.loss.state_dict().items()} for model in models]
    before = [(counters(m), m.rng.getstate(), [g.get_state().clone() for g in m.generators])
              for m in models]
    result = {"seed": seed, "a_pre": behavior(pre, pre, old, 0),
              "a_carry": behavior(pre, carry, old, 0), "a_frozen": behavior(pre, frozen, old, 0),
              "b_carry": behavior(carry, carry, new, 1),
              "pre_interference": interference(pre, old, new),
              "carry_interference": interference(carry, old, new)}
    for m, state, (count, rng, generators) in zip(models, snapshots, before, strict=True):
        require(counters(m) == count and m.rng.getstate() == rng and all(
            torch.equal(g.get_state(), old_state)
            for g, old_state in zip(m.generators, generators, strict=True)
        ) and all(torch.equal(v, state[k]) for k, v in m.loss.state_dict().items()),
                "Diagnostic mutated learning state")
    return result


def run(initial_archive, sequential_archive, output):
    source = source_revision()
    versions = {p: version(p) for p in VERSIONS}
    require(source["tracked_worktree_dirty"] is False and versions == VERSIONS,
            "Require clean source and frozen dependencies")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        initial, final = root / "initial", root / "final"
        unpack_verified(initial_archive, initial)
        unpack_output(sequential_archive, final)
        prior = json.loads((initial / "navigation/summary.json").read_text())
        require(prior["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False}
                and prior["versions"] == versions and prior["scientific_pass"] is False,
                "Initial provenance mismatch")
        initial_audit = audit_inputs(initial, prior, versions)
        final_audit = audit_output(final, versions)
        original = [digests(p) for p in (initial, final)]
        results = [inspect_seed(initial, final, seed, root / str(seed)) for seed in SEEDS]
        require(original == [digests(p) for p in (initial, final)], "Frozen inputs mutated")
    summary = {"source": source, "versions": versions, "scientific_pass": False,
               "initial_audit": initial_audit, "sequential_audit": final_audit,
               "sequential_source": SEQUENTIAL_SOURCE, "sequential_sha256": SEQUENTIAL_SHA,
               "actual_training_actions": 0, "actual_optimizer_updates": 0,
               "actual_evaluation_actions": 0, "results": results}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if not k.endswith("interference")}))
        for key in ("pre_interference", "carry_interference"):
            print(json.dumps({"seed": result["seed"], "stage": key, **{
                k: v for k, v in result[key].items() if k != "records"
            }}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--sequential", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.initial, args.sequential, args.output)
