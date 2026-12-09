"""Read-only replay-support audit of the registered DQN acquisition archive."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

SOURCE = "1993522e78dbf21e722d4ea493b910794671fed5"
ARCHIVE_SHA256 = "5c231ab0c446f6828f61e8c38ab5852ca11400f73dd84c03023de7ba534adc89"
RUN_ID = 46680471785
ARTIFACT_ID = 15507158489
SEEDS = (151, 157, 163)
DOMAINS = (0, 1)
MONITORS = (8192, 16384, 24576)
FINAL_ACTIONS = 32768
CAPACITY = 256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_entropy(counts: list[int] | np.ndarray) -> float:
    values = np.asarray(counts, dtype=np.float64)
    total = float(values.sum())
    if total <= 0 or len(values) <= 1:
        return 0.0
    probabilities = values[values > 0] / total
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(len(values)))


def expected_ring_ids(episodes_seen: int, capacity: int = CAPACITY) -> list[int]:
    if episodes_seen < 0 or capacity < 1:
        raise ValueError("invalid replay ring counters")
    return list(range(max(0, episodes_seen - capacity), episodes_seen))


def validate_episode_boundary(terminated: np.ndarray, truncated: np.ndarray) -> bool:
    """Mirror remember(): a final physical termination and time-limit truncation may coincide."""
    term = np.asarray(terminated, dtype=np.bool_)
    trunc = np.asarray(truncated, dtype=np.bool_)
    if term.ndim != 1 or trunc.shape != term.shape or term.size == 0:
        raise ValueError("invalid episode boundary arrays")
    if bool(np.any(term[:-1] | trunc[:-1])) or not bool(term[-1] | trunc[-1]):
        raise ValueError("invalid episode boundary")
    return bool(term[-1] and trunc[-1])


def nested_equal(left, right) -> bool:
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if torch.is_tensor(left):
        return torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            nested_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            nested_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def snapshot(model) -> dict:
    return {
        "loss": {k: v.detach().clone() for k, v in model.loss.state_dict().items()},
        "policy": {k: v.detach().clone() for k, v in model.policy.state_dict().items()},
        "optimizer": copy.deepcopy(model.optimizer.state_dict()),
        "private_rng": model.rng.getstate(),
        "global_python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state().clone(),
        "generators": [g.get_state().clone() for g in model.generators],
        "counters": (model.training_actions, model.updates, model.presentations,
                     model.episodes, model.last_samples, tuple(map(len, model.replay))),
    }


def verify_manifest(archive: ZipFile) -> tuple[dict, int]:
    names = archive.namelist()
    require(len(names) == len(set(names)), "duplicate ZIP paths")
    require(all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names),
            "unsafe ZIP path")
    manifest = json.loads(archive.read("diagnostic.json"))
    require(manifest["source"] == {"commit": SOURCE, "tracked_worktree_dirty": False},
            "input source mismatch")
    require(manifest["kind"] == "dqn_acquisition_snapshot_diagnostic"
            and not manifest["smoke"] and manifest["scientific_pass"] is False,
            "not the registered full diagnostic")
    require(manifest["seed_base"] == 85_000_000 and len(manifest["snapshots"]) == 24,
            "registered stream or monitor count mismatch")
    require((manifest["actual_training_actions"], manifest["actual_optimizer_updates"],
             manifest["actual_evaluation_actions"], manifest["actual_evaluation_episodes"],
             manifest["actual_replay_presentations"]) == (196608, 49152, 71598, 1200, 8072295),
            "registered aggregate counter mismatch")
    expected = {(d, s, step) for d in DOMAINS for s in SEEDS for step in (0, *MONITORS)}
    actual = {(r["domain"], r["seed"], r["train_actions"]) for r in manifest["snapshots"]}
    require(actual == expected, "monitor checkpoint identity mismatch")
    checked = 0
    for record in manifest["snapshots"]:
        for relative, expected_digest in record["digests"].items():
            member = f'{record["directory"]}/{relative}'
            require(member in names, f"missing checkpoint member: {member}")
            digest = hashlib.sha256()
            with archive.open(member) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            require(digest.hexdigest() == expected_digest, f"checkpoint digest mismatch: {member}")
            checked += 1
    require(checked == 318, f"unexpected checkpoint digest count: {checked}")
    return manifest, checked


def audit_checkpoint(path: Path, domain: int, seed: int, step: int) -> dict:
    from bagi.agents.torchrl_recurrent import FailureWeightedDQN
    from bagi.experiments.gate_a_retention import rows

    model = FailureWeightedDQN.load(path)
    require((model.seed, model.capacity, model.hidden_size) == (seed, CAPACITY, 64),
            "learner registration mismatch")
    require(model.training_actions == step and model.updates == step // 4,
            "native action/optimizer counter mismatch")
    before = snapshot(model)
    replay_dir = path / f"replay-{domain}"
    storage = json.loads((replay_dir / "storage" / "storage_metadata.json").read_text())
    buffer = json.loads((replay_dir / "buffer_metadata.json").read_text())
    writer = json.loads((replay_dir / "writer" / "metadata.json").read_text())
    episodes = rows(model.replay[domain])
    lengths = [int(row["length"]) for row in episodes]
    ids = [int(row["episode_id"]) for row in episodes]
    legal = 7 if domain == 0 else 2
    actions = np.zeros(legal, dtype=np.int64)
    terminations = truncations = simultaneous_boundaries = positive = transitions = 0
    for row, length in zip(episodes, lengths, strict=True):
        require(1 <= length <= 100, "invalid replay episode length")
        obs = row["observations"][:length + 1]
        require(tuple(obs.shape) == (length + 1, 994) and bool(torch.isfinite(obs).all()),
                "invalid full-history observations")
        act = row["actions"][:length].cpu().numpy().astype(np.int64, copy=False)
        require(bool(np.all((act >= 0) & (act < legal))), "illegal replay action")
        actions += np.bincount(act, minlength=legal)
        term = row["terminated"][:length].cpu().numpy().astype(bool, copy=False)
        trunc = row["truncated"][:length].cpu().numpy().astype(bool, copy=False)
        reward = row["reward"][:length].cpu().numpy()
        simultaneous_boundaries += int(validate_episode_boundary(term, trunc))
        require(bool(np.isfinite(reward).all()), "nonfinite replay reward")
        terminations += int(term.sum())
        truncations += int(trunc.sum())
        positive += int(bool(np.any(reward > 0)))
        transitions += length
    seen = model.episodes
    calls = int(buffer["sample_calls"])
    require(storage["len"] == len(episodes) == min(seen, CAPACITY),
            "replay ring length mismatch")
    require(writer["write_count"] == seen and writer["cursor"] == seen % CAPACITY,
            "replay writer lifetime/cursor mismatch")
    require(ids == expected_ring_ids(seen), "retained episode ID window mismatch")
    require(calls == model.updates * 4 == int(buffer["sampled_items"]),
            "four-episodes-per-update sampling mismatch")
    result = {
        "domain": domain, "seed": seed, "training_actions": model.training_actions,
        "optimizer_updates": model.updates, "episodes_seen": seen,
        "replay_episodes": len(episodes), "episode_id_first": ids[0] if ids else None,
        "episode_id_last": ids[-1] if ids else None, "replay_transitions": transitions,
        "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
        "median_episode_length": float(np.median(lengths)) if lengths else 0.0,
        "positive_reward_episodes": positive, "terminated_transitions": terminations,
        "truncated_transitions": truncations,
        "simultaneous_terminal_truncation_episodes": simultaneous_boundaries,
        "action_counts": actions.tolist(),
        "normalized_action_entropy": normalized_entropy(actions),
        "dominant_action_share": float(actions.max() / actions.sum()) if actions.sum() else 0.0,
        "sampled_episode_presentations": calls,
        "sampled_transition_presentations": model.presentations,
        "mean_transitions_per_sampled_episode": model.presentations / calls if calls else 0.0,
        "transition_presentations_per_update": model.presentations / model.updates
        if model.updates else 0.0,
    }
    require(nested_equal(before, snapshot(model)),
            "read-only audit mutated learner, optimizer, replay RNG or counters")
    return result


def run(archive_path: Path, output: Path, expected_source: str) -> dict:
    from importlib.metadata import version

    from bagi.experiments.gate_a_cartpole_acquisition import VERSIONS
    from bagi.workshop_runtime import source_revision

    source = source_revision()
    require(source == {"commit": expected_source, "tracked_worktree_dirty": False},
            "audit source is not the exact clean workflow SHA")
    versions = {package: version(package) for package in VERSIONS}
    require(versions == VERSIONS, "registered dependency version mismatch")
    require(sha256_file(archive_path) == ARCHIVE_SHA256, "input archive SHA256 mismatch")
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with ZipFile(archive_path) as archive:
            manifest, checked = verify_manifest(archive)
            archive.extractall(root)
        results = []
        for domain in DOMAINS:
            for seed in SEEDS:
                for step in MONITORS:
                    path = root / f"monitor-{domain}-{seed}-failure_weighted-{step}" / "learner"
                    results.append(audit_checkpoint(path, domain, seed, step))
                path = root / f"final-{domain}-{seed}-failure_weighted" / "learner"
                results.append(audit_checkpoint(path, domain, seed, FINAL_ACTIONS))
        finals = [row for row in results if row["training_actions"] == FINAL_ACTIONS]
        totals = {
            "native_training_actions": sum(row["training_actions"] for row in finals),
            "optimizer_updates": sum(row["optimizer_updates"] for row in finals),
            "replay_transition_presentations": sum(row["sampled_transition_presentations"]
                                                   for row in finals),
            "sampled_episode_presentations": sum(row["sampled_episode_presentations"]
                                                 for row in finals),
        }
        require(totals == {
            "native_training_actions": 196608, "optimizer_updates": 49152,
            "replay_transition_presentations": manifest["actual_replay_presentations"],
            "sampled_episode_presentations": 196608,
        }, "final checkpoint aggregate accounting mismatch")
    summary = {
        "source": source, "input_source": SOURCE, "input_run_id": RUN_ID,
        "input_artifact_id": ARTIFACT_ID, "input_archive_sha256": ARCHIVE_SHA256,
        "input_checkpoint_digests_verified": checked, "versions": versions,
        "kind": "frozen_dqn_replay_support_audit", "scientific_pass": False,
        "new_native_actions": 0, "new_optimizer_updates": 0, "new_target_updates": 0,
        "new_evaluation_actions": 0, "new_evaluation_episodes": 0,
        "registered_training_totals": totals, "results": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source", default=os.environ.get("GITHUB_SHA", ""))
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.output, args.expected_source), indent=2))


def test_normalized_entropy_uniform_and_degenerate() -> None:
    assert normalized_entropy([1, 1, 1, 1]) == 1.0
    assert normalized_entropy([10, 0, 0, 0]) == 0.0
    assert normalized_entropy([0, 0]) == 0.0


def test_expected_ring_ids_before_and_after_eviction() -> None:
    assert expected_ring_ids(3, 4) == [0, 1, 2]
    assert expected_ring_ids(4, 4) == [0, 1, 2, 3]
    assert expected_ring_ids(7, 4) == [3, 4, 5, 6]


def test_episode_boundary_accepts_environment_simultaneous_termination_and_truncation() -> None:
    assert validate_episode_boundary(np.array([False, True]), np.array([False, True]))
    assert validate_episode_boundary(np.array([False, True]), np.array([False, False]))
    assert validate_episode_boundary(np.array([False, False]), np.array([False, True]))


def test_episode_boundary_rejects_early_or_missing_terminal_flags() -> None:
    for term, trunc in (
        (np.array([True, False]), np.array([False, True])),
        (np.array([False, False]), np.array([False, False])),
        (np.array([True]), np.array([], dtype=np.bool_)),
    ):
        try:
            validate_episode_boundary(term, trunc)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid episode boundary was accepted")


def test_nested_equal_checks_tensor_and_container_state() -> None:
    first = {"a": torch.tensor([1.0]), "b": (1, [2, 3])}
    second = {"a": torch.tensor([1.0]), "b": (1, [2, 3])}
    changed = {"a": torch.tensor([1.0]), "b": (1, [2, 4])}
    assert nested_equal(first, second)
    assert not nested_equal(first, changed)


if __name__ == "__main__":
    main()