"""Create two native engineering packets, not learned policy measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bagi.agents.amago_episode_bridge import HORIZON, Episode, encode
from bagi.experiments.cumulative_transfer import TASKS
from bagi.experiments.gate_a_competence import NativePPOEnv
from bagi.experiments.gate_a_shared_interface import SharedActuators
from bagi.workshop_runtime import source_revision

# Engineering-only reset seeds, excluded from scientific selection/confirmation.
SEEDS = (1900000001, 1900000002)


def run(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for domain, seed in enumerate(SEEDS):
        env = SharedActuators(NativePPOEnv(TASKS[domain], seed))
        try:
            initial, _ = env.reset()
            observations = [initial]
            actions, rewards, term, trunc = [], [], [], []
            for _ in range(HORIZON):
                after, reward, terminated, truncated, _ = env.step([0, 0])
                observations.append(after)
                actions.append(env.env.episode_actions[-1])
                rewards.append(reward)
                term.append(terminated)
                trunc.append(truncated)
                if terminated or truncated:
                    break
            if actions != [0] * len(actions) or len(env.env.rows) != 1:
                raise RuntimeError("engineering action or boundary mismatch")
            native = env.env.rows[0]
            if native["executed_actions"] != actions or native["actions"] != len(actions):
                raise RuntimeError("native trace mismatch")
            packet = encode(Episode(domain, np.stack(observations).astype(np.float32),
                                    np.asarray(actions, dtype=np.int64),
                                    np.asarray(rewards, dtype=np.float32),
                                    np.asarray(term, dtype=bool), np.asarray(trunc, dtype=bool)))
            name = f"domain-{domain}.bin"
            (out / name).write_bytes(packet)
            rows.append({"domain": domain, "seed": seed, "actions": len(actions),
                         "terminated": bool(term[-1]), "truncated": bool(trunc[-1]),
                         "packet": name, "sha256": hashlib.sha256(packet).hexdigest(),
                         "action_sha256": native["action_sha256"]})
        finally:
            env.close()
    summary = {"source": source_revision(), "kind": "engineering_native_wire_fixture",
               "versions": {p: version(p) for p in ("gymnasium", "minigrid", "numpy", "torch")},
               "actual_native_engineering_actions": sum(r["actions"] for r in rows),
               "actual_training_actions": 0, "actual_optimizer_updates": 0,
               "actual_evaluation_episodes": 0, "scientific_pass": False, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    run(parser.parse_args().output)
