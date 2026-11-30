"""Source-bound live learner rehearsal; not a competence/transfer study."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bagi.agents.amago_episode_bridge import HORIZON, LEGAL, WIDTH, Episode, encode
from bagi.experiments.cumulative_transfer import TASKS
from bagi.experiments.gate_a_competence import NativePPOEnv
from bagi.experiments.gate_a_shared_interface import SharedActuators
from bagi.workshop_runtime import source_revision

# Engineering-only streams, explicitly excluded from selection/confirmation.
BASE = ((1900000100, 1900000200), (1900000300, 1900000400))
SEED = 151


def to_wire(obs):
    if obs.shape != (WIDTH,) or obs.dtype != np.float32 or not np.isfinite(obs).all():
        raise ValueError("invalid public observation")
    return base64.b64encode(obs.astype("<f4", copy=False).tobytes()).decode("ascii")


class Client:
    def __init__(self, python, checkpoint, events, *, resume=False):
        command = [str(python), "-m", "bagi.agents.amago_live_worker", "--seed", str(SEED),
                   "--checkpoint", str(checkpoint), "--events", str(events),
                   "--phase", "restored" if resume else "original"]
        if resume:
            command.append("--resume")
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", env=os.environ.copy())

    def call(self, op, **fields):
        self.proc.stdin.write(json.dumps({"op": op, **fields}, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("learner process ended; reconcile native trace before any retry")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        code = self.proc.wait()
        self.proc.stdout.close()
        if code:
            raise RuntimeError(f"learner process failed ({code})")


def episode(client, domain, learn, out, trace):
    before = client.call("status")
    mode = "train" if learn else "eval"
    seed = BASE[int(not learn)][domain] + before[f"{mode}_episodes"][domain]
    episode_id = before["next_id"]
    env = SharedActuators(NativePPOEnv(TASKS[domain], seed))
    try:
        obs, _ = env.reset()
        observations = [obs]
        actions, rewards, terms, truncs = [], [], [], []
        client.call("begin", id=episode_id, domain=domain, learn=learn, obs=to_wire(obs))
        for step in range(HORIZON):
            choice = client.call("act", id=episode_id, step=step, obs=to_wire(obs))["action"]
            # Retransmit control request only, never execute the environment twice.
            if client.call("act", id=episode_id, step=step, obs=to_wire(obs))["action"] != choice:
                raise RuntimeError("action retry changed policy response")
            if type(choice) is not int or not 0 <= choice < LEGAL[domain]:
                raise RuntimeError("illegal learner action")
            proposal = [choice, 0] if domain == 0 else [0, choice]
            after, reward, term, trunc, _ = env.step(proposal)
            actual = env.env.episode_actions[-1]
            actions.append(actual)
            rewards.append(float(reward))
            terms.append(bool(term))
            truncs.append(bool(trunc))
            observations.append(after)
            # Record actual native execution before contacting learner again.
            trace.write(json.dumps({"id": episode_id, "domain": domain, "seed": seed,
                                    "step": step, "actual": actual, "reward": float(reward),
                                    "terminated": bool(term), "truncated": bool(trunc),
                                    "learn": learn}) + "\n")
            trace.flush()
            os.fsync(trace.fileno())
            if actual != choice:
                raise RuntimeError("actual native action mismatch")
            ack = {"id": episode_id, "step": step, "action": actual, "reward": float(reward),
                   "terminated": bool(term), "truncated": bool(trunc), "obs": to_wire(after)}
            if client.call("ack", **ack)["count"] != step + 1:
                raise RuntimeError("learner ack cursor mismatch")
            if client.call("ack", **ack)["count"] != step + 1:
                raise RuntimeError("learner ack retry duplicated action")
            obs = after
            if term or trunc:
                break
        packet = encode(Episode(domain, np.stack(observations), np.asarray(actions, dtype=np.int64),
                                np.asarray(rewards, dtype=np.float32), np.asarray(terms, dtype=bool),
                                np.asarray(truncs, dtype=bool)))
        receipt = client.call("finish", id=episode_id)
        if client.call("finish", id=episode_id) != receipt:
            raise RuntimeError("episode receipt retry mismatch")
        if receipt != {"episode_id": episode_id, "learn": learn, "domain": domain,
                       "actions": len(actions), "digest": hashlib.sha256(packet).hexdigest()}:
            raise RuntimeError("native/learner episode receipt mismatch")
        (out / f"episode-{episode_id}.bin").write_bytes(packet)
        status = client.call("status")
        if status["next_id"] != episode_id + 1:
            raise RuntimeError("learner episode cursor mismatch")
        expected = list(before[f"{mode}_actions"])
        expected[domain] += len(actions)
        if status[f"{mode}_actions"] != expected:
            raise RuntimeError("learner lifetime action mismatch")
        if not learn and status["training_digest"] != before["training_digest"]:
            raise RuntimeError("evaluation changed training state")
        return {**receipt, "seed": seed, "terminated": terms[-1], "truncated": truncs[-1]}
    finally:
        env.close()


def run(output, python):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    ckpt = out / "learner.pt"
    rows = []
    events = out / "worker_events.jsonl"
    with (out / "native_trace.jsonl").open("x") as trace:
        first = Client(python, ckpt, events)
        try:
            for domain in (0, 1):
                rows.append(episode(first, domain, True, out, trace))
            prefix = first.call("update", counts=[1, 1])
            assert prefix["status"]["updates"] == prefix["status"]["target_updates"] == 1
            saved = first.call("save")
            assert saved["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
            expected = first.call("update", counts=[1, 1])
            assert expected["status"]["updates"] == expected["status"]["target_updates"] == 2
        finally:
            first.close()
        restored = Client(python, ckpt, events, resume=True)
        try:
            assert restored.call("status") == saved["status"]
            actual = restored.call("update", counts=[1, 1])
            assert actual == expected
            for domain in (0, 1):
                rows.append(episode(restored, domain, False, out, trace))
            final = restored.call("status")
            assert final["training_digest"] == actual["status"]["training_digest"]
        finally:
            restored.close()
    event_rows = [json.loads(line) for line in events.read_text().splitlines()]
    for kind in ("optimizer_step", "target_step"):
        assert [(r["phase"], r["update"]) for r in event_rows if r["kind"] == kind] == [
            ("original", 1), ("original", 2), ("restored", 2),
        ]
    native_rows = [json.loads(line) for line in (out / "native_trace.jsonl").read_text().splitlines()]
    assert sum(r["learn"] for r in native_rows) == sum(final["train_actions"])
    assert sum(not r["learn"] for r in native_rows) == sum(final["eval_actions"])
    actual_replay = {name: [2 * expected["status"][name][d] - prefix["status"][name][d]
                            for d in (0, 1)]
                     for name in ("replay_episodes", "replay_transitions")}
    summary = {"source": source_revision(), "kind": "engineering_live_rehearsal",
               "versions": {p: version(p) for p in ("gymnasium", "minigrid", "torch", "numpy")},
               "scientific_pass": False, "actual_training_actions": sum(final["train_actions"]),
               "actual_evaluation_actions": sum(final["eval_actions"]),
               "actual_optimizer_updates": sum(r["kind"] == "optimizer_step" for r in event_rows),
               "actual_target_updates": sum(r["kind"] == "target_step" for r in event_rows),
               "actual_replay": actual_replay, "actual_evaluation_episodes": sum(final["eval_episodes"]),
               "logical_continuation_updates": final["updates"], "rows": rows,
               "checkpoint_sha256": saved["sha256"], "prefix": prefix,
               "original_continuation": expected, "restored_continuation": actual, "final": final}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--learner-python", required=True)
    args = parser.parse_args()
    run(args.output, args.learner_python)
