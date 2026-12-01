"""Isolated learner service for a source-bound engineering rehearsal only."""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import random
import sys
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from bagi.agents.amago_episode_bridge import ACTIONS, WIDTH, amago_fields, decode
from bagi.agents.amago_live_exchange import BoundaryReplay, EpisodeExchange


def from_wire(encoded):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != WIDTH * 4:
        raise ValueError("observation packet size mismatch")
    return np.frombuffer(raw, dtype="<f4").copy()


def fingerprint(value):
    """Deterministic digest of trusted primitive/tensor state, not a serializer."""
    h = hashlib.sha256()

    def add(raw):
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)

    def walk(x):
        if torch.is_tensor(x):
            add(b"tensor")
            add(str(x.dtype).encode())
            add(str(tuple(x.shape)).encode())
            add(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            add(b"dict")
            add(str(len(x)).encode())
            for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                walk(k)
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            add(type(x).__name__.encode())
            add(str(len(x)).encode())
            for item in x:
                walk(item)
        elif isinstance(x, bytes):
            add(b"bytes")
            add(x)
        else:
            add(type(x).__name__.encode())
            add(json.dumps(x, allow_nan=False).encode())

    walk(value)
    return h.hexdigest()


def numpy_rng():
    kind, keys, pos, gauss, cached = np.random.get_state()
    return kind, keys.tolist(), pos, gauss, cached


def restore_numpy_rng(state):
    kind, keys, pos, gauss, cached = state
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))


def make_agent(profile="rehearsal"):
    if profile not in ("rehearsal", "competence-v1"):
        raise ValueError("unknown learner profile")
    hidden = 8 if profile == "rehearsal" else 64
    import gymnasium as gym
    from amago.nets.traj_encoders import GRUTrajEncoder

    from bagi.agents.amago_masked_actor import MaskedAgent
    from bagi.agents.amago_matched_encoder import MatchedTstepEncoder

    return MaskedAgent(
        obs_space=gym.spaces.Dict({
            "observation": gym.spaces.Box(-1, 1, (WIDTH,), dtype="float32"),
            "action_mask": gym.spaces.Box(0, 1, (ACTIONS,), dtype="float32"),
        }),
        rl2_space=gym.spaces.Box(-10, 10, (ACTIONS + 1,), dtype="float32"),
        action_space=gym.spaces.Discrete(ACTIONS), max_seq_len=101,
        tstep_encoder_type=partial(MatchedTstepEncoder, d_hidden=2 * hidden, d_output=hidden),
        traj_encoder_type=partial(GRUTrajEncoder, d_hidden=hidden, n_layers=1, d_output=hidden),
        num_critics=2, num_critics_td=2, use_multigamma=False, gamma=0.99,
    )


def collate(packets):
    from amago.loading import RLData, RLData_pad_collate

    samples = []
    for packet in packets:
        fields = amago_fields(decode(packet))
        obs = {k: torch.from_numpy(v) for k, v in fields.pop("obs").items()}
        samples.append(RLData(obs=obs, **{k: torch.from_numpy(v) for k, v in fields.items()}))
    return RLData_pad_collate(samples)


class Learner:
    def __init__(self, seed, checkpoint, events, phase, *, resume=False, profile="rehearsal"):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.profile = profile
        self.agent = make_agent(profile).eval()
        self.optimizer = torch.optim.Adam(self.agent.trainable_params, lr=0.0003)
        self.ledger = BoundaryReplay(256, seed + 1)
        self.explore = random.Random(seed + 2)
        self.seed, self.checkpoint = seed, Path(checkpoint)
        self.events, self.phase = Path(events), phase
        self.versions = {p: version(p) for p in ("amago", "gymnasium", "torch", "numpy")}
        self.exchange = None
        self.updates = self.target_updates = 0
        self.replay_episodes, self.replay_transitions = [0, 0], [0, 0]
        if resume:
            state = torch.load(self.checkpoint, weights_only=True, map_location="cpu")
            if state["format"] != "amago-live-rehearsal-v1" or state["seed"] != seed:
                raise ValueError("incompatible learner checkpoint")
            if (state.get("profile", "rehearsal") != profile
                    or state["source"] != os.environ["GITHUB_SHA"]
                    or state["versions"] != self.versions):
                raise ValueError("checkpoint source mismatch")
            self.agent.load_state_dict(state["agent"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.ledger = BoundaryReplay.restore(state["ledger"])
            self.explore.setstate(state["explore"])
            torch.set_rng_state(state["torch_rng"])
            random.setstate(state["python_rng"])
            restore_numpy_rng(state["numpy_rng"])
            self.updates, self.target_updates = state["updates"], state["target_updates"]
            self.replay_episodes = list(state["replay_episodes"])
            self.replay_transitions = list(state["replay_transitions"])
            if self.updates != self.target_updates:
                raise ValueError("checkpoint target update accounting mismatch")
            if state["training_digest"] != self.training_digest():
                raise ValueError("checkpoint state digest mismatch")

    def boundary(self):
        if self.exchange is not None:
            raise ValueError("operation requires a completed episode boundary")

    def training_digest(self):
        ledger = self.ledger.snapshot()
        return fingerprint({"agent": self.agent.state_dict(), "optimizer": self.optimizer.state_dict(),
                            "torch_rng": torch.get_rng_state(), "explore": self.explore.getstate(),
                            "python_rng": random.getstate(), "numpy_rng": numpy_rng(),
                            "replay": ledger["replay"], "sampler": ledger["rng"],
                            "train_actions": ledger["train_actions"],
                            "train_episodes": ledger["train_episodes"],
                            "updates": self.updates, "target_updates": self.target_updates,
                            "replay_episodes": self.replay_episodes,
                            "replay_transitions": self.replay_transitions})

    def status(self, *, digest=True):
        self.boundary()
        if type(digest) is not bool:
            raise ValueError("digest flag must be boolean")
        result = {"next_id": self.ledger.next_id,
                "train_actions": self.ledger.train_actions, "eval_actions": self.ledger.eval_actions,
                "train_episodes": self.ledger.train_episodes, "eval_episodes": self.ledger.eval_episodes,
                "retained": [len(x) for x in self.ledger.replay], "updates": self.updates,
                "target_updates": self.target_updates, "replay_episodes": self.replay_episodes,
                "replay_transitions": self.replay_transitions}
        if digest:
            result["training_digest"] = self.training_digest()
        return result

    def policy(self, history, legal):
        n = history.shape[0]
        obs = {"observation": torch.from_numpy(history).unsqueeze(0),
               "action_mask": (torch.arange(ACTIONS) < legal).float().expand(1, n, ACTIONS)}
        actions, _ = self.agent.get_actions(obs, torch.zeros(1, n, ACTIONS + 1),
                                            torch.arange(n).reshape(1, n, 1), sample=False)
        choice = int(actions[0, -1, 0])
        if self.exchange.learn and self.explore.random() < 0.2:
            choice = self.explore.randrange(legal)
        return choice

    def event(self, kind, **fields):
        with self.events.open("a") as handle:
            handle.write(json.dumps({"phase": self.phase, "kind": kind, **fields}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def call(self, request):
        op = request["op"]
        if op == "status":
            return self.status(digest=request.get("digest", True))
        if op == "begin":
            self.boundary()
            if request["id"] != self.ledger.next_id:
                raise ValueError("episode cursor mismatch")
            self.exchange = EpisodeExchange(request["id"], request["domain"], request["learn"],
                                            from_wire(request["obs"]))
            return {"id": self.exchange.episode_id}
        if op in ("act", "ack", "finish"):
            ex = self.exchange
            if (ex is None and op == "finish" and self.ledger.last is not None
                    and self.ledger.last.episode_id == request["id"]):
                return asdict(self.ledger.last)
            if ex is None or ex.episode_id != request["id"]:
                raise ValueError("no matching active episode")
            if op == "act":
                return {"action": ex.propose(request["step"], from_wire(request["obs"]), self.policy)}
            if op == "ack":
                count = ex.acknowledge(request["step"], request["action"], request["reward"],
                                       request["terminated"], request["truncated"],
                                       from_wire(request["obs"]))
                return {"count": count}
            packet = ex.packet()
            receipt = self.ledger.commit(ex.episode_id, ex.learn, packet)
            self.exchange = None
            return asdict(receipt)
        if op == "update":
            self.boundary()
            samples = self.ledger.sample(request["counts"])
            self.event("update_attempt", update=self.updates + 1,
                       sample_ids=[[d, i] for d, i, _ in samples])
            self.agent.train()
            self.optimizer.zero_grad()
            loss = self.agent(collate([p for _, _, p in samples]), log_step=False)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite learner loss")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in self.agent.trainable_params):
                raise ValueError("nonfinite learner gradient")
            self.optimizer.step()
            self.updates += 1
            self.event("optimizer_step", update=self.updates)
            self.agent.soft_sync_targets()
            self.target_updates += 1
            self.event("target_step", update=self.target_updates)
            self.agent.eval()
            for domain, _, packet in samples:
                self.replay_episodes[domain] += 1
                self.replay_transitions[domain] += decode(packet).actions.size
            return {"loss": float(loss.detach()), "sample_ids": [[d, i] for d, i, _ in samples],
                    "status": self.status(digest=request.get("digest", True))}
        if op == "save":
            self.boundary()
            slot = request.get("slot", "midpoint")
            if slot not in ("midpoint", "final", "early"):
                raise ValueError("unknown checkpoint slot")
            target = self.checkpoint if slot == "midpoint" else self.checkpoint.with_name(f"{slot}.pt")
            if target.exists():
                raise ValueError("refuse to overwrite checkpoint")
            state = {"format": "amago-live-rehearsal-v1", "seed": self.seed,
                     "source": os.environ["GITHUB_SHA"], "versions": self.versions, "profile": self.profile,
                     "agent": self.agent.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "ledger": self.ledger.snapshot(), "explore": self.explore.getstate(),
                     "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                     "numpy_rng": numpy_rng(), "updates": self.updates,
                     "target_updates": self.target_updates, "replay_episodes": self.replay_episodes,
                     "replay_transitions": self.replay_transitions,
                     "training_digest": self.training_digest()}
            temp = target.with_suffix(".tmp")
            if temp.exists():
                raise ValueError("checkpoint temp already exists")
            torch.save(state, temp)
            with temp.open("rb") as handle:
                os.fsync(handle.fileno())
            temp.rename(target)
            return {"sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "status": self.status()}
        raise ValueError("unknown learner command")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--phase", choices=("original", "restored"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", choices=("rehearsal", "competence-v1"), default="rehearsal")
    args = parser.parse_args()
    protocol_stdout = sys.stdout
    # Keep upstream diagnostics out of the numeric JSON control channel.
    with contextlib.redirect_stdout(sys.stderr):
        learner = Learner(args.seed, args.checkpoint, args.events, args.phase,
                          resume=args.resume, profile=args.profile)
        for line in sys.stdin:
            req = json.loads(line)
            # Fail process on error. Never retry an ambiguous actual update.
            result = learner.call(req)
            protocol_stdout.write(json.dumps(result, allow_nan=False) + "\n")
            protocol_stdout.flush()
        learner.boundary()


if __name__ == "__main__":
    main()
