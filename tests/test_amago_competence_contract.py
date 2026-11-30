import hashlib
import json
from pathlib import Path

import pytest

from bagi.agents.amago_competence_contract import Pilot, block_limits, check_fit
from bagi.experiments.gate_a_amago_competence import fit


class FakeClient:
    """Pure protocol fixture: does not simulate actual RL or environment physics."""

    def __init__(self, python, checkpoint, events, *, seed, profile, resume=False):
        self.path = Path(checkpoint)
        self.closed = False
        self.state = {"next_id": 0, "train_actions": [0, 0], "eval_actions": [0, 0],
                      "train_episodes": [0, 0], "eval_episodes": [0, 0], "updates": 0,
                      "target_updates": 0, "replay_episodes": [0, 0], "replay_transitions": [0, 0],
                      "training_digest": "immutable-in-monitor"}
        self.samples = []
        if resume:
            data = json.loads(self.path.read_text())
            self.state, self.samples = data["state"], data["samples"]

    def call(self, op, **fields):
        if op == "status":
            return json.loads(json.dumps(self.state))
        if op == "save":
            path = self.path if fields["slot"] == "midpoint" else self.path.with_name("final.pt")
            with path.open("x") as handle:
                json.dump({"state": self.state, "samples": self.samples}, handle)
            return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": self.call("status")}
        if op == "update":
            domain = int(fields["counts"][1] > 0)
            count = fields["counts"][domain]
            i, n = self.samples[-1]
            self.state["updates"] += 1
            self.state["target_updates"] += 1
            self.state["replay_episodes"][domain] += count
            self.state["replay_transitions"][domain] += n * count
            return {"loss": 1., "sample_ids": [[domain, i]] * count, "status": self.call("status")}
        raise ValueError("unknown fake operation")

    def close(self):
        assert not self.closed
        self.closed = True


def fake_episode(client, domain, learn, out, trace, *, reset_seed, limit=100, **kwargs):
    n = min(3, limit)
    state = client.state
    mode = "train" if learn else "eval"
    i = state["next_id"]
    state["next_id"] += 1
    state[f"{mode}_actions"][domain] += n
    state[f"{mode}_episodes"][domain] += 1
    if learn:
        client.samples.append([i, n])
    return {"episode_id": i, "domain": domain, "learn": learn, "seed": reset_seed,
            "actions": n, "physical_success": False}


@pytest.mark.parametrize("domain", [0, 1])
def test_matched_fit_budget_and_resume(tmp_path, domain):
    p = Pilot(seeds=(151,), budget=16, block=8, interval=8, updates=2, eval_count=2)
    base, monitor = p.streams(domain, 0)
    result = fit(None, tmp_path / "fit", domain, 151, p, base, monitor,
                 client_type=FakeClient, episode=fake_episode)
    assert result["training_actions"] == 16
    assert result["optimizer_updates"] == 4
    assert result["sampled_episodes"][domain] == 16
    assert result["next_reset_seed"] == base + 6
    assert result["evaluation_episodes"] == 6
    assert result["success_auc"] == 0
    rows = [json.loads(x) for x in (tmp_path / "fit" / "episodes.jsonl").read_text().splitlines()]
    assert check_fit(p, domain, 0, [r for r in rows if r["learn"]], result["next_reset_seed"],
                     result["optimizer_updates"], result["sampled_episodes"], result["curve"])
    assert (tmp_path / "fit" / "midpoint.pt").exists()
    assert (tmp_path / "fit" / "final.pt").exists()


def test_actual_block_limits():
    assert block_limits(256, [100, 100]) == (56, 56)
    assert block_limits(256, [100, 100, 56]) == (0, 0)
    with pytest.raises(ValueError, match="budget"):
        block_limits(256, [100, 100, 57])


def test_registered_totals():
    assert Pilot().totals(2) == {"native_train_actions": 393216, "optimizer_updates": 98304,
                                "sampled_episodes": 393216, "evaluation_episodes": 2400}
